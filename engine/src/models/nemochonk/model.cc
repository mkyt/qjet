#include "model.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "memory.h"

namespace q27 {

template <class Mt>
size_t gdn_chunk_ws_bytes(int T);
template <class Mt>
void gdn_chunked(const float* q, const float* k, float* v, const float* g, const float* beta, int T, int pos0,
                 float* state, float* o, void* ws, cudaStream_t s);
template <class Mt>
void gdn_recurrent(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                   float* state, float* o, cudaStream_t s);

using nc::Linear;
using nc::Mx;
using nc::Part;

namespace {
using M = NemoChonk95B;
constexpr int kD = M::kHidden, kE = M::kExperts, kA = M::kExpertsUsed;
constexpr int kStepT = 16;   // tokens up to which the delta rule runs step by step
constexpr int kFewT = 32;    // tokens up to which each expert assignment is a product of its own
constexpr int kStepLen = 2048;  // granularity of the length a decode step is launched for, at least
constexpr double kGiB = 1073741824.0;
}  // namespace

NemoChonkModel::NemoChonkModel(const Options& opt)
    : opt_(opt), max_tokens_(int(round_up(opt.max_tokens, kPageTokens))), chunk_(opt.prefill_chunk) {
  Q27_CHECK(opt.max_tokens >= 16 && chunk_ >= 64 && chunk_ % 64 == 0 && chunk_ <= 8192,
            "max_tokens >= 16, prefill_chunk a multiple of 64 up to 8192");
  Q27_CUDA(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  size_t tot0 = 0;
  Q27_CUDA(cudaMemGetInfo(&free_at_start_, &tot0));
  const auto t0 = std::chrono::steady_clock::now();
  configure();
  w_ = std::make_unique<nc::Weights>(opt_.path);
  layers_.resize(M::kLayers);
  for (int i = 0; i < M::kLayers; i++) load_layer(i);
  head_norm_ = load_f32("output_norm.weight", kD);
  const std::vector<float> r = w_->f32("hc_head_read.weight", M::kStreams);
  std::copy(r.begin(), r.end(), head_read_);
  load_mat({"output.weight"}, lm_head_);
  host_ram_check(size_t(M::kVocab) * kD * 2, "the token embedding");
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&embed_h_), size_t(M::kVocab) * kD * 2, cudaHostAllocMapped));
  w_->embedding(embed_h_, M::kVocab, kD, s_);
  void* dp = nullptr;
  Q27_CUDA(cudaHostGetDevicePointer(&dp, embed_h_, 0));
  embed_ = static_cast<const bf16*>(dp);
  log("nemochonk: %.2f GiB of dense weights in VRAM", dev_bytes_ / kGiB);
  alloc_buffers();
  place_experts();
  w_->drop_cache();
  w_.reset();
  reset();
  log("nemochonk: loaded in %.0f s", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

NemoChonkModel::~NemoChonkModel() {
  if (s_) cudaStreamSynchronize(s_);
  clear_graphs();
  for (float* p : slot_mem_) cudaFreeHost(p);
  if (mask_host_) cudaFreeHost(mask_host_);
  if (lp_) cudaFreeHost(lp_);
  for (void* p : owned_) cudaFree(p);
  if (embed_h_) cudaFreeHost(embed_h_);
  if (ex_host_) cudaFreeHost(ex_host_);
  if (ids_h_) cudaFreeHost(ids_h_);
  if (s_) cudaStreamDestroy(s_);
}

void* NemoChonkModel::dalloc(size_t bytes, const char* what) {
  void* p = nullptr;
  bytes = size_t(round_up(int64_t(bytes), 256));
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  // (WDDM would silently spill into shared memory instead of failing)
  Q27_CHECK(bytes + (size_t(256) << 20) <= fr, std::string("out of VRAM: ") + what + " needs " +
                                                   std::to_string(bytes >> 20) + " MiB, " + std::to_string(fr >> 20) + " MiB free");
  Q27_CUDA(cudaMalloc(&p, bytes));
  owned_.push_back(p);
  dev_bytes_ += bytes;
  items_.emplace_back(what, bytes);
  return p;
}

// ---------------------------------------------------------------- loading

const float* NemoChonkModel::load_f32(const std::string& name, int64_t n) {
  const std::vector<float> v = w_->f32(name, n);
  float* d = dalloc_t<float>(size_t(n), name.c_str());
  Q27_CUDA(cudaMemcpy(d, v.data(), size_t(n) * 4, cudaMemcpyHostToDevice));
  return d;
}

// The matrices of one input: neighbours of one format in one device matrix (one product).
void NemoChonkModel::load_mat(const std::vector<std::string>& names, Mat& m) {
  int at = 0;
  for (size_t j = 0; j < names.size();) {
    Piece p;
    p.l = w_->info(names[j]);
    p.at = at;
    std::vector<int> rows{p.l.N};
    size_t e = j + 1;
    for (; e < names.size() && rows.back() % 16 == 0; e++) {
      const Linear o = w_->info(names[e]);
      if (!o.same_format(p.l)) break;
      rows.push_back(o.N);
    }
    int total = 0;
    for (int r : rows) total += r;
    p.n = total;
    p.l.N = int(round_up(total, 16));
    if (!p.l.mx) p.l.N = int(round_up(total, 32));
    uint8_t* d = static_cast<uint8_t*>(dalloc(size_t(p.l.bytes()), names[j].c_str()));
    p.l.w = d;
    int r0 = 0;
    for (size_t k = j; k < e; k++) {
      const int n = rows[k - j], pad = k + 1 == e ? p.l.N - r0 : n;
      w_->load(names[k], pad, d + (p.l.mx ? nc::mx_bytes(p.l.f, r0, p.l.K) : gg_tiled_bytes(p.l.gt, r0, p.l.K)), s_);
      r0 += n;
    }
    m.push_back(p);
    at += total, j = e;
  }
}

void NemoChonkModel::load_port(const std::string& pre, Port& p) {
  const auto r = w_->f32(pre + "_read.weight", M::kStreams), w = w_->f32(pre + "_write.weight", M::kStreams),
             x = w_->f32(pre + "_mix.weight", M::kStreams * M::kStreams);
  std::copy(r.begin(), r.end(), p.read), std::copy(w.begin(), w.end(), p.write), std::copy(x.begin(), x.end(), p.mix);
}

void NemoChonkModel::load_layer(int i) {
  Layer& L = layers_[size_t(i)];
  const std::string p = "blk." + std::to_string(i) + ".";
  L.gdp = w_->has(p + "ssm_a.weight");
  L.moe = w_->has(p + "ffn_up_exps.weight");
  L.mlp = !L.moe && w_->has(p + "ffn_up.weight");
  load_port(p + "hc_attn", L.mixer);
  L.norm = load_f32(p + "attn_norm.weight", kD);
  if (L.gdp) {
    L.state = gdps_++;
    load_mat({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_gate.weight"}, L.in);
    load_mat({p + "ssm_alpha.weight"}, L.ab), load_mat({p + "ssm_beta.weight"}, L.ab);
    L.ab[1].at = M::kKHeads;
    L.conv_w = load_f32(p + "ssm_conv1d.weight", int64_t(M::kConvDim) * M::kConvK);
    L.a = load_f32(p + "ssm_a.weight", M::kKHeads), L.dt = load_f32(p + "ssm_dt.bias", M::kKHeads);
    L.o_norm = load_f32(p + "ssm_norm.weight", M::kGv);
  } else {
    L.state = mqas_++;
    load_mat({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, L.in);
    load_mat({p + "indexer.attn_k.weight"}, L.idx_k), load_mat({p + "indexer.attn_q_b.weight"}, L.idx_q);
    load_mat({p + "indexer.proj.weight"}, L.idx_w);
    L.ikn_w = load_f32(p + "indexer.k_norm.weight", M::kIdxDim), L.ikn_b = load_f32(p + "indexer.k_norm.bias", M::kIdxDim);
    L.iqn_w = load_f32(p + "indexer.q_norm.weight", kD), L.iqn_b = load_f32(p + "indexer.q_norm.bias", kD);
  }
  load_mat({p + "attn_output.weight"}, L.out);
  if (!L.moe && !L.mlp) return;
  load_port(p + "hc_ffn", L.ff);
  L.ff_norm = load_f32(p + "ffn_norm.weight", kD);
  const std::string x = L.moe ? "_shexp.weight" : ".weight";
  load_mat({p + "ffn_up" + x}, L.up), load_mat({p + "ffn_down" + x}, L.down);
  if (!L.moe) return;
  const auto r = w_->f32(p + "hc_moe_read.weight", M::kStreams);
  std::copy(r.begin(), r.end(), L.moe_read);
  load_mat({p + "ffn_gate_inp.weight"}, L.gate);
  load_mat({p + "ffn_latent_down.weight"}, L.lat_down), load_mat({p + "ffn_latent_up.weight"}, L.lat_up);
  L.bias = load_f32(p + "exp_probs_b.bias", kE);
  L.pre_norm = load_f32(p + "ffn_pre_exp_norm.weight", kD), L.routed_norm = load_f32(p + "ffn_routed_norm.weight", M::kLatent);
  for (int d = 0; d < 2; d++) {
    L.ex[d] = w_->info(p + (d ? "ffn_down_exps.weight" : "ffn_up_exps.weight"));
    Q27_CHECK(L.ex[d].N == (d ? M::kLatent : M::kExpertInter) && L.ex[d].K == (d ? M::kExpertInter : M::kLatent),
              p + "ffn_*_exps.weight: unexpected shape");
  }
}

// What VRAM is left after everything else holds experts (the same share of every layer's), pinned host memory the rest.
void NemoChonkModel::place_experts() {
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  const char* mg = getenv("NEMOCHONK_VRAM_MARGIN_GIB");
  const double margin = mg && *mg ? atof(mg) : 1.0;
  const char* vb = getenv("NEMOCHONK_EXPERTS_VRAM_GIB");
  std::vector<int> moe;
  std::vector<size_t> eb(layers_.size(), 0);
  size_t all = 0, widest = 0;
  for (size_t i = 0; i < layers_.size(); i++) {
    if (!layers_[i].moe) continue;
    moe.push_back(int(i));
    eb[i] = size_t(layers_[i].ex[0].bytes() + layers_[i].ex[1].bytes());
    all += eb[i] * kE, widest = std::max(widest, eb[i]);
  }
  // (load-time staging: a batch of experts as stored, and tiled)
  const size_t staging = 3 * widest * nc::Weights::kExpertBatch;
  double room = double(fr) - margin * kGiB - double(staging);
  if (vb && *vb) room = std::min(room, atof(vb) * kGiB);
  room = std::max(room, 0.0);
  const double share = std::min(1.0, room / double(all));
  std::vector<int> nv(layers_.size(), 0);
  size_t vram = 0;
  for (int i : moe) nv[size_t(i)] = std::min(kE, int(share * kE)), vram += eb[size_t(i)] * size_t(nv[size_t(i)]);
  const size_t ram = all - vram;
  expert_vram_ = vram, expert_ram_ = ram;
  log("nemochonk: %.2f GiB of routed experts: %.2f GiB in VRAM, %.2f GiB in pinned host memory", all / kGiB, vram / kGiB,
      ram / kGiB);
  if (ram) {
    host_ram_check(ram, "the routed experts outside VRAM");
    Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&ex_host_), ram, cudaHostAllocMapped));
  }
  uint8_t* tiled = nullptr;
  Q27_CUDA(cudaMalloc(&tiled, widest * nc::Weights::kExpertBatch));
  size_t used = 0;
  for (int i : moe) {
    Layer& L = layers_[size_t(i)];
    const int n = nv[size_t(i)];
    uint8_t* dev = n ? static_cast<uint8_t*>(dalloc(eb[size_t(i)] * size_t(n), "routed experts")) : nullptr;
    std::vector<const uint8_t*> tab(2 * kE);
    for (int d = 0; d < 2; d++) {
      const size_t b = size_t(L.ex[d].bytes()), off = d ? size_t(L.ex[0].bytes()) : 0;
      for (int e0 = 0; e0 < kE; e0 += nc::Weights::kExpertBatch) {
        const int m = std::min(nc::Weights::kExpertBatch, kE - e0);
        w_->experts(i, d == 1, e0, m, tiled, s_);
        for (int e = e0; e < e0 + m; e++) {
          const uint8_t* src = tiled + size_t(e - e0) * b;
          // (expert e < n in VRAM slot e; the others in host slot e - n of the layer)
          uint8_t* dst = e < n ? dev + size_t(e) * eb[size_t(i)] + off : ex_host_ + used + size_t(e - n) * eb[size_t(i)] + off;
          Q27_CUDA(cudaMemcpyAsync(dst, src, b, e < n ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, s_));
          void* dp = dst;
          if (e >= n) Q27_CUDA(cudaHostGetDevicePointer(&dp, dst, 0));
          tab[size_t(d) * kE + size_t(e)] = static_cast<const uint8_t*>(dp);
        }
        Q27_CUDA(cudaStreamSynchronize(s_));
      }
    }
    used += eb[size_t(i)] * size_t(kE - n);
    auto* t = dalloc_t<const uint8_t*>(tab.size(), "expert table");
    Q27_CUDA(cudaMemcpy(t, tab.data(), tab.size() * sizeof(tab[0]), cudaMemcpyHostToDevice));
    L.tab[0] = t, L.tab[1] = t + kE;
  }
  Q27_CUDA(cudaFree(tiled));
}

void NemoChonkModel::alloc_buffers() {
  const size_t T = size_t(chunk_);
  conv_ = static_cast<float*>(dalloc(state_bytes(), "GDP states")), ssm_ = conv_ + size_t(gdps_) * kConvState;
  areas_.resize(size_t(opt_.max_seqs - 1));
  for (Area& a : areas_) a.state = static_cast<float*>(dalloc(state_bytes(), "parked GDP states"));
  max_slots_ = int(opt_.state_cache_gib * kGiB / double(state_bytes()));
  pages_ = max_tokens_ / kPageTokens;
  // (the pool: one full sequence at least; with other sequences or checkpoints 32K tokens more, and page 0)
  const int more = opt_.max_seqs > 1 || max_slots_ > 0 ? 32768 : 0;
  const int pool = std::max(pages_, (opt_.kv_pool_tokens > 0 ? opt_.kv_pool_tokens : max_tokens_ + more) / kPageTokens) + 1;
  pool_.init(pool);
  kv_ = dalloc_t<uint8_t>(size_t(mqas_) * size_t(pool) * nc::kPageBytes, "KV cache");
  pt_ = dalloc_t<int>(size_t(pages_), "page table"), pos_d_ = dalloc_t<int>(1, "position");
  seq_.pages.assign(size_t(pages_), 0);
  for (Area& a : areas_) a.seq.pages.assign(size_t(pages_), 0);
  const size_t rows = 1 + areas_.size();
  pen_ = dalloc_t<uint32_t>(rows * M::kVocab, "sampling"), bias_ = dalloc_t<BiasList>(rows, "sampling");
  mask_dev_ = dalloc_t<uint32_t>(size_t(kMaskRows) * kMaskWords, "sampling");
  lpv_ = dalloc_t<float>(kMaxTopLogprobs, "sampling"), lpi_ = dalloc_t<int32_t>(kMaxTopLogprobs, "sampling");
  lp_dev_ = dalloc_t<Logprobs>(1, "sampling");
  skey_ = dalloc_t<uint64_t>(1, "sampling"), sampled_ = dalloc_t<int32_t>(1, "sampling");
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&mask_host_), size_t(kMaskRows) * kMaskWords * 4, cudaHostAllocDefault));
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&lp_), sizeof(Logprobs), cudaHostAllocDefault));
  Q27_CUDA(cudaMemset(pen_, 0, rows * M::kVocab * 4));
  Q27_CUDA(cudaMemset(bias_, 0, rows * sizeof(BiasList)));
  ids_d_ = dalloc_t<int32_t>(T, "token ids");
  h_ = dalloc_t<float>(T * M::kStreams * kD, "residual"), routed_ = dalloc_t<float>(T * kD, "routed output");
  logits_ = dalloc_t<float>(size_t(kHeadRows) * M::kVocab, "logits");
  top_i_ = dalloc_t<int32_t>(size_t(kHeadRows) * 64, "top-k"), top_l_ = dalloc_t<float>(size_t(kHeadRows) * 64, "top-k");
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&ids_h_), T * 4, cudaHostAllocDefault));
  // The largest phase: the experts' hidden rows of a chunk (fp32 products, then their activations), the GDP's steps, the
  // cell selection, or the lm_head's partials.
  const size_t A = T * kA;
  const size_t experts = A * (size_t(M::kExpertInter) * 11 + size_t(M::kLatent) * 4) + T * kD * 24;
  const size_t R = M::kUpdates, steps = T * R;
  const size_t gdp = T * (size_t(M::kGdpIn) * 4 * 2 + size_t(kD) * 24 + 4096) +
                     steps * (2 * size_t(M::kQ) + 2 * size_t(M::kGv) + 64) * 4 + gdn_chunk_ws_bytes<M>(int(steps));
  const size_t mqa = T * (size_t(kD) * 40 + size_t(M::kIdxTopK) * 4 + 4608 * 8) + nc::select_ws_bytes(int(T), max_tokens_) +
                     nc::attention_ws_bytes(int(T));
  const size_t head = size_t(kHeadRows) * (size_t(M::kVocab) * 4 * 6 + size_t(kD) * 24);
  scratch_bytes_ = std::max({experts, gdp, mqa, head}) + (size_t(16) << 20);
  scratch_ = dalloc_t<uint8_t>(scratch_bytes_, "scratch");
  log("nemochonk: KV %.2f GiB (%d tokens), buffers %.2f GiB", double(mqas_) * pool * nc::kPageBytes / kGiB, (pool - 1) * kPageTokens,
      (scratch_bytes_ + T * kD * 16 + size_t(kHeadRows) * M::kVocab * 4) / kGiB);
}

// ---------------------------------------------------------------- products

void* NemoChonkModel::scratch(size_t bytes) {
  void* p = scratch_ + used_;
  used_ += size_t(round_up(int64_t(bytes), 256));
  peak_ = std::max(peak_, used_);
  Q27_CHECK(used_ <= scratch_bytes_, "nemochonk: the scratch is too small");
  return p;
}

unsigned NemoChonkModel::needs(const Linear& l) { return !l.mx ? unsigned(kQ8) : l.f == Mx::B16 ? unsigned(kBf16) : unsigned(kMx8); }
unsigned NemoChonkModel::needs(const Mat& m) {
  unsigned n = 0;
  for (const Piece& p : m) n |= needs(p.l);
  return n;
}

NemoChonkModel::In NemoChonkModel::in(int T, int K, unsigned need) {
  In x;
  const size_t n = size_t(T) * size_t(K);
  x.K = K;
  if (need & (kF32 | kQ8)) x.o.x = static_cast<float*>(scratch(n * 4));
  if (need & kMx8) x.o.a.q = static_cast<uint8_t*>(scratch(n)), x.o.a.e = static_cast<uint8_t*>(scratch(n / 32));
  if (need & kBf16) x.o.a.b = static_cast<bf16*>(scratch(n * 2));
  if (need & kQ8) x.q8 = static_cast<int8_t*>(scratch(n)), x.ds = static_cast<float2*>(scratch(n / 32 * 8));
  return x;
}

void NemoChonkModel::ready(const In& x, int T) {
  if (x.q8) quant_q8_1(x.o.x, x.K, T, x.K, x.q8, x.ds, s_);
}

Part NemoChonkModel::mul(const Linear& l, const In& x, int T, int row0) {
  Part p;
  p.rows = T, p.N = l.N;
  const int64_t r = int64_t(row0) * x.K;
  if (l.mx) {
    float* d = static_cast<float*>(scratch(size_t(nc::mx_splits(T, l.K)) * size_t(T) * size_t(l.N) * 4));
    nc::MxAct a = x.o.a;
    if (a.q) a.q += r, a.e += r / 32;
    if (a.b) a.b += r;
    p.splits = nc::mx_gemm(l.f, T, l.N, l.K, a, l.w, d, s_);
    p.p = d;
    return p;
  }
  float* d = static_cast<float*>(scratch(size_t(T) * size_t(l.N) * 4));
  if (T <= 64) {
    const size_t ws = size_t(gg_splits(l.N, l.K)) * size_t(T) * size_t(l.N) * 4;
    skinny_gg(l.gt, T, l.N, l.K, x.q8 + r, x.ds + r / 32, l.w, nullptr, 0.f, d, scratch(ws), ws, s_);
  } else {
    gemm_gg(l.gt, T, l.N, l.K, x.q8 + r, x.ds + r / 32, l.w, nullptr, 0.f, d, s_);
  }
  p.p = d;
  return p;
}

Part NemoChonkModel::mul(const Mat& m, const In& x, int T) {
  if (m.size() == 1) return mul(m[0].l, x, T);
  Part p;
  p.rows = T;
  for (const Piece& q : m) p.N = std::max(p.N, q.at + q.n);
  float* d = static_cast<float*>(scratch(size_t(T) * size_t(p.N) * 4));
  for (const Piece& q : m) {
    const Part y = mul(q.l, x, T);
    nc::copy_cols(y, q.n, d, p.N, q.at, s_);
  }
  p.p = d;
  return p;
}

const float* NemoChonkModel::dense(const Part& p) {
  if (p.splits == 1) return p.p;
  nc::Out o;
  o.x = static_cast<float*>(scratch(size_t(p.rows) * size_t(p.N) * 4));
  nc::reduce(p, false, o, s_);
  return o.x;
}

// ---------------------------------------------------------------- forward

// The routed experts' branch of a block, from the residual before its mixer -> routed_.
void NemoChonkModel::routed(const Layer& L, int T) {
  phase();
  In x = in(T, kD, needs(L.gate) | needs(L.lat_down));
  nc::read_norm(h_, T, L.moe_read, L.pre_norm, x.o, s_);
  ready(x, T);
  const int A = T * kA;
  int32_t* eids = static_cast<int32_t*>(scratch(size_t(A) * 4));
  float* ew = static_cast<float*>(scratch(size_t(A) * 4));
  nc::route(mul(L.gate, x, T), L.bias, T, eids, ew, nullptr, s_);
  const Linear &up = L.ex[0], &dn = L.ex[1];
  In lat = in(T, M::kLatent, needs(up));
  nc::reduce(mul(L.lat_down, x, T), false, lat.o, s_);
  ready(lat, T);
  Part y;
  y.rows = A, y.N = M::kLatent;
  int32_t* slot = nullptr;
  if (T <= kFewT && up.mx && dn.mx) {
    Part u;
    u.rows = A, u.N = M::kExpertInter;
    float* up_p = static_cast<float*>(scratch(size_t(nc::mx_splits(1, up.K)) * size_t(A) * size_t(up.N) * 4));
    u.splits = nc::mx_experts_each(up.f, A, up.N, up.K, lat.o.a, kA, eids, L.tab[0], up_p, s_), u.p = up_p;
    In mid = in(A, M::kExpertInter, needs(dn));
    nc::reduce(u, true, mid.o, s_);
    float* dn_p = static_cast<float*>(scratch(size_t(nc::mx_splits(1, dn.K)) * size_t(A) * size_t(dn.N) * 4));
    y.splits = nc::mx_experts_each(dn.f, A, dn.N, dn.K, mid.o.a, 1, eids, L.tab[1], dn_p, s_), y.p = dn_p;
  } else {
    slot = static_cast<int32_t*>(scratch(size_t(A) * 4));
    int32_t* map = static_cast<int32_t*>(scratch(size_t(A) * 4));
    const bool mx = up.mx && dn.mx;
    const int tr = mx ? nc::kMxGroupRows : gg_moe_tile_rows();
    const int nt = mx ? nc::group_tiles(A, tr) : gg_moe_tiles(A, kE);
    int4* tiles = static_cast<int4*>(scratch(size_t(nt) * sizeof(int4)));
    nc::group(eids, A, tr, nt, slot, map, tiles, s_);
    float* u = static_cast<float*>(scratch(size_t(A) * M::kExpertInter * 4));
    if (up.mx) {
      nc::mx_experts_grouped(up.f, nt, up.N, up.K, lat.o.a, map, tiles, L.tab[0], u, s_);
    } else {
      int8_t* gq = static_cast<int8_t*>(scratch(size_t(A) * M::kLatent));
      float2* gs = static_cast<float2*>(scratch(size_t(A) * (M::kLatent / 32) * 8));
      nc::gather_q8(lat.q8, lat.ds, map, A, M::kLatent, gq, gs, s_);
      gg_moe_grouped(up.gt, A, kE, up.N, up.K, gq, gs, tiles, nullptr, u, s_, L.tab[0]);
    }
    Part up_out;
    up_out.p = u, up_out.rows = A, up_out.N = M::kExpertInter;
    In mid;
    mid.K = M::kExpertInter;
    if (dn.mx) {
      mid = in(A, M::kExpertInter, needs(dn));
    } else {  // (fp32 in place, then q8_1)
      mid.o.x = u;
      mid.q8 = static_cast<int8_t*>(scratch(size_t(A) * M::kExpertInter));
      mid.ds = static_cast<float2*>(scratch(size_t(A) * (M::kExpertInter / 32) * 8));
    }
    nc::reduce(up_out, true, mid.o, s_);
    ready(mid, A);
    float* d = static_cast<float*>(scratch(size_t(A) * M::kLatent * 4));
    if (dn.mx) nc::mx_experts_grouped(dn.f, nt, dn.N, dn.K, mid.o.a, nullptr, tiles, L.tab[1], d, s_);
    else gg_moe_grouped(dn.gt, A, kE, dn.N, dn.K, mid.q8, mid.ds, tiles, nullptr, d, s_, L.tab[1]);
    y.p = d;
  }
  In z = in(T, M::kLatent, needs(L.lat_up));
  nc::combine(y, slot, ew, L.routed_norm, T, z.o, s_);
  ready(z, T);
  nc::Out o;
  o.x = routed_;
  nc::reduce(mul(L.lat_up, z, T), false, o, s_);
}

Part NemoChonkModel::gdp(const Layer& L, int T) {
  In x = in(T, kD, needs(L.in) | needs(L.ab));
  nc::read_norm(h_, T, L.mixer.read, L.norm, x.o, s_);
  ready(x, T);
  const float* qkvz = dense(mul(L.in, x, T));
  const Part ab = mul(L.ab, x, T);
  const int R = M::kUpdates, S = T * R;
  auto f = [&](size_t n) { return static_cast<float*>(scratch(n * 4)); };
  float *q = f(size_t(S) * M::kQ), *k = f(size_t(S) * M::kQ), *v = f(size_t(S) * M::kGv), *g = f(size_t(S) * M::kKHeads),
        *b = f(size_t(S) * M::kKHeads), *o = f(size_t(S) * M::kGv);
  float *conv = conv_ + L.state * kConvState, *ssm = ssm_ + L.state * kSsmState;
  nc::gdp_prep(qkvz, M::kGdpIn, ab, conv, L.conv_w, L.a, L.dt, T, q, k, v, g, b, s_);
  nc::gdp_conv_state(qkvz, M::kGdpIn, T, conv, conv, s_);
  if (T <= kStepT) gdn_recurrent<M>(q, k, v, g, b, S, ssm, o, s_);
  else gdn_chunked<M>(q, k, v, g, b, S, seq_.pos * R, ssm, o, scratch(gdn_chunk_ws_bytes<M>(S)), s_);
  In y = in(T, M::kGv, needs(L.out));
  nc::gdp_out(o, qkvz + M::kConvDim, M::kGdpIn, L.o_norm, T, y.o, s_);
  ready(y, T);
  return mul(L.out, y, T);
}

Part NemoChonkModel::mqa(const Layer& L, int T, int len) {
  constexpr int Q = M::kHeads * M::kHeadDim, W = Q + 2 * M::kHeadDim;
  In x = in(T, kD, needs(L.in) | needs(L.idx_k) | needs(L.idx_w) | kF32);
  nc::read_norm(h_, T, L.mixer.read, L.norm, x.o, s_);
  ready(x, T);
  const float* qkv = dense(mul(L.in, x, T));
  const nc::Seq sq{pos_d_, pt_};
  uint8_t* pool = kv_ + int64_t(L.state) * pool_.pages() * nc::kPageBytes;
  nc::kv_store(qkv, W, Q, Q + M::kHeadDim, mul(L.idx_k, x, T), L.ikn_w, L.ikn_b, T, sq, pool, s_);
  In iq = in(T, kD, needs(L.idx_q));
  nc::layer_norm(x.o.x, T, L.iqn_w, L.iqn_b, iq.o, s_);
  ready(iq, T);
  int32_t* sel = static_cast<int32_t*>(scratch(size_t(T) * M::kIdxTopK * 4));
  int32_t* nsel = static_cast<int32_t*>(scratch(size_t(T) * 4));
  nc::select_cells(mul(L.idx_q, iq, T), mul(L.idx_w, x, T), T, len, sq, pool, sel, nsel,
                   scratch(nc::select_ws_bytes(T, len)), s_);
  In y = in(T, Q, needs(L.out));
  nc::attention(qkv, W, T, sel, nsel, sq, pool, y.o, scratch(nc::attention_ws_bytes(T)), s_);
  ready(y, T);
  return mul(L.out, y, T);
}

void NemoChonkModel::forward(int T, int len) {
  nc::embed(embed_, nullptr, ids_d_, T, h_, s_);
  for (const Layer& L : layers_) {
    if (L.moe) routed(L, T);
    phase();
    nc::write_back(h_, T, L.mixer.mix, L.mixer.write, L.gdp ? gdp(L, T) : mqa(L, T, len), Part(), s_);
    if (!L.moe && !L.mlp) continue;
    phase();
    In x = in(T, kD, needs(L.up));
    nc::read_norm(h_, T, L.ff.read, L.ff_norm, x.o, s_);
    ready(x, T);
    const Part u = mul(L.up, x, T);
    In mid = in(T, u.N, needs(L.down));
    nc::reduce(u, true, mid.o, s_);
    ready(mid, T);
    Part r;
    if (L.moe) r.p = routed_, r.rows = T, r.N = kD;
    nc::write_back(h_, T, L.ff.mix, L.ff.write, mul(L.down, mid, T), r, s_);
  }
}

void NemoChonkModel::head(int row0, int T, float* logits) {
  phase();
  In x = in(T, kD, needs(lm_head_));
  nc::read_norm(h_ + int64_t(row0) * M::kStreams * kD, T, head_read_, head_norm_, x.o, s_);
  ready(x, T);
  nc::Out o;
  o.x = logits;
  nc::reduce(mul(lm_head_, x, T), false, o, s_);
}

int NemoChonkModel::chunk_cut(int n) const {
  int T = std::min(n, chunk_ - seq_.pos % 64);
  for (int p : seq_.plan)
    if (p > seq_.pos) return std::min(T, p - seq_.pos);
  return T;
}

void NemoChonkModel::run_chunk(const int32_t* ids, int n) {
  const int P = seq_.pos;
  Q27_CHECK(P + n <= max_tokens_, "the sequence is full (max_tokens)");
  for (int i = 0; i < n; i++) Q27_CHECK(ids[i] >= 0 && ids[i] < M::kVocab, "token id out of range");
  ensure_pages(P + n);
  sync();  // (ids_h_ may still be read)
  memcpy(ids_h_, ids, size_t(n) * 4);
  Q27_CUDA(cudaMemcpyAsync(ids_d_, ids_h_, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
  if (n <= kGraphRows && graphs_on_) {
    // (the length rounded up in steps of an eighth to a quarter of it: few shapes)
    int step = kStepLen;
    while (step * 8 <= P + n) step *= 2;
    const int len = std::min(max_tokens_, int(round_up(P + n, step)));
    StepGraph& g = graphs_[{n, len}];
    if (g.seen++ == 0) {
      forward(n, len);
      nc::add_pos(pos_d_, n, s_);
    } else {
      if (!g.exec) {
        cudaGraph_t graph = nullptr;
        Q27_CUDA(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
        forward(n, len);
        nc::add_pos(pos_d_, n, s_);
        Q27_CUDA(cudaStreamEndCapture(s_, &graph));
        Q27_CUDA(cudaGraphInstantiate(&g.exec, graph, 0));
        Q27_CUDA(cudaGraphDestroy(graph));
      }
      Q27_CUDA(cudaGraphLaunch(g.exec, s_));
    }
  } else {
    forward(n, P + n);
    nc::add_pos(pos_d_, n, s_);
  }
  seq_.pos += n;
  seq_.ids.insert(seq_.ids.end(), ids, ids + n);
  while (!seq_.plan.empty() && seq_.plan.front() <= seq_.pos) {
    const bool at = seq_.plan.front() == seq_.pos;
    seq_.plan.erase(seq_.plan.begin());
    if (at) save_checkpoint(seq_);
  }
}

void NemoChonkModel::clear_graphs() {
  for (auto& [k, g] : graphs_)
    if (g.exec) cudaGraphExecDestroy(g.exec);
  graphs_.clear();
}

void NemoChonkModel::configure() {
  const char* g = getenv("NEMOCHONK_GRAPH");
  graphs_on_ = !g || !*g || atoi(g) != 0;
}

void NemoChonkModel::forward_topk(const int32_t* ids, int n, int k, const TopkFn& f, bool last_only) {
  Q27_CHECK(n >= 1 && k >= 1 && k <= 64, "forward_topk: n >= 1, k 1..64");
  std::vector<int32_t> ti(size_t(kHeadRows) * size_t(k));
  std::vector<float> tl(ti.size());
  for (int i = 0; i < n;) {
    const int m = chunk_cut(n - i), p0 = seq_.pos;
    run_chunk(ids + i, m);
    i += m;
    for (int r = last_only ? (i == n ? m - 1 : m) : 0; r < m; r += kHeadRows) {
      const int c = std::min(kHeadRows, m - r);
      head(r, c, logits_);
      logsoftmax_topk(logits_, c, M::kVocab, k, top_i_, top_l_, s_);
      Q27_CUDA(cudaMemcpyAsync(ti.data(), top_i_, size_t(c * k) * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaMemcpyAsync(tl.data(), top_l_, size_t(c * k) * 4, cudaMemcpyDeviceToHost, s_));
      sync();
      for (int j = 0; j < c; j++) f(p0 + r + j, ti.data() + j * k, tl.data() + j * k);
    }
  }
}

int NemoChonkModel::prefill(const int32_t* ids, int n, int budget) {
  int done = 0;
  while (n - done > chunk_ && done < budget) {
    const int T = chunk_cut(n - done);
    run_chunk(ids + done, T);
    done += T;
  }
  sync();
  return done;
}

int32_t NemoChonkModel::forward_sample(const int32_t* ids, int n, const Sampling& smp) {
  Q27_CHECK(n >= 1, "forward_sample: no tokens");
  int T = 0;
  for (int i = 0; i < n; i += T) T = chunk_cut(n - i), run_chunk(ids + i, T);
  head(T - 1, 1, logits_);
  const LaneRows lr = LaneRows::one(1);
  if (smp.biased) {
    BiasLanes bl;
    bl.list[0] = bias_, bl.pos[0] = pos_d_;
    bias_logits(logits_, M::kVocab, bl, lr, s_);
  }
  if (smp.masked) {
    Q27_CUDA(cudaMemcpyAsync(mask_dev_, mask_host_, size_t(kMaskWords) * 4, cudaMemcpyHostToDevice, s_));
    mask_logits(logits_, M::kVocab, mask_dev_, kMaskWords, lr, 1u, s_);
  }
  const uint64_t key = sample_key(smp.seed, seq_.pos);
  Q27_CUDA(cudaMemcpyAsync(skey_, &key, 8, cudaMemcpyHostToDevice, s_));
  Penalty pen;
  if (smp.presence != 0.f || smp.frequency != 0.f) pen.counts = pen_, pen.presence = smp.presence, pen.frequency = smp.frequency;
  LogprobSink lps;
  if (smp.logprobs >= 0) lps.n = std::min(smp.logprobs, kMaxTopLogprobs), lps.tv = lpv_, lps.ti = lpi_, lps.out = lp_dev_;
  const int top_k = smp.top_k >= 1 && smp.top_k <= 64 ? smp.top_k : 64;
  sample(logits_, 1, M::kVocab, smp.temperature, top_k, smp.top_p, skey_, sampled_, s_, smp.min_p, pen, lps);
  int32_t tok = -1;
  Q27_CUDA(cudaMemcpyAsync(&tok, sampled_, 4, cudaMemcpyDeviceToHost, s_));
  if (smp.logprobs >= 0) Q27_CUDA(cudaMemcpyAsync(lp_, lp_dev_, sizeof(Logprobs), cudaMemcpyDeviceToHost, s_));
  sync();
  last_lp_ = Logprobs{};
  if (smp.logprobs >= 0) last_lp_ = *lp_;
  return tok;
}

}  // namespace q27
