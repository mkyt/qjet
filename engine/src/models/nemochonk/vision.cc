// NemoChonk's images (model.h mm_*, vision.h): the tower's weights from the checkpoint, mistral_common's preprocessing, the
// request's spans and the image table.
#include "vision.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "mmproj.h"
#include "model.h"
#include "prefetch.h"

namespace q27 {
namespace nc {

using namespace pv;

namespace {
// f(i) for i < n on the loader's number of threads.
template <class F>
void parallel(int64_t n, F f) {
  std::atomic<int64_t> next{0};
  std::atomic<bool> bad{false};
  std::string err;
  auto work = [&] {
    try {
      for (int64_t i; (i = next++) < n && !bad;) f(i);
    } catch (const std::exception& e) {
      if (!bad.exchange(true)) err = e.what();
    }
  };
  std::vector<std::thread> pool;
  for (int k = 1; k < load_threads() && k < n; k++) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
  Q27_CHECK(!bad, err);
}

bf16 to_bf16(float v) {  // (round to nearest even)
  uint32_t u;
  memcpy(&u, &v, 4);
  u += 0x7fff + ((u >> 16) & 1);
  const uint16_t h = uint16_t(u >> 16);
  bf16 b;
  memcpy(&b, &h, 2);
  return b;
}
}  // namespace

// ---------------------------------------------------------------- the tower's weights

TowerFile::TowerFile(const std::string& model) {
  file_ = std::make_unique<SafeTensors>(model);
  if (file_->gguf()) file_ = std::make_unique<SafeTensors>(mmproj_file(model)), gguf_ = true;
  for (int k = 0; k < kSpans; k++)
    for (const Part& p : parts(k)) {
      const TensorInfo& t = file_->info(p.name);
      const int64_t n = int64_t(p.out) * p.in;
      Q27_CHECK(t.nbytes == 2 * n || t.nbytes == 4 * n, p.name + ": not NemoChonk's vision tower in BF16");
    }
}

std::vector<TowerFile::Part> TowerFile::parts(int k) const {
  if (k == 0)
    return {{gguf_ ? "v.patch_embd.weight" : "vision_encoder.patch_conv.weight", kHidden, kPatchDim, kPatchPad},
            {gguf_ ? "v.pre_ln.weight" : "vision_encoder.ln_pre.weight", 1, kHidden, kHidden}};
  if (k == kSpans - 1)
    return {{gguf_ ? "mm.input_norm.weight" : "pre_mm_projector_norm.weight", 1, kHidden, kHidden},
            {gguf_ ? "mm.patch_merger.weight" : "patch_merger.merging_layer.weight", kHidden, kMergedDim, kMergedDim},
            {gguf_ ? "mm.1.weight" : "vision_language_adapter.w_in.weight", kOut, kHidden, kHidden},
            {gguf_ ? "mm.2.weight" : "vision_language_adapter.w_out.weight", kOut, kOut, kOut}};
  const std::string n = std::to_string(k - 1), p = gguf_ ? "v.blk." + n + "." : "vision_encoder.transformer.layers." + n + ".";
  auto name = [&](const char* g, const char* r) { return p + (gguf_ ? g : r) + ".weight"; };
  return {{name("ln1", "attention_norm"), 1, kHidden, kHidden},
          {name("ln2", "ffn_norm"), 1, kHidden, kHidden},
          {name("attn_q", "attention.wq"), kHidden, kHidden, kHidden},
          {name("attn_k", "attention.wk"), kHidden, kHidden, kHidden},
          {name("attn_v", "attention.wv"), kHidden, kHidden, kHidden},
          {name("attn_out", "attention.wo"), kHidden, kHidden, kHidden},
          {name("ffn_gate", "feed_forward.w1"), kInter, kHidden, kHidden},
          {name("ffn_up", "feed_forward.w3"), kInter, kHidden, kHidden},
          {name("ffn_down", "feed_forward.w2"), kHidden, kInter, kInter}};
}

void TowerFile::read(int k, bf16* dst) const {
  // (next to pinned memory the file cache would push other programs' memory into the swap)
  const bool keep = host_ram_fits(size_t(6) << 30);
  struct Read {
    const std::string* name;
    int64_t begin, len;
    bf16* dst;
  };
  constexpr int64_t kPiece = 8 << 20;
  const std::vector<Part> ps = parts(k);
  std::vector<Read> reads;
  for (const Part& p : ps) {
    const TensorInfo& t = file_->info(p.name);
    if (p.ld == p.in && t.nbytes == int64_t(p.out) * p.in * 2) {
      for (int64_t b = 0; b < t.nbytes; b += kPiece) reads.push_back({&p.name, b, std::min(kPiece, t.nbytes - b), dst + b / 2});
    } else {
      std::vector<char> raw(size_t(t.nbytes));
      file_->read(p.name, raw.data());
      if (!keep) file_->drop_cache(p.name, 0, t.nbytes);
      for (int r = 0; r < p.out; r++) {
        bf16* d = dst + int64_t(r) * p.ld;
        memset(d, 0, size_t(p.ld) * 2);
        if (t.nbytes == int64_t(p.out) * p.in * 2) memcpy(d, raw.data() + int64_t(r) * p.in * 2, size_t(p.in) * 2);
        else for (int c = 0; c < p.in; c++) d[c] = to_bf16(reinterpret_cast<const float*>(raw.data())[int64_t(r) * p.in + c]);
      }
    }
    dst += int64_t(p.out) * p.ld;
  }
  parallel(int64_t(reads.size()), [&](int64_t i) {
    const Read& r = reads[size_t(i)];
    file_->read_range(*r.name, r.begin, r.len, r.dst);
    if (!keep) file_->drop_cache(*r.name, r.begin, r.len);
  });
}

namespace {
bf16* pinned(size_t values) {
  bf16* p = nullptr;
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&p), values * 2, cudaHostAllocDefault));
  return p;
}

// Every span in pinned host memory (VISION=host).
struct HostTower : TowerSource {
  bf16* all = nullptr;
  size_t at[kSpans];
  explicit HostTower(const TowerFile& f) {
    size_t n = 0;
    for (int k = 0; k < kSpans; k++) at[k] = n, n += size_t(span_values(k));
    host_ram_check(n * 2, "the vision tower (VISION=host)");
    all = pinned(n);
    for (int k = 0; k < kSpans; k++) f.read(k, all + at[k]);
  }
  ~HostTower() override { cudaFreeHost(all); }
  const bf16* get(int k) override { return all + at[k]; }
  void release(int, cudaStream_t) override {}
};

// Two spans of pinned memory, filled from the file ahead of the tower (VISION=disk; the page cache keeps the file while
// there is memory for it).
struct DiskTower : TowerSource {
  const TowerFile& f;
  bf16* slot[2] = {};
  cudaEvent_t ev[2] = {};
  int ready = -1, freed = -1;  // spans up to: read, handed to an upload
  bool stop = false;
  std::exception_ptr error;
  std::mutex mu;
  std::condition_variable cv;
  std::thread th;
  explicit DiskTower(const TowerFile& file) : f(file) {
    const size_t n = size_t(std::max({kFirstValues, kLayerValues, kLastValues}));
    for (int i = 0; i < 2; i++) {
      slot[i] = pinned(n);
      Q27_CUDA(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
    }
    th = std::thread([this] { run(); });
  }
  ~DiskTower() override {
    {
      std::lock_guard<std::mutex> l(mu);
      stop = true;
    }
    cv.notify_all();
    th.join();
    for (int i = 0; i < 2; i++) cudaEventSynchronize(ev[i]), cudaEventDestroy(ev[i]), cudaFreeHost(slot[i]);
  }
  void run() {
    try {
      for (int k = 0; k < kSpans; k++) {
        {
          std::unique_lock<std::mutex> l(mu);
          cv.wait(l, [&] { return stop || freed >= k - 2; });
          if (stop) return;
        }
        if (k >= 2) Q27_CUDA(cudaEventSynchronize(ev[k % 2]));
        f.read(k, slot[k % 2]);
        {
          std::lock_guard<std::mutex> l(mu);
          ready = k;
        }
        cv.notify_all();
      }
    } catch (...) {
      std::lock_guard<std::mutex> l(mu);
      error = std::current_exception();
      cv.notify_all();
    }
  }
  const bf16* get(int k) override {
    std::unique_lock<std::mutex> l(mu);
    cv.wait(l, [&] { return error || ready >= k; });
    if (error) std::rethrow_exception(error);
    return slot[k % 2];
  }
  void release(int k, cudaStream_t s) override {
    Q27_CUDA(cudaEventRecord(ev[k % 2], s));
    {
      std::lock_guard<std::mutex> l(mu);
      freed = k;
    }
    cv.notify_all();
  }
};
}  // namespace

std::unique_ptr<TowerSource> host_tower(const TowerFile& f) { return std::make_unique<HostTower>(f); }
std::unique_ptr<TowerSource> disk_tower(const TowerFile& f) { return std::make_unique<DiskTower>(f); }

// ---------------------------------------------------------------- preprocessing

namespace {
// The source positions and weights of each output position along one axis.
struct Taps {
  std::vector<int> at, n;  // first tap and count per output (into src, w)
  std::vector<int> src;
  std::vector<float> w;
};
Taps make_taps(int src, int dst, bool area) {
  Taps t;
  const double inv = double(dst) / src, scale = 1.0 / inv;  // (as cv2 rounds them)
  for (int d = 0; d < dst; d++) {
    t.at.push_back(int(t.src.size()));
    auto add = [&](int s, float w) { t.src.push_back(s), t.w.push_back(w); };
    if (area) {  // (computeResizeAreaTab)
      const double a = d * scale, b = a + scale, cell = std::min(scale, src - a);
      int s1 = int(std::ceil(a)), s2 = std::min(int(std::floor(b)), src - 1);
      s1 = std::min(s1, s2);
      if (s1 - a > 1e-3) add(s1 - 1, float((s1 - a) / cell));
      for (int s = s1; s < s2; s++) add(s, float(1.0 / cell));
      if (b - s2 > 1e-3) add(s2, float(std::min(std::min(b - s2, 1.0), cell) / cell));
    } else {  // (INTER_AREA where a side grows: linear, the fraction measured from the pixels' edges)
      int s = int(std::floor(d * scale));
      float f = float((d + 1) - (s + 1) * inv);
      f = f <= 0.f ? 0.f : f - std::floor(f);
      if (s >= src - 1) f = 0.f, s = src - 1;
      add(s, 1.f - f);
      if (f != 0.f) add(s + 1, f);
    }
    t.n.push_back(int(t.src.size()) - t.at.back());
  }
  return t;
}
}  // namespace

void image_patches(const uint8_t* rgb, int h, int w, int H, int W, const float* mean, const float* std, bf16* out) {
  Q27_CHECK(h > 0 && w > 0 && H > 0 && W > 0 && H % kPatch == 0 && W % kPatch == 0, "image_patches: bad sizes");
  const bool area = h >= H && w >= W;
  const Taps tx = make_taps(w, W, area), ty = make_taps(h, H, area);
  std::vector<float> mid(size_t(H) * W * 3);  // (the rows of the output: rows summed first, then columns)
  parallel(H, [&](int64_t y) {
    std::vector<float> row(size_t(w) * 3, 0.f);
    for (int k = ty.at[size_t(y)]; k < ty.at[size_t(y)] + ty.n[size_t(y)]; k++) {
      const uint8_t* s = rgb + int64_t(ty.src[size_t(k)]) * w * 3;
      const float b = ty.w[size_t(k)];
      for (int64_t i = 0; i < int64_t(w) * 3; i++) row[size_t(i)] += b * float(s[i]);
    }
    float* d = mid.data() + y * W * 3;
    for (int x = 0; x < W; x++)
      for (int c = 0; c < 3; c++) {
        float v = 0.f;
        for (int k = tx.at[size_t(x)]; k < tx.at[size_t(x)] + tx.n[size_t(x)]; k++)
          v += tx.w[size_t(k)] * row[size_t(tx.src[size_t(k)]) * 3 + size_t(c)];
        d[x * 3 + c] = (v / 255.f - mean[c]) / std[c];
      }
  });
  const int gw = W / kPatch;
  parallel(H / kPatch, [&](int64_t r) {
    for (int p = 0; p < gw; p++) {
      bf16* o = out + (r * gw + p) * kPatchPad;
      memset(o, 0, size_t(kPatchPad) * 2);
      for (int c = 0; c < 3; c++)
        for (int y = 0; y < kPatch; y++)
          for (int x = 0; x < kPatch; x++)
            o[(c * kPatch + y) * kPatch + x] = to_bf16(mid[size_t(((r * kPatch + y) * W + p * kPatch + x) * 3 + c)]);
    }
  });
}

}  // namespace nc

// ---------------------------------------------------------------- the model's images

using namespace nc;

void NemoChonkModel::init_vision() {
  const char* v = getenv("VISION");
  const std::string mode = v && *v ? v : "off";
  if (mode == "off") return;
  Q27_CHECK(mode == "disk" || mode == "host", "VISION=" + mode + ": NemoChonk's vision tower is off, disk or host");
  if (const char* p = getenv("IMAGE_TOKENS"); p && *p) image_tokens_ = atoi(p);
  Q27_CHECK(image_tokens_ >= 256, "IMAGE_TOKENS >= 256");
  tower_ = std::make_unique<TowerFile>(opt_.path);
  if (mode == "host") tower_host_ = host_tower(*tower_);
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&mm_host_), size_t(image_tokens_) * M::kHidden * 2, cudaHostAllocMapped));
  void* dp = nullptr;
  Q27_CUDA(cudaHostGetDevicePointer(&dp, mm_host_, 0));
  mm_ = static_cast<bf16*>(dp);
  log("nemochonk: vision tower (VISION=%s), image table %d tokens", mode.c_str(), image_tokens_);
}

void NemoChonkModel::mm_set(const int32_t* spans, int n) {
  Q27_CHECK(n == 0 || has_vision(), "images need the vision tower (VISION)");
  std::vector<MmSpan>& out = seq_.spans;
  out.clear();
  int rows = 0, end = 0;
  for (int i = 0; i < n; i++) {
    MmSpan sp{spans[3 * i], spans[3 * i + 1], spans[3 * i + 2], -1};
    Q27_CHECK(sp.gh > 0 && sp.gw > 1 && sp.start >= end && int64_t(sp.start) + sp.len() <= max_tokens_, "images: bad or overlapping spans");
    if (rows + sp.len() <= image_tokens_) sp.row = rows;
    rows += sp.len();
    end = sp.start + sp.len();
    out.push_back(sp);
  }
}

void NemoChonkModel::mm_place(int i, int n, int row) {
  std::vector<MmSpan>& sp = seq_.spans;
  Q27_CHECK(n > 0 && i >= 0 && i + n <= int(sp.size()) && row >= 0, "mm_place: no such image");
  for (int k = i; k < i + n; k++) {
    Q27_CHECK(row + sp[size_t(k)].len() <= image_tokens_, "images: more image tokens at once than IMAGE_TOKENS");
    sp[size_t(k)].row = row;
    row += sp[size_t(k)].len();
  }
}

const NemoChonkModel::MmSpan& NemoChonkModel::mm_span(int i) const {
  Q27_CHECK(has_vision() && i >= 0 && i < int(seq_.spans.size()) && seq_.spans[size_t(i)].row >= 0, "images: no such image, or no rows for it (mm_place)");
  return seq_.spans[size_t(i)];
}

void NemoChonkModel::mm_encode(int i, const uint8_t* rgb, int h, int w, const float* norm) {
  const MmSpan& sp = mm_span(i);
  const int gh = 2 * sp.gh, gw = 2 * (sp.gw - 1);  // (the patch grid; the last column is the line ends')
  Q27_CHECK(gh * kPatch <= kMaxSide && gw * kPatch <= kMaxSide, "images: larger than 1540 pixels a side");
  std::vector<bf16> patches(size_t(gh) * size_t(gw) * kPatchPad);
  image_patches(rgb, h, w, gh * kPatch, gw * kPatch, norm, norm + 3, patches.data());
  sync();
  {
    std::unique_ptr<TowerSource> disk;
    if (!tower_host_) disk = disk_tower(*tower_);
    vision_encode(tower_host_ ? *tower_host_ : *disk, patches.data(), gh, gw, mm_ + size_t(sp.row) * M::kHidden, scratch_,
                  scratch_bytes_, s_);
    sync();
  }
  for (int r = 0; r < sp.gh; r++)
    memcpy(mm_host_ + size_t(sp.row + (r + 1) * sp.gw - 1) * M::kHidden,
           embed_h_ + size_t(r + 1 < sp.gh ? M::kImgBreak : M::kImgEnd) * M::kHidden, size_t(M::kHidden) * 2);
}

void NemoChonkModel::mm_embeds(int i, bf16* out) {
  const MmSpan& sp = mm_span(i);
  sync();
  memcpy(out, mm_host_ + size_t(sp.row) * M::kHidden, size_t(sp.len()) * M::kHidden * 2);
}

void NemoChonkModel::mm_put(int i, const bf16* in) {
  const MmSpan& sp = mm_span(i);
  sync();
  memcpy(mm_host_ + size_t(sp.row) * M::kHidden, in, size_t(sp.len()) * M::kHidden * 2);
}

// The ids the kernels read for positions pos .. pos + n - 1: a token's own, kVocab + its table row for an image's.
bool NemoChonkModel::map_ids(const int32_t* ids, int pos, int n, int32_t* out) const {
  bool images = false;
  size_t k = 0;
  const std::vector<MmSpan>& sp = seq_.spans;
  for (int t = 0; t < n; t++) {
    const int p = pos + t;
    while (k < sp.size() && sp[k].start + sp[k].len() <= p) k++;
    if (k < sp.size() && p >= sp[k].start) {
      Q27_CHECK(sp[k].row >= 0, "images: an image in the chunk has no rows (mm_place)");
      out[t] = M::kVocab + sp[k].row + p - sp[k].start, images = true;
    } else {
      Q27_CHECK(ids[t] >= 0 && ids[t] < M::kVocab, "token id out of range");
      out[t] = ids[t];
    }
  }
  return images;
}

}  // namespace q27
