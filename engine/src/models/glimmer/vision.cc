// Muse Glimmer's images (see model.h mm_* and vision.h): the request's spans, the image table, the prompt chunks' image
// rows.
#include <algorithm>
#include <cstring>
#include <vector>

#include "common.h"
#include "model.h"

namespace q27 {

using namespace glimmer;

void GlimmerModel::mm_set(const int32_t* spans, int n) {
  Q27_CHECK(n == 0 || vision_, "images need the vision tower (VISION)");
  std::vector<MmSpan>& out = seq_.spans;
  out.clear();
  int rows = 0, end = 0;
  for (int i = 0; i < n; i++) {
    MmSpan sp{spans[3 * i], spans[3 * i + 1], spans[3 * i + 2], -1};
    Q27_CHECK(sp.gh > 0 && sp.gw > 0 && sp.start >= end && int64_t(sp.start) + sp.len() <= opt_.max_tokens,
              "images: bad or overlapping spans");
    if (rows + sp.len() <= image_tokens_) sp.row = rows;
    rows += sp.len();
    end = sp.start + sp.len();
    out.push_back(sp);
  }
}

void GlimmerModel::mm_place(int i, int n, int row) {
  std::vector<MmSpan>& sp = seq_.spans;
  Q27_CHECK(n > 0 && i >= 0 && i + n <= int(sp.size()) && row >= 0, "mm_place: no such image");
  for (int k = 0; k < n; k++) {
    Q27_CHECK(row + sp[size_t(i + k)].len() <= image_tokens_, "images: more image tokens at once than IMAGE_TOKENS");
    sp[size_t(i + k)].row = row;
    row += sp[size_t(i + k)].len();
  }
}

void GlimmerModel::mm_encode(int i, const VisionFrame* frames, int n, int pool) {
  const std::vector<MmSpan>& spans = seq_.spans;
  Q27_CHECK(vision_ && n > 0 && i >= 0 && i + n <= int(spans.size()), "mm_encode: no such image");
  const MmSpan& sp = spans[size_t(i)];
  Q27_CHECK(sp.row >= 0, "mm_encode: the image has no rows (mm_place)");
  for (int k = 1; k < n; k++) {
    Q27_CHECK(spans[size_t(i + k)].gh == sp.gh && spans[size_t(i + k)].gw == sp.gw, "mm_encode: images of different grids");
    Q27_CHECK(spans[size_t(i + k)].row == sp.row + k * sp.len(), "mm_encode: images in rows apart (mm_place)");
  }
  const int gh = sp.gh * gv::kMerge * pool, gw = sp.gw * gv::kMerge * pool;  // (the patch grid)
  const int64_t pixels_each = int64_t(gh) * gw * gv::kPatch * gv::kPatch;
  Q27_CHECK(pixels_each <= image_max_pixels_, "image larger than IMAGE_MAX_PIXELS");
  const int per = int(std::min<int64_t>(n, image_max_pixels_ / pixels_each));
  sync();
  for (int k = 0; k < n; k += per) {
    const int m = std::min(per, n - k);
    vision_encode(w_.vision, frames + k, m, gh, gw, mm_ + size_t(spans[size_t(i + k)].row) * M::kHidden, vis_ws_,
                  vis_ws_bytes_, s_, pool);
  }
  sync();
}

void GlimmerModel::mm_embeds(int i, bf16* out) {
  const std::vector<MmSpan>& spans = seq_.spans;
  Q27_CHECK(vision_ && i >= 0 && i < int(spans.size()) && spans[size_t(i)].row >= 0, "mm_embeds: no such image");
  sync();
  memcpy(out, mm_host_ + size_t(spans[size_t(i)].row) * M::kHidden, size_t(spans[size_t(i)].len()) * M::kHidden * 2);
}

void GlimmerModel::mm_put(int i, const bf16* in) {
  const std::vector<MmSpan>& spans = seq_.spans;
  Q27_CHECK(vision_ && i >= 0 && i < int(spans.size()) && spans[size_t(i)].row >= 0, "mm_put: no such image");
  sync();
  memcpy(mm_host_ + size_t(spans[size_t(i)].row) * M::kHidden, in, size_t(spans[size_t(i)].len()) * M::kHidden * 2);
}

void GlimmerModel::upload_ids(const int32_t* ids, int T) {
  const std::vector<MmSpan>& spans = seq_.spans;
  mm_chunk_ = false;
  if (spans.empty()) {
    for (int t = 0; t < T; t++) Q27_CHECK(ids[t] >= 0 && ids[t] < M::kVocab, "token id out of range");
    Q27_CUDA(cudaMemcpyAsync(ids_, ids, size_t(T) * 4, cudaMemcpyHostToDevice, s_));
    return;
  }
  std::vector<int32_t> tok(ids, ids + T), rows(size_t(T), -1);
  size_t k = 0;
  for (int t = 0; t < T; t++) {
    const int p = seq_.pos + t;
    while (k < spans.size() && spans[k].start + spans[k].len() <= p) k++;
    if (k < spans.size() && p >= spans[k].start) {
      Q27_CHECK(spans[k].row >= 0, "images: an image in the chunk has no rows (mm_place)");
      tok[size_t(t)] = M::kPad, rows[size_t(t)] = spans[k].row + p - spans[k].start;
      mm_chunk_ = true;
    } else {
      Q27_CHECK(ids[t] >= 0 && ids[t] < M::kVocab, "token id out of range");
    }
  }
  Q27_CUDA(cudaMemcpyAsync(ids_, tok.data(), size_t(T) * 4, cudaMemcpyHostToDevice, s_));
  if (mm_chunk_) Q27_CUDA(cudaMemcpyAsync(mm_rows_, rows.data(), size_t(T) * 4, cudaMemcpyHostToDevice, s_));
  sync();  // (pageable sources)
}

}  // namespace q27
