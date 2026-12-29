// The C ABI every engine library exports (libq27, libqwen4, libglimmer, libnemochonk): one library per model, the same
// names and arguments, driven by engine/python/q27lib.py and the server's engine process (frontend/worker.py), which
// know no model beyond what q27_info answers.
//
// A library defines every QJET_REQUIRED function (common/capi.cc refers to them all, so one that misses a function does
// not link) and the QJET_OPTIONAL ones that apply to it; a caller looks for those before calling them. Each model's
// capi.cc includes this header, so a definition whose arguments differ does not compile, and
// engine/tests_cpu/test_engine_api.py holds q27lib.py's ctypes signatures against it. The kernel wrappers of the unit tests
// (q27t_*) are not part of it.
//
// Return codes: an `int` function returns 0 or one of the negative codes below unless its comment says otherwise, and
// q27_last_error has the message (per thread). After any error but kErrLost the running sequence may be cut short:
// q27_reset it (kErrKvFull: free pages and retry instead); parked sequences and the prefix cache stay valid.
//
// The file is included more than once: common/capi.cc makes the table of the required functions from it.
#ifndef QJET_ENGINE_API_TYPES
#define QJET_ENGINE_API_TYPES
#include <cstdint>

#include <cuda_bf16.h>

enum : int {
  kOk = 0,
  kErrFailed = -1,   // this call's arguments or request are at fault; the engine goes on
  kErrKvFull = -2,   // the KV pool has no pages left, nothing ran for the failed part: suspend a sequence and retry
  kErrVideo = -3,    // the client's video cannot be used
  kErrLost = -4,     // a CUDA error or a broken invariant: nothing in this process can be trusted, start a new one
  kErrHostRam = -5,  // host memory is short (QJET_RAM_RESERVE_GIB, or pinning it failed); the engine goes on
};
#endif

#ifndef QJET_REQUIRED
#define QJET_REQUIRED(ret, name, args) ret name args;
#define QJET_OPTIONAL(ret, name, args) ret name args;
#define QJET_ENGINE_API_DECLARE
extern "C" {
#endif

// ---------------------------------------------------------------- life of an engine

QJET_REQUIRED(const char*, q27_last_error, ())
// The code of this thread's last failed call (for the functions that return a pointer).
QJET_REQUIRED(int, q27_last_code, ())
// model_dir: the checkpoint's directory or GGUF file. max_tokens: the context (<= 0: the model's default); with
// MAX_TOKENS_FIT=1 lowered to what the VRAM holds. prefill_chunk: tokens of a prefill pass (<= 0: the model's default; the
// engine may choose another, q27_info). kv_type: 0 the model's 16-bit type, 1 FP8, 2 NVFP4, 3 FP8 K + NVFP4 V.
// draft_dir: the drafter's checkpoint (Qwen4: comma-separated), null or empty: none. Everything else comes from the
// environment (docs/configuration.md). Null on an error.
QJET_REQUIRED(void*, q27_create,
              (const char* model_dir, int max_tokens, int prefill_chunk, int kv_type, const char* draft_dir))
// The memory plan of q27_create(...) on a device with `free` of `total` bytes free after the CUDA context, without CUDA:
// only q27_memory_report, q27_max_tokens, q27_cache_stats, q27_device_memory and q27_destroy answer for it.
QJET_OPTIONAL(void*, q27_plan, (const char* model_dir, int max_tokens, int prefill_chunk, int kv_type,
                                const char* draft_dir, int64_t free, int64_t total))
QJET_REQUIRED(void, q27_destroy, (void* m))
// Re-reads the experiment switches of the environment (drops captured graphs).
QJET_REQUIRED(int, q27_configure, (void* m))

// What a caller has to know of the model, "<key>\t<value>" lines, into buf [cap] as q27_memory_report (fixed once the
// engine is created; common/capi.h EngineInfo has the keys).
QJET_REQUIRED(int, q27_info, (void* m, char* buf, int cap))

// ---------------------------------------------------------------- the running sequence

// Drops the running sequence (its pages go back).
QJET_REQUIRED(int, q27_reset, (void* m))
// Returns the tokens the running sequence holds.
QJET_REQUIRED(int, q27_pos, (void* m))
// Returns the context capacity.
QJET_REQUIRED(int, q27_max_tokens, (void* m))
// Prompt chunks before q27_forward_sample / q27_spec_begin while more than one chunk is left, at least `budget` tokens;
// *done: the tokens run. spec: the rest goes to q27_spec_begin (a model whose prefill is the same either way ignores it).
QJET_REQUIRED(int, q27_prefill, (void* m, const int32_t* ids, int n, int budget, int spec, int* done))
// Runs n tokens and samples the next one (temperature <= 0: greedy). The draw is keyed by the seed and the token's
// position. presence / frequency: by the counts of q27_penalty_init and the tokens since. logprobs >= 0: q27_logprobs
// answers with that many top entries. masked: by row 0 of q27_mask_rows; biased: by q27_bias_set.
QJET_REQUIRED(int, q27_forward_sample,
              (void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, uint64_t seed, float min_p,
               float presence, float frequency, int logprobs, int32_t* out, int masked, int biased))
// Runs n tokens; the top k next-token log-probs after each: out_ids / out_logp [n][k].
QJET_REQUIRED(int, q27_forward_topk, (void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp))
// The same after the last token only: [k].
QJET_OPTIONAL(int, q27_forward_last_topk,
              (void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp))
// The running sequence's output so far, as its penalties count it.
QJET_REQUIRED(int, q27_penalty_init, (void* m, const int32_t* ids, int n))
// The running sequence's logit bias, n (token, value) pairs; eos_before: the end-of-sequence ids are banned below that
// position (min_tokens). A parked sequence keeps its own.
QJET_REQUIRED(int, q27_bias_set, (void* m, const int32_t* ids, const float* vals, int n, int eos_before))
// Grammar masks: the pinned host rows the caller writes before the call that reads them; *words 32-bit words a row, *rows
// rows. Returns their address.
QJET_REQUIRED(void*, q27_mask_rows, (void* m, int* words, int* rows))
// Logprobs of the tokens the last call returned (lane -1) or of lane `lane` of the last q27_spec_step_lanes: lp [16], the
// first *top of top_id / top_lp [16][20]. Returns the number of tokens (0: none were asked for).
QJET_REQUIRED(int, q27_logprobs, (void* m, int lane, int* top, float* lp, int32_t* top_id, float* top_lp))

// ---------------------------------------------------------------- speculative steps

// Whether there is a drafter (0 / 1). Without one the calls below still work: a step decodes one token.
QJET_REQUIRED(int, q27_has_draft, (void* m))
// Returns the most rows (the last token and the drafted ones) of a single sequence's step (0: no speculative steps).
QJET_REQUIRED(int, q27_spec_block, (void* m))
// The prompt's rest and the first token. until >= 0: a step ends at that token; ignore_eos: an end-of-sequence id does not
// end a step; masked: each step is q27_spec_draft, then q27_spec_step. uniform is unused. The tokens are those of
// q27_forward_sample with the same seed.
QJET_REQUIRED(int, q27_spec_begin,
              (void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, uint64_t seed,
               float uniform, int max_new, float min_p, float presence, float frequency, int logprobs, int32_t* out,
               int masked, int until, int biased, int ignore_eos))
// One step: returns the number of new tokens (>= 1, out [32]) or an error code.
QJET_REQUIRED(int, q27_spec_step, (void* m, int32_t* out))
// The same; ahead 0: another sequence runs next, do not launch this one's next step.
QJET_REQUIRED(int, q27_spec_step2, (void* m, int32_t* out, int ahead))
// A masked step's first part: chain [16], the tokens to verify (-1 past the last).
QJET_REQUIRED(int, q27_spec_draft, (void* m, int32_t* chain))
// Masks from the next step on, of the running sequence (area -1) or a parked one.
QJET_REQUIRED(int, q27_spec_set_masked, (void* m, int area))
// Returns the rows of the step the last q27_spec_step returned.
QJET_REQUIRED(int, q27_last_step_block, (void* m))

// Batched steps: the most lanes of one (0 or 1: none).
QJET_REQUIRED(int, q27_max_lanes, (void* m))
// lanes [n]: -1 the running sequence, else a parking area; out [n][16] the new tokens, counts [n]. The same tokens as
// a step of each alone.
QJET_REQUIRED(int, q27_spec_step_lanes, (void* m, const int32_t* lanes, int n, int32_t* out, int32_t* counts))
QJET_REQUIRED(int, q27_spec_draft_lanes, (void* m, const int32_t* lanes, int n, int32_t* chain))  // chain [n][16]
// Return the rows lane z verified / drafted (the last token's included) in the last batched step (0: no such lane).
QJET_REQUIRED(int, q27_last_lane_block, (void* m, int z))
QJET_REQUIRED(int, q27_last_lane_draft, (void* m, int z))

// ---------------------------------------------------------------- several sequences

// Returns the parking areas (MAX_SEQS - 1).
QJET_REQUIRED(int, q27_park_slots, (void* m))
QJET_REQUIRED(int, q27_seq_park, (void* m, int* area))    // parks the running sequence: there is none then
QJET_REQUIRED(int, q27_seq_unpark, (void* m, int area))   // drops the running sequence, resumes the parked one
QJET_REQUIRED(int, q27_seq_swap, (void* m, int area))     // exchanges the two
QJET_REQUIRED(int, q27_seq_drop, (void* m, int area))     // gives the parked one's pages back
QJET_REQUIRED(int, q27_seq_suspend, (void* m, int area))  // the same after saving it as a checkpoint

// ---------------------------------------------------------------- prefix cache (STATE_HOST_CACHE)

// Resets the running sequence, restores the deepest cached prefix of ids shorter than n (*cached: its tokens, 0 without
// one) and plans checkpoints at at [nat], rounded down to 64, for the prefill of the rest. spec: the rest goes to q27_spec_begin.
QJET_REQUIRED(int, q27_prefix_begin,
              (void* m, const int32_t* ids, int n, const int32_t* at, int nat, int spec, int* cached))
// Saves the running sequence as it is. No slot to save it in is not an error.
QJET_REQUIRED(int, q27_checkpoint, (void* m))
// Allocates up to n more pinned slots; *added: how many. 0 once all are, or when host memory is short: the cache then
// stays at the slots it has. The server calls it while idle until it gets 0, so short memory is never an error here.
QJET_REQUIRED(int, q27_cache_grow, (void* m, int n, int* added))
// out [24]: lookups, hits, prompt tokens, cached tokens, checkpoints saved, evicted, live; free KV pages, pages only
// checkpoints hold (free after evicting them), pool pages, pages of a parking area, slots allocated; then Qwen4's
// (q27lib.py cache_stats). A library writes the first ones it has.
QJET_REQUIRED(int, q27_cache_stats, (void* m, int64_t* out))
// The prefix cache on disk (disk_cache.h): opens the file `path` (UTF-8; it need not exist), whose checkpoints
// q27_prefix_begin then finds as well; *entries: how many. The caller keeps a file per weights and settings: only the
// sizes are checked. gib: the most a save writes; 0 or less: no disk cache.
QJET_REQUIRED(int, q27_cache_disk, (void* m, const char* path, float gib, int* entries))
// Writes the checkpoints to it, the most recently used first, for about `seconds`; *entries: how many the file has
// then. Nothing without q27_cache_disk or without a new checkpoint. The running sequence is not one: q27_checkpoint.
QJET_REQUIRED(int, q27_cache_disk_save, (void* m, float seconds, int* entries))

// ---------------------------------------------------------------- memory

// The pools as text ("pool\t<name>\t<host 0|1>\t<bytes>", its "item\t<pool>\t<what>\t<bytes>" lines, "slots\t<count>\t<bytes of
// one>") into buf [cap], ended with a 0. Returns its length (>= cap: cut, call again with more) or a code.
QJET_REQUIRED(int, q27_memory_report, (void* m, char* buf, int cap))
// out [4], device bytes: free now, total, free when the engine started, and the most the engine lets itself take (what
// was free less what it leaves to the system, or VRAM_BUDGET_GIB when that is lower).
QJET_REQUIRED(int, q27_device_memory, (void* m, int64_t* out))
// Device memory lent out of the KV pool (video decoding): *id the loan, -1 when the engine cannot spare it or never lends.
QJET_REQUIRED(int, q27_kv_lend, (void* m, int64_t bytes, int* id))
QJET_REQUIRED(int, q27_kv_unlend, (void* m, int id))
// Returns the bytes on loan.
QJET_REQUIRED(int64_t, q27_kv_lent, (void* m))

// ---------------------------------------------------------------- images

// Whether a vision tower is loaded (0 / 1); without one the calls below fail.
QJET_REQUIRED(int, q27_has_vision, (void* m))
// Returns the width of an image embedding.
QJET_REQUIRED(int, q27_mm_dim, (void* m))
// The request's images, after q27_reset / q27_prefix_begin: spans [n][3] = (first position, rows, columns of the grid).
QJET_REQUIRED(int, q27_mm_set, (void* m, const int32_t* spans, int n))
// Places images i .. i + n - 1 in the image table from `row` on (a request with more image tokens than IMAGE_TOKENS
// places and encodes the images of each prompt chunk before running it).
QJET_REQUIRED(int, q27_mm_place, (void* m, int i, int n, int row))
// The vision tower on image i. A library has the ones for how it takes images: the processor's patches, the image resized
// to the grid, frames 2k and 2k + 1 of a video for each of the images i .. i + n - 1, or the image as it is. norm: mean [3], std [3].
QJET_OPTIONAL(int, q27_mm_encode, (void* m, int i, const float* pixels))
QJET_OPTIONAL(int, q27_mm_encode_rgb, (void* m, int i, const uint8_t* rgb, const float* norm))
QJET_OPTIONAL(int, q27_mm_encode_frames, (void* m, int i, int n, const uint8_t* const* frames, const float* norm))
QJET_OPTIONAL(int, q27_mm_encode_image, (void* m, int i, const uint8_t* rgb, int h, int w, const float* norm))
// Image i's embeddings, BF16 [grid][q27_mm_dim]: read back, replaced (tests).
QJET_REQUIRED(int, q27_mm_embeds, (void* m, int i, __nv_bfloat16* out))
QJET_REQUIRED(int, q27_mm_put, (void* m, int i, const __nv_bfloat16* in))

// ---------------------------------------------------------------- videos (common/capi.cc: no engine needed)

// kErrVideo: the file cannot be used. kErrLost only when the decode took the CUDA context with it.
QJET_REQUIRED(int, q27_video_probe, (const uint8_t* data, int64_t n, double* out))
QJET_REQUIRED(int, q27_video_memory, (const uint8_t* data, int64_t n, int out_w, int out_h, int sessions, int first, double* out))
QJET_REQUIRED(int, q27_video_frames, (const uint8_t* data, int64_t n, const int32_t* want, int n_want, int out_w, int out_h,
                                      int sessions, uint8_t* out, double* stats))
QJET_REQUIRED(int, q27_video_frames_resample, (const uint8_t* data, int64_t n, const int32_t* want, int n_want, int out_w,
                                               int out_h, int sessions, int resample, uint8_t* out, double* stats))

// ---------------------------------------------------------------- tests and tools of one model

// Qwen3.8-27B
QJET_OPTIONAL(int, q27_spec_set_block, (void* m, int area, int block))
QJET_OPTIONAL(int, q27_spec_set_draft_rows, (void* m, int rows))
QJET_OPTIONAL(int, q27_spec_stats, (void* m, int64_t* out))
QJET_OPTIONAL(int, q27_debug_kv, (void* m, int layer, int pos, int n, void* out))
QJET_OPTIONAL(int, q27_debug_ssm, (void* m, int gdn_layer, float* out))
QJET_OPTIONAL(int, q27_profile_dump, (void* m))
// Qwen4-35B-A3B
QJET_OPTIONAL(int, q27_verify, (void* m, const int32_t* ids, int k, int topk, int32_t* out_ids, float* out_logp))
QJET_OPTIONAL(int, q27_commit, (void* m, int n))
QJET_OPTIONAL(int, q27_mtp_draft, (void* m, int next, int D, int32_t* drafts))
QJET_OPTIONAL(int, q27_dflash_draft, (void* m, int anchor, int32_t* drafts))
QJET_OPTIONAL(int, q27_spec_set_drafter, (void* m, int kind, int D))
// Muse Glimmer 1.5 30B
QJET_OPTIONAL(int, q27_debug_draft_tables, (void* m, int32_t* cand, float* lattice))
QJET_OPTIONAL(int, q27_debug_draft_hidden, (void* m, void* rows))
QJET_OPTIONAL(int, q27_forward_hidden, (void* m, const int32_t* ids, int n, int layer, float* out))

#ifdef QJET_ENGINE_API_DECLARE
}  // extern "C"
#undef QJET_ENGINE_API_DECLARE
#undef QJET_REQUIRED
#undef QJET_OPTIONAL
#endif
