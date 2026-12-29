// Helpers of the C ABI (common/capi.cc and each model's models/<model>/capi.cc): the error of the last failed call,
// exception -> return code, and the stream and timing of the kernel wrappers for the tests (q27t_*).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

#include "common.h"
#include "engine_api.h"
#include "video.h"

namespace q27::capi {

extern thread_local std::string g_error;  // q27_last_error
extern thread_local int g_code;           // q27_last_code
extern float g_last_us;                   // q27t_last_us

// Runs f; the return code of the C ABI (engine_api.h), by the type of what it threw. Any type without a code of its own,
// a CUDA error above all, is kErrLost.
template <class F>
inline int guard(F&& f) {
  auto failed = [](int code, const std::exception& e) {
    g_error = e.what();
    return g_code = code;
  };
  try {
    f();
    return kOk;
  } catch (const KvFull& e) {
    return failed(kErrKvFull, e);
  } catch (const VideoError& e) {
    return failed(kErrVideo, e);
  } catch (const HostRamError& e) {
    return failed(kErrHostRam, e);
  } catch (const CheckError& e) {
    return failed(kErrFailed, e);
  } catch (const std::exception& e) {
    return failed(kErrLost, e);
  }
}

// Copies text into buf [cap] with a terminating 0; returns its length (>= cap: it was cut).
int text_out(const std::string& text, char* buf, int cap);

// What q27_info answers. A new key needs a line in info_text and one in q27lib.py's Engine.info.
struct EngineInfo {
  int vocab = 0;           // token ids are below it
  int prefill_chunk = 0;   // tokens of a prefill pass as the engine runs them (it may have lowered q27_create's)
  int prefill_shared = 0;  // the same while other requests wait for their steps, or with images: at most prefill_chunk
  int image_tokens = 0;    // rows of the image table (IMAGE_TOKENS; 0: no vision tower)
  // How the vision tower takes an image: "rgb" resized to the grid by the caller (q27_mm_encode_rgb), "image" as it is
  // (q27_mm_encode_image).
  const char* image_input = "rgb";
  bool counts_drafts = true;  // a step's rows less one are the tokens drafted (not when several drafts share the rows)
  // The time of a batched step grows by this share of its fixed part with each lane: n lanes take (1 + lane_cost * n).
  double lane_cost = 0;
};
std::string info_text(const EngineInfo& i);

// Whether the process's CUDA context is lost: after a fault, or a reset of a GPU engine by the driver (a job that
// hung), every call returns the sticky error, the creation of a stream too. (No device or driver: nothing to lose.)
bool cuda_lost();

// The kernel wrappers launch on this stream (a real stream: PDL applies and launches can be captured).
inline cudaStream_t ts() {
  static cudaStream_t s = [] {
    cudaStream_t x;
    Q27_CUDA(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
    return x;
  }();
  return s;
}

// QJET_TEST_REPEAT=n (read per call): after the normal launch, also capture n launches into a CUDA graph
// and time its replay (no host launch overhead; consecutive launches overlap through PDL as in the
// engine); the average per launch is kept for q27t_last_us.
template <class F>
inline int kernel(F&& f) {
  return guard([&] {
    // ts() is a non-blocking stream: without this, the kernel may run while the caller's torch
    // kernels (on the legacy default stream) are still writing its inputs.
    Q27_CUDA(cudaDeviceSynchronize());
    f();
    Q27_CUDA(cudaStreamSynchronize(ts()));
    const char* e = qjet_env("QJET_TEST_REPEAT", "Q27T_REPEAT");
    const int rep = e ? atoi(e) : 0;
    if (rep > 0) {
      cudaGraph_t g;
      cudaGraphExec_t ge;
      Q27_CUDA(cudaStreamBeginCapture(ts(), cudaStreamCaptureModeThreadLocal));
      for (int i = 0; i < rep; i++) f();
      Q27_CUDA(cudaStreamEndCapture(ts(), &g));
      Q27_CUDA(cudaGraphInstantiate(&ge, g, 0));
      cudaEvent_t e0, e1;
      Q27_CUDA(cudaEventCreate(&e0));
      Q27_CUDA(cudaEventCreate(&e1));
      Q27_CUDA(cudaGraphLaunch(ge, ts()));  // warm-up (clocks)
      Q27_CUDA(cudaEventRecord(e0, ts()));
      Q27_CUDA(cudaGraphLaunch(ge, ts()));
      Q27_CUDA(cudaEventRecord(e1, ts()));
      Q27_CUDA(cudaEventSynchronize(e1));
      float ms = 0.f;
      Q27_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      g_last_us = 1000.f * ms / rep;
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      cudaGraphExecDestroy(ge);
      cudaGraphDestroy(g);
    }
    Q27_CUDA(cudaDeviceSynchronize());
  });
}

// The mean time (us) of run(0) .. run(iters - 1), replayed as one CUDA graph as the engine's decode steps run (no host cost
// a launch), after a warm-up.
template <class F>
inline float graph_us(int iters, F&& run) {
  for (int i = 0; i < iters; i++) run(i);
  Q27_CUDA(cudaStreamSynchronize(ts()));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  Q27_CUDA(cudaStreamBeginCapture(ts(), cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < iters; i++) run(i);
  Q27_CUDA(cudaStreamEndCapture(ts(), &graph));
  Q27_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  cudaEvent_t e0, e1;
  Q27_CUDA(cudaEventCreate(&e0));
  Q27_CUDA(cudaEventCreate(&e1));
  Q27_CUDA(cudaGraphLaunch(exec, ts()));
  Q27_CUDA(cudaEventRecord(e0, ts()));
  Q27_CUDA(cudaGraphLaunch(exec, ts()));
  Q27_CUDA(cudaEventRecord(e1, ts()));
  Q27_CUDA(cudaEventSynchronize(e1));
  float ms = 0;
  Q27_CUDA(cudaEventElapsedTime(&ms, e0, e1));
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return 1000.f * ms / iters;
}

// A device copy of a position for the kernels that read it from device memory (one persistent slot,
// so that repeated launches can be captured).
struct DevInt {
  int32_t* p = nullptr;
  explicit DevInt(int v) {
    static int32_t* slot = [] {
      int32_t* x;
      Q27_CUDA(cudaMalloc(&x, 4));
      return x;
    }();
    p = slot;
    // On ts(): a cudaMemcpy from pageable memory may return before its DMA lands and is not ordered
    // with the non-blocking ts(), so the kernel could read the previous call's value. While capturing,
    // the slot already holds v (kernel() runs the same call uncaptured first).
    cudaStreamCaptureStatus cs;
    Q27_CUDA(cudaStreamIsCapturing(ts(), &cs));
    if (cs == cudaStreamCaptureStatusNone) Q27_CUDA(cudaMemcpyAsync(p, &v, 4, cudaMemcpyHostToDevice, ts()));
  }
};

}  // namespace q27::capi
