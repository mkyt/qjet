# Architecture

How the engine is built and why. The numbers are measured on an RTX 5090 at a 400 W power limit
([benchmarks.md](benchmarks.md)); the options that were tried and dropped, with their measurements, are in
[decisions.md](decisions.md), whose task IDs (such as `P6-10`) also appear in code comments.

Contents:

1. [Goals](#1-goals)
2. [The model and the GPU](#2-the-model-and-the-gpu)
3. [Processes](#3-processes)
4. [Weights](#4-weights)
5. [Memory plan](#5-memory-plan)
6. [A decode step](#6-a-decode-step)
7. [Speculative decoding](#7-speculative-decoding)
8. [Prefill](#8-prefill)
9. [Prefix cache](#9-prefix-cache)
10. [Scheduler and concurrency](#10-scheduler-and-concurrency)
11. [Vision tower](#11-vision-tower)
12. [API server](#12-api-server)
13. [Correctness](#13-correctness)
14. [Qwen4-35B-A3B](#14-qwen4-35b-a3b)
15. [Muse Glimmer 1.5 30B](#15-muse-glimmer-15-30b)
16. [NemoChonk Nano 95B A7B](#16-nemochonk-nano-95b-a7b)

## 1. Goals

- Run Qwen3.8-27B (from NVFP4 checkpoints or GGUF files) and Qwen4-35B-A3B (from GGUF files or an NVFP4 release) on one RTX 5090 with
  prefill and decode close to the hardware's limits (memory bandwidth for decode, tensor-core throughput at the
  power limit for prefill). Sections 2 to 13 describe Qwen3.8-27B; [§14](#14-qwen4-35b-a3b) what differs for
  Qwen4-35B-A3B.
- Waste no VRAM, so that one request can use the model's full 262,144-token context and several requests can run
  at once.
- Serve one person's coding agents: a main agent and a few sub-agents, long contexts that grow turn by turn,
  thinking, tool calls. Batch work (up to eight independent requests) is second.
- Make every setting that trades quality for speed or capacity an option, and make it the default only after it
  passes the same quality tests as the checkpoint ([§13](#13-correctness), [benchmarks.md](benchmarks.md)).

Out of scope: other GPUs, models other than these two (a new one gets its own forward pass, [§3](#3-processes)), more than one GPU, KV cache on disk, more than eight concurrent requests.

## 2. The model and the GPU

**Qwen3.8-27B** has 64 layers: 48 Gated DeltaNet (GDN, linear attention with a recurrent state) and 16 gated full
attention layers (every fourth layer). Hidden size 5120, MLP 17408, vocabulary 248,320.

- Attention: 24 query heads, 4 KV heads, head dimension 256, an output gate, partial RoPE (64 of 256 dimensions),
  q / k norms. KV cache per token: 64 KiB in BF16, 32 KiB in FP8, 25 KiB in FP8 K + NVFP4 V, 18 KiB in NVFP4.
  One 262K-token request needs 16 / 8 / 6.25 / 4.5 GiB.
- GDN: 16 key heads and 48 value heads of 128, a short convolution (kernel 4), a gated RMSNorm. Its state is
  48 x 128 x 128 per layer and sequence, fixed in size: 144 MiB per sequence in FP32 for all 48 layers.
- Because only 16 layers keep a KV cache, the full context fits in 32 GB with an 8-bit or 4-bit KV cache.

**The RTX 5090** (SM120): 170 SMs, 32 GB of GDDR7. Measured: 1.70 TB/s for streaming reads, and register-only MMA
loops at 2,014 TFLOPS (NVFP4), 1,007 TFLOPS (FP8 as block-scaled `mxf8f6f4`; the plain FP8 MMA with FP32
accumulation runs at half that rate) and 253 TFLOPS (BF16) (`micro/`). SM120 has the warp-level `mma.sync`
instructions with block scales, but not the `tcgen05` / TMEM / `wgmma` of data-center Blackwell and Hopper, so
kernels written for those GPUs do not run; the engine's kernels, prefill GEMMs included, are its own (no CUTLASS
since P5-12).

At 400 W, compute-bound work runs at the power limit: an FP4 GEMM holds the SM clock at about 1.8 GHz. Prefill
speed is therefore set by energy per FLOP, which favors the FP4 and FP8 tensor cores over BF16. Decode is
memory-bound and is not affected by the limit.

Under WSL2, the GPU driver does not fail an allocation when VRAM runs out: it silently moves memory to system RAM
and everything becomes several times slower. Measured: process allocations up to 30.75 GiB stay in VRAM, at
31.0 GiB they spill, and `cudaMemGetInfo` already reports 0 free before that. The engine therefore plans its memory
against an explicit budget instead of relying on allocation failures ([§5](#5-memory-plan)). Pinned host memory
counts toward Windows' "shared GPU memory" without slowing anything down.

## 3. Processes

```
 clients (Claude Code, Codex, OpenAI / Anthropic SDKs)
    |  HTTP 127.0.0.1:8000
    v
 frontend/server.py   API server (asyncio): chat template, tokenizer, reasoning and tool-call parsing,
    |                 image preprocessing, streaming, metrics, admin API
    |  multiprocessing pipe
    v
 frontend/worker.py   engine process: the scheduler (Python) and the engine library
    |  ctypes (engine/python/q27lib.py, C API in engine/src/common/capi.cc + models/<model>/capi.cc)
    v
 libq27.so            C++20 / CUDA, no PyTorch: weights, memory plan, kernels, speculative decoding,
 (libqwen4.so)        prefix cache, vision tower; one library per model
```

- **Two processes.** A CUDA error kills only the engine process: the server answers 503, starts a new engine and
  keeps its settings. The server never touches CUDA, so it takes nothing from the VRAM budget, and tokenization
  does not compete with the scheduler for the GIL.
- **No PyTorch in the engine.** The CUDA context and libraries stay small, nothing allocates while serving, and the
  memory plan does not depend on a profiling run. (In the vLLM setup this replaced, the KV cache size varied
  between 4.3 and 6.5 GiB from one start to the next.) PyTorch is used only by the reference model and the tests.
  The server does not use it either, nor transformers: the tokenizer is `tokenizers` on the checkpoint's
  `tokenizer.json`, the chat template renders with jinja2 as transformers sets it up, images are
  resized with PIL and normalized on the GPU, and videos are read and decoded by the engine library itself
  (NVDEC; `frontend/requirements.txt`; `frontend/tests/test_tokenizer.py` and `test_videoproc.py` compare prompts,
  ids, image grids and video frames with transformers). The serving image (`Dockerfile`) is therefore about 140 MB (a
  60 MB download): a distroless base (glibc and libstdc++), the CUDA runtime library, the engine libraries (18 MB),
  Python and those packages. (The nvidia/cuda base image would add 930 MB, 456 MB of it the forward-compatibility
  driver package, which GeForce GPUs do not use; ubuntu:24.04 70 MB.) The libraries hold machine code for the RTX
  5090's architecture alone, without PTX, compressed.
- **The scheduler is Python.** A speculative step takes 12 to 25 ms; the scheduler's decisions take microseconds by
  comparison, and the engine queues the next step before the host reads the previous one ([§6](#6-a-decode-step)).
- **One library per model architecture.** `engine/src/common/` holds what every model shares: the kernels (GEMMs,
  quantization, GDN, attention, sampling), the loaders of safetensors and GGUF files, the memory pools, video
  decoding and the model-independent part of the C API. `engine/src/models/<model>/` holds a model's forward pass,
  weight loader, drafts and the rest of its C API, and is built into its own library (Qwen3.8-27B: `libq27.so`,
  `q27.dll`; Qwen4-35B-A3B: `libqwen4.so`, `qwen4.dll`) of about 2 MB, which loads the common code from
  `libqjet_common.so` / `qjet_common.dll` (10 MB) beside it. A model's dimensions are a type (`struct Qwen38_27B` of static constexpr
  members) that the shared kernels take as a template argument, so each library's kernels are compiled for its sizes;
  those kernels are headers (`common/*.cuh`) that the model's directory instantiates. The block drafter (DFlash 2 and
  DSpine, `engine/src/drafter/`) is likewise built into each library that has one, with the sizes of the model's
  `draft_dims.h`. Qwen4 runs its layers on candidates and a walk of its own. The acceptance of a chain of drafts
  (each row draws its token with its position's key; the drafts that equal the draws stay) is common code too
  (`common/spec.h`); Qwen3.8-27B's and Muse Glimmer's trees have their own. The forward pass is written per
  model, with no generic layer graph, so a model's fusions stay its own. The frontend loads the library of the
  checkpoint's `config.json` `model_type`, or of a GGUF file's `general.architecture` (`engine/python/q27lib.py`);
  one server process runs one model.

**The boundary between the engine and Python** is the C API of `engine/src/common/engine_api.h`: every engine library, one
per model, exports the same functions, and the header says which are required, which depend on the model, and what each
returns. It is checked in three places: a definition whose arguments differ from the header's does not compile, a
library that misses a required function does not link, and `engine/tests_cpu/test_engine_api.py` holds the ctypes signatures
of `engine/python/q27lib.py` against it. A return code tells what a failure means: the request is at fault (that request
fails), the KV pool is full (another sequence gives way), the client's video cannot be used (HTTP 400), host memory is
short (that request fails), or the engine is unusable, as after any CUDA error (the engine process ends and the server
starts a new one). What differs between the models, `q27_info` answers: the vocabulary, the length of a prefill pass
as the engine runs it (whole, and shared with other requests), the rows of the image table, how the vision tower takes an
image, whether a step's rows count its drafts, and how a step's time grows with its lanes. The scheduler
(`frontend/worker.py`) asks and has no branch by model.

**A model on the Python side** is two files of `frontend/models/`, named after its `model_type`: an adapter (`.py`: its
chat format, tool calls and reasoning efforts, how its images and videos become tokens, its weights and drafter, the
defaults of its settings) and its facts (`.toml`: limits, KV cache types, drafters, the checkpoints known to work).
`frontend/models/base.py` lists what an adapter answers, with Qwen's formats as the defaults; the server, the start
settings and the plans ask the adapter, and `frontend/tests/test_models.py` fails on a branch by model outside them. A new
model is an engine library with the C API above, these two files, and a line in `engine/python/q27lib.py` and
`frontend/models/__init__.py`.

## 4. Weights

| Part | Format in `gdnfp4` (default) | GiB on the GPU | Read every decode step |
| --- | --- | ---: | :---: |
| MLP (gate, up, down) | NVFP4, W4A4 (16-element blocks, FP8 block scales) | 8.96 | yes |
| GDN projections (qkv, z, out; a and b) | NVFP4, W4A4 (a and b: BF16) | 2.94 | yes |
| Attention projections (q, k, v, o) | FP8, W8A8 (per-tensor scales) | 1.56 | yes |
| lm_head | NVFP4, W4A4x2 (the activations in two NVFP4 terms) | 0.67 | yes |
| Embedding | BF16, in pinned host memory | 0 | one row per token |
| Vision tower | BF16, in pinned host memory (`VISION=host`) | 0 | only for images |
| Draft (DSpine; DFlash2) | NVFP4, quantized at load time (DSpine's code bridge BF16, its codebook in pinned host memory) | about 1.2 | yes |

- **The checkpoint is read as it is**: NVIDIA's NVFP4 checkpoint, or `gdnfp4`, which replaces its GDN projections
  (FP8 in NVIDIA's) with NVFP4 ones quantized by GPTQ from the BF16 original. The loader rearranges the tensors on
  the GPU into the kernels' layouts; there is no converted copy on disk. The attention projections stay FP8
  because quantizing them costs parallel tool calls; [decisions.md](decisions.md#weights) has the measurements.
  `scripts/build-gdnfp4.sh` rebuilds it (it needs the BF16 original and a few hours).
- **The lm_head's activations take two terms** (`engine/src/common/skinny_a4x2.cu`): q0 is the usual NVFP4 quantization of
  the normalized activations x, q1 that of x - q0 with the same global scale. The kernel reads the weights once and
  runs an FP4 MMA on each term: the input's error drops from 9.3% to 0.9% and the logits are as good as with BF16
  activations, at the one-term kernel's speed, since reading the weights bounds the step. An FP8 lm_head is not
  affected. `Q27_LM_HEAD_A4X2=0` gives one term.
- **Fused projections.** GDN's `qkv | z`, attention's `q (+gate) | k | v` and the MLP's `gate | up` each run as one
  GEMM. Their activation scales are equal in every layer of the checkpoint, so fusing does not change the
  activation quantization.
- **Embedding in host memory.** A decode step reads one 10 KB row per token over PCIe by UVA (a kernel reads pinned
  host memory directly); a prefill chunk reads 2,048 rows. This frees 2.37 GiB of VRAM, about 138K tokens of NVFP4
  KV cache.
- **The draft model** (DFlash2, BF16 on disk) is quantized to NVFP4 while loading, with per-row scales and
  per-token dynamic activation scales ([§7](#7-speculative-decoding)).
- **GGUF weights (`WEIGHTS=ORG/NAME:QUANT` or a `.gguf` file).** The text model can come from a llama.cpp GGUF of Qwen3.8-27B
  (unsloth's `UD-Q4_K_XL`: Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL and IQ4_XS mixed per layer, 5.1 bits per weight on
  average; the smaller files add Q2_K and the i-quants IQ1_S to IQ3_S, all of them run) without requantizing: the loader (`Q27_GGUF`) copies the blocks bit for bit into tiles of 16 rows x 256
  values (`gg_tile`), undoes llama.cpp's reordering of the value heads by permuting rows (for `ssm_out`, whose input
  columns stay in llama.cpp's order, the activations are permuted instead), and expands `ssm_alpha` / `ssm_beta` and
  the embedding to BF16. Activations are quantized to q8_1 as in llama.cpp (int8 per 32 values with a scale). Decode
  and verify (1 to 64 rows) run an int8 `mma.sync` skinny GEMM that unpacks 32 weights at a time (1 to 2 rows: a
  dp4a kernel with the same results bit for bit); its split-K depends only on the matrix, so outputs do not change
  with the row count. Prefill runs `gemm_gg`, 128 x 128 tiles without split-K. Every block type goes through the
  same kernels with its own unpacking: the i-quants look their groups of 8 values up in llama.cpp's codebooks
  (`engine/src/common/gg_grids.cuh`, generated by `tools/gen_gg_grids.py`) and apply the sign bits; IQ1's offset of +-1/8
  becomes part of the codes (8 x grid +- 1, exact in int8, with the scale divided by 8); Q2_K's minimum per 16 values
  takes the tokens' sums of codes per 16 from one more int8 MMA against ones. The tokenizer and chat
  template come from the GGUF's header, the vision tower from the mmproj GGUF (`common/mmproj.cc`, shared with
  Qwen4-35B-A3B); for the draft, an NVFP4 copy of the Q6_K `lm_head` is made at
  load time. The weights take about 15.4 GiB on the GPU (14.1 for `gdnfp4`), so the KV pool holds 521,600 tokens.
  Golden KL to the BF16 original is 0.0071 (0.043 for `gdnfp4`); prefill is about 0.35 times and decode about 0.85
  times `gdnfp4`'s, because int8 tensor cores run at half the FP4 rate and every 32 values need a scale
  multiply-add ([decisions.md](decisions.md#weights)).
- **LoRA adapters (`QJET_LORA`)** stay beside the quantized weights (`engine/src/common/lora.h`): a projection's output gets
  B (A x) added, where x is the activations it read, already quantized, and A and B are BF16 with the scale in B. The
  adapters' modules are laid out as the engine's fused matrices, so a fused GEMM gets one correction; several adapters are
  one with their ranks added. Up to 64 rows run on CUDA cores and do not depend on the number of rows, which keeps
  speculative and batched steps equal to plain decoding; prefill computes B's product with the BF16 GEMM. Without an adapter nothing changes.

## 5. Memory plan

At startup the engine computes a plan, allocates each pool once and never calls `cudaMalloc` while serving.

- **Budget**: the free VRAM at startup (with other programs counted: the server passes what NVML sees, since
  `cudaMemGetInfo` does not count them, on WSL2 or on Windows) minus `WDDM_MARGIN_GIB` (0.6 GiB), at most 30.3 GiB. If a configuration
  does not fit, the engine stops with the breakdown in the log; the server's `MAX_TOKENS_FIT=1` instead lowers
  `MAX_TOKENS` to what fits.
- **Pools** (separate, no padding to a common page size):
  1. Weights.
  2. Activations: one arena laid out from the largest prefill chunk (2,048 tokens) and the largest batched step
     (64 rows), shared in time by the prefill, the vision tower and its weight staging.
  3. The running sequence's state: GDN states (FP32), convolution states, the draft's context ring.
  4. Per-lane buffers of batched steps ([§10](#10-scheduler-and-concurrency)), about 0.25 GiB for eight lanes.
  5. **The KV pool**: everything left, in pages of 64 tokens. With the defaults (`gdnfp4`, NVFP4 KV,
     `MAX_SEQS=8`, `VISION=host`, DSpine) it holds 601,856 tokens (605,504 with DFlash2).
- **Parking areas live inside the KV pool.** Each request that is not running keeps its GDN, convolution and
  draft state (189.9 MiB) in a parking area; there are `MAX_SEQS - 1` of them. While an area is unused, its pages
  hold KV cache like any other page. The KV pool is laid out page-major in blocks (a block holds all 32 slices,
  16 layers x K / V, of G consecutive pages, with G = 57 for NVFP4 so that a slice is at least 2 MiB; with FP8 K +
  NVFP4 V a slice is a layer's K and V, 16 slices), so a run of
  consecutive pages is also contiguous memory and a parking area is simply the top N pages of the pool
  (171 pages for NVFP4). Parking a request moves the KV pages that occupy the area elsewhere (one 2D copy per
  page, then the page references are rewritten); if there is no room, it evicts prefix-cache checkpoints, and
  failing that it raises `KvFull` without changing anything. The kernels see only page numbers: the page table
  holds `(p / G) * 32G + p % G`. As a result, starting with `MAX_SEQS=8` costs only the lanes' buffers, and one
  request still gets the full 262K context.
- **Video decoding borrows from the KV pool.** NVDEC's decode surfaces are allocated by the driver when a decoder is
  created, outside the pools: about 0.4 GiB per decoder for 4K 10-bit (0.8 GiB with the two decoders of one
  video), 0.05 to 0.1 GiB below 1080p. Reserving that at startup would cost every user about 47K tokens of KV
  cache for a feature few use, and leaving it out of the plan pushes a full process past the point where WDDM
  starts moving memory to the host. So the KV pool is mapped through CUDA's virtual memory management (32 MiB
  chunks, the same addresses for its whole life) and, before a video is decoded, the server lends the memory the
  decode will take: `q27_video_memory` reads the stream's first sequence header with NVDEC's parser alone (on the
  CPU) and sizes the surfaces, `kv_lend` empties whole blocks just below the parking areas as parking does (pages
  moved, checkpoints evicted if it must) and unmaps their chunks, and `kv_unlend` maps them again when the decode
  is done (tens of milliseconds each way; running kernels are not waited for). If the pool cannot spare it, the
  video is decoded with one decoder and the memory is taken beyond the budget. Without VMM (`QJET_KV_VMM=0`) the
  pool is one allocation and nothing is lent.
- **Host memory** (pinned): the embedding table (2.4 GiB), the prefix-cache checkpoints (`STATE_HOST_CACHE`,
  4 GiB), the vision tower (0.9 GiB) and the image embeddings.

`tools/model_budget.py` computes the plan for other settings without a GPU (and the decode roofline).

## 6. A decode step

Decode reads all the weights once per step, so the step time is set by bandwidth: 14.1 GiB of weights in `gdnfp4`
(15.2 GB, 8.9 ms at the measured 1.70 TB/s), plus the GDN state and the KV cache. Without speculative decoding one
request decodes at 96.6 tok/s at a short context.

- **Skinny GEMMs** (`skinny.cu`): the decode and verify GEMMs have 1 to 64 rows. They use `mma.sync` with the
  weights as the A operand (16 output channels per fragment) and the activations as B (8 tokens per fragment),
  a cp.async ring of 3 stages per warp with `ldmatrix`, and split-K so that 170 SMs stay busy. At 1 to 8 rows the
  loads of the activations are 4-byte, at 16 to 32 rows 16-byte with a transpose in registers (P6-11), and at
  64 rows the activations are staged once per CTA in shared memory (P7-4). When the outputs are split along K,
  a separate kernel sums the partials (P7-4) from two rows up. The split does not depend on the number of rows,
  so a token's row is bit-identical whether it is computed alone (decode) or among verify or batched rows
  (before v0.6.2 one-row calls split more finely, and plain decode differed from verify). CUTLASS's 128 x 128 tiles reached 0.08 to
  0.9 TB/s on these shapes; the skinny GEMMs reach 1.3 to 1.67 TB/s.
- **One CUDA graph per step, chained with PDL.** Every kernel triggers its dependents first and then waits for its
  predecessor (`griddepcontrol`), so the next GEMM is resident and prefetches its weights into L2 while the
  previous kernel finishes. Loads that do not depend on the previous kernel (weights, the GDN state, positions,
  RoPE tables) are issued before the wait. Positions and the sampling inputs live on the device, so the graph does
  not change between steps.
- **Fused small kernels**: RMSNorm with the activation quantization, residual adds in GEMM epilogues, q / k norm
  with RoPE and the KV quantization and page write, the attention gate with quantization, GDN's convolution, gates
  and recurrent update in one kernel.
- **Decode / verify attention** (`attention.cu`): split-KV over fixed 32-key chunks (42 splits, one wave), so
  every query row (all tokens of a step x 6 query heads per KV head) reads the KV once. Producer warps copy chunks
  with cp.async and convert FP8 / NVFP4 to the MMA type in shared memory; compute warps pack the (token, head)
  columns into n8 tiles (P4-13, P4-14). With the NVFP4 KV cache the MMAs are block-scaled FP8 (P7-7): the verify
  step is no longer MMA-bound, and a 131K-token verify layer takes 130 instead of 200 us. Because the split of the
  keys does not depend on the number of rows, a token's row is bit-identical whether it is decoded alone or
  verified with seven others.
- **GDN decode and verify** share one kernel (a cluster of 4 CTAs per head). The verify step does not write the
  state; see [§7](#7-speculative-decoding).
- **Host interaction**: the inputs and outputs of a step (token ids, random numbers, accepted tokens) are in mapped
  pinned memory. The engine queues the next speculative step before the host has read the current one
  (`Q27_SPEC_PIPELINE`); if the host decides not to continue, the queued step is discarded at the cost of at most
  one step.

## 7. Speculative decoding

The default draft is [DSpine](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16): DFlash2's backbone without the
convolutions, block-causal, trained with an 8,192-token window (served with 2,048, `Q27_DRAFT_WINDOW`: no fewer accepted
tokens at a 32K context, shorter steps), and after every layer a code bridge that writes each position's
predecessor into it. A step drafts up to 15 tokens; the top-16 candidates of each position are scored again with the
last layer's write redone for every candidate of the predecessor (a 16 x 16 table per position), and the selector
below walks that table. A sequence verifies 16 rows while its tokens per step stay high and 8 otherwise
(`Q27_SPEC_ADAPT`). In batched steps each sequence verifies 4, 8, 12 or 16 rows of its own (`Q27_SPEC_ADAPT_BATCH`):
the rows are packed, the kernels take each lane's first row and count, and every few steps (8) the engine moves one
lane's rows at a time while that raises the step's expected tokens per ms, from each lane's tokens per step at
the widths it ran (moving averages; untried widths extrapolated) and a model of the step time (about 11 + 0.18 per lane + 1.1 per 16 rows begun + 0.11 per row ms; the GEMMs step up
every 16 rows). The kernels read the split from device memory (`Q27_BATCH_DEV_ROWS`): the step's graph copies it
from a host buffer the engine fills before each launch, and is cached per shape (requests, total rows, longest
request's rows), so a new split runs in the same graph. After the draft, each lane may verify
fewer rows than it drafted (`Q27_SPEC_CUT`): a small kernel turns each lane's table into its expected tokens at every
width (a logistic accept model per position, on the largest probability and the entropy of the row, carried through
the walk's distribution), the host picks the prefixes that maximize the expected tokens minus the recent tokens per ms
times the verify's time (a DP over the total rows), and the verify runs on those rows. The draft and the verify are two
CUDA graphs. `SPEC=dflash2` selects DFlash2, described next.

The DFlash2 draft is [DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2): five non-causal "block diffusion"
layers that read the target's hidden states from five layers, attend to the last 2,048 tokens and propose 7 tokens
in one pass; a low-rank selector chooses among the top-16 candidates at each position. One step drafts 7 tokens
from an anchor and verifies all 8 rows in one forward of the target.

- **Draft in NVFP4.** Its 36 linear layers are quantized at load time (1.2 GiB instead of 3.6). Acceptance is the
  same as with BF16 or FP8 weights and the step is 0.35 ms faster.
- **Draft vocabulary.** The selector's codebook and the draft's lm_head are restricted to 128K token ids
  (`bench/draft-vocab/vocab-128k.txt`), counted from the model's own outputs in Japanese, English and code
  (`tools/draft_vocab.py`). A token outside it can never be proposed, which only lowers acceptance; the output
  distribution is unchanged.
- **Best-first trees for a request alone (DSpine), chains in batches.** Tries of 2 or 4 paths accept 4 to 23% more
  tokens per step but make the step that much longer (`Q27_SPEC_PATHS`). A best-first tree (`Q27_SPEC_TREE`, 16 rows by
  default with DSpine and FP8 / NVFP4 KV) grows its rows from the draft's candidate tables by path probability and
  runs its attention on tensor cores with a per-row path mask: about 8% faster than the adaptive chain. The
  `deterministic` setting keeps chains (bit-identical to plain decoding). Lookup drafting in place of the draft adds
  nothing to an 8-row chain (`Q27_LOOKUP`), but a lookup continuation appended after the draft's deepest path
  (`Q27_SPEC_EXTEND`, up to 16 more rows while copying pays) lets a step accept up to 32 tokens when the output copies
  the context: x1.4 (DSpine) / x2.2 (DFlash2) on a file rewrite; see [decisions.md](decisions.md#speculative-decoding).
- **GDN without state copies.** Verifying 8 rows of a recurrent layer usually needs the state after each row
  (8 state copies per request, 0.9 GiB with DFlash2 in other engines). Here the verify step reads the committed
  state and writes nothing. It saves the small per-token inputs of the recurrence (k, v, beta, g; a few KB per
  token and layer), and the next step's GDN kernel first replays the accepted tokens onto the state, in the same
  kernel and before its PDL wait. One state slot per request is enough.
- **Position-keyed sampling, and rejection sampling without a seed.** A sampled token is a race keyed by the request's
  seed and the token's position in the sequence: each candidate of the row (after temperature, penalties, top-k, min-p
  and top-p) gets an exponential variate from a hash of (seed, position, token id), and the largest probability /
  variate wins, which is an exact draw from the row's distribution. A draft token is accepted when it equals the
  target's own draw at its position, so the output has the target's distribution exactly (chi-square tests in
  `scripts/spec_sampling_test.py`) and, for a seed, is the same tokens as plain decoding, whatever the drafter, the
  draft depth, the batch or a preemption ([decisions.md](decisions.md#sampling)), as long as every row is computed as
  a decode row: chains (with the `deterministic` setting, or `Q27_SPEC_TREE=0`). With greedy decoding, chains and
  plain decoding give identical tokens (`scripts/bench_spec.py --check-greedy`), with the default settings since
  v0.6.2 (the skinny GEMMs' split above). The default best-first tree of a request decoding alone sums its attention
  in another order (its path's keys are not contiguous), so its tokens can differ from plain decoding's after a while;
  the distribution is the same. A request without a seed has nothing to reproduce, so its chains are verified by
  rejection sampling: a draft token x drawn from the draft's distribution q is accepted with probability min(1, p(x) /
  q(x)), else the token is drawn from max(p - q, 0). The distribution is again exactly the target's, and more drafts
  are accepted. Trees, the lookup extension and the `deterministic` setting keep the race, as do the other models'
  engines.
- **Penalties on the device.** Presence and frequency penalties count each sequence's output tokens in a
  vocabulary-sized array on the device (1 MiB per sequence), updated by the accept step itself, so pipelined
  steps need no host round trip. A verify row also counts the draft tokens on its own path, so every row sees the
  history plain decoding would have had, and acceptance stays lossless. The draft's candidate selector takes the
  same penalties on its proposals (the counts plus the tokens already chosen on the walk), so the drafts follow
  the penalized target instead of the repetitions the penalties suppress. The penalties are applied to the 64
  highest logits of a row (one small kernel that re-sorts them), and top-k is taken from those. Requests without
  penalties run the same kernels and graphs as before (`scripts/penalty_test.py` checks the tokens against a host
  implementation and speculative against plain decoding).
- **Logprobs from the verify rows.** With `logprobs` the step also writes, for each token it outputs, the raw
  log-softmax of the row the token came from (before the temperature, penalties and cuts, as vLLM's default) and
  that row's top entries (up to 20). A small kernel after the accept step computes the log-sum-exp of the accepted
  rows only; the top entries come from the sorted lists the sampler takes anyway (a longer list when more are asked
  for, or a copy made before the penalties re-sort them). The results go to mapped host memory by step parity like
  the tokens, so pipelined steps do not overwrite them. Requests without logprobs run the same kernels and graphs
  (`scripts/logprobs_test.py` checks the values against the decode path's log-softmax and speculative against plain
  decoding, `scripts/batch_test.py check --logprobs` batched lanes against each alone).
- **Logit bias and `min_tokens` on the device.** A sequence's `logit_bias` is a list of up to 300 (token, value)
  pairs in device memory (kept with the sequence when it is parked), added to its rows' logits by one small kernel
  before the grammar mask, top-k and penalties; the whole vocabulary is open to it, so a positive bias can raise a
  token from anywhere. The same list carries `min_tokens` as a position: a verify row whose token would come before
  it gets -inf at the end-of-sequence ids, so the ban ends exactly at the right token within a step. The draft's
  selector adds the bias to its candidates, so banned tokens are not proposed. Requests without them run the same
  kernels and graphs as before (`scripts/bias_test.py` checks the tokens against a host implementation, speculative
  against plain decoding, batched lanes against each alone, and `min_tokens` at the exact token).
- **Stops at EOS and `max_tokens`.** A step never commits tokens past them, so the end of a generation is a clean
  prefix of the next turn's prompt ([§9](#9-prefix-cache)). With `ignore_eos` the end-of-sequence ids are ordinary
  tokens of the step.

Acceptance depends on the text: about 6 tokens per step on JSON, 4.5 to 5 on code, 3.5 on English prose and less
on Japanese prose (a property of the draft model, also seen in other engines).

## 8. Prefill

Prefill runs in chunks of 2,048 tokens through the same weights.

- **GEMMs** (`gemm_mma.cu`, P5-12): the engine's own kernels on `mma.sync` with 128 x 128 tiles, TMA loads into a
  ring of shared-memory stages filled by a producer warp, 8 MMA warps and TMA stores (or TMA reduce-adds for the
  residual) in the epilogue. NVFP4 reads the swizzled block scales in place; E4M3 runs the block-scaled MXFP8 MMA
  with unit scales (P5-11: bit-identical to the plain FP8 MMA and twice as fast on this GPU); BF16 (draft context,
  vision) any N and K. The MLP's gate | up GEMM writes silu(gate) * up NVFP4-quantized from its epilogue. FP8
  layers with per-output-channel weight scales and per-token activation scales (unsloth's and Red Hat's
  checkpoints) take their own instantiation of the fp32 epilogue (acc * weight scale * activation scale), so the
  other instantiations compile to the same code as before. Results
  are bit-identical to those of CUTLASS's SM120 kernels, which they replaced: at 400 W they were 2.5-7% faster on
  most prefill shapes (gdn z 1.8-2.7% and BF16 0.5-1% slower) and the prefill 0.6% / 0.0% faster at 19K / 73K. The K
  loop keeps its stage arithmetic on the uniform datapath, the producer warp issues its loads from one elected lane
  without a branch, and the tiles go N fastest unless the weights exceed L2. The GEMMs run at the power limit (P5-3), so instructions and bytes, not stalls, set their speed.
- **Attention** (`attention.cu`, flash attention on tensor cores, `QJET_ATTN_FP8`):
  - FP8 KV cache (mode 2): Q K^T and P V on FP8 MMAs; K and V as stored, Q with a per-row scale, P scaled by 256
    into E4M3. Exponentials in f16x2 with base 2, masking only on the diagonal chunk (P5-10).
  - NVFP4 KV cache (mode 3, default): Q K^T on the native FP4 MMA with K as stored and Q quantized to NVFP4, and
    P V in FP8. V is converted from NVFP4 to E4M3 once per layer and call into a staging buffer (1 KiB per token
    of context), instead of once per CTA (P7-8).
  - FP8 K + NVFP4 V (PK-7): mode 2 with K as stored and V from the same staging buffer.
  - Tiles follow absolute positions (64-token blocks, blocks ending past 1,024 split their keys in two), so a row's
    result does not depend on where a chunk starts.
- **GDN**: a chunked delta rule with chunks of 64 (WY representation: (I + L)^-1 per chunk in FP32 by forward
  substitution, the inter-chunk state update on BF16 MMAs and delta from (I + L)^-1 on F16 MMAs; P5-2, P5-14). Chunk boundaries are fixed at multiples of 64
  absolute positions, and so are the prefill chunk boundaries and the checkpoints. A prefill resumed from a
  checkpoint is therefore bit-identical to one that ran through.
- **Draft context**: only the last 2,048 tokens of a prompt go through the draft.
- **Logits** only for the last token.

At 19K tokens prefill runs at 11,295 tok/s; at 194K, 5,875 tok/s, where attention takes most of the time.

## 9. Prefix cache

In a hybrid model, attention's KV cache can be reused from any position, but the GDN state exists only where it
was saved. The cache is therefore a list of **checkpoints**: a token sequence `[0, pos)`, the KV pages that cover
it (reference-counted, shared between checkpoints of the same conversation) and a copy of the state (GDN in FP32,
convolution, the draft's context ring: 189.9 MiB).

- **What the models share**: the bookkeeping (`engine/src/common/prefix_cache.h`: the pages' reference counts, the pinned
  slots, finding the longest checkpoint, eviction, the positions below) is one for all models. What a checkpoint's slot
  holds and how it is copied is each model's.
- **Where checkpoints are taken**: at message boundaries the server marks (the end of the first message, which
  holds the system prompt and tools; the starts of the last message and of the generation prompt), after the last
  blank line of a final user message (a document followed by a question: a second question about the same document
  reuses all of it; without this the generation prompt's checkpoint, rounded down to 64, often fell just past the
  document and the next question resumed from the last interval checkpoint, up to 8,192 tokens back), where the prompt diverges from the previous
  one, every `CHECKPOINT_INTERVAL` (8,192) tokens inside a long prompt (the last four), and at the end of each
  generation. Positions are rounded down to multiples of 64 ([§8](#8-prefill)).
- **Where they are kept**: in pinned host memory (`STATE_HOST_CACHE`, 4 GiB = 21 checkpoints). Saving copies the
  state to one staging buffer on the GPU and then to the host on a copy stream; restoring copies from the host
  (4 to 6 ms). Eviction is LRU, except that the
  `CHECKPOINT_INTERVAL` ones go first once their conversation has a later one (Qwen3.8-27B has 21 slots, and they would
  push out other conversations). The KV pool also reclaims pages from the least recently used checkpoints.
- **KV pages in host memory** (`QJET_KV_RAM_GIB`, 4 GiB by default; every model): instead of dropping checkpoints, a full pool
  moves the KV pages that only checkpoints hold to pinned host memory, the least recently used checkpoints' first, and a
  request that resumes one copies them back. It moves single pages, and a page that several checkpoints share once for all of
  them: a conversation's checkpoints, and subagents that begin with the same prompt, take its memory once. Which pages move
  and when is `common/prefix_cache.h`'s (`PagePool`, `CheckpointList::make_room` and `restore`), their memory and copies
  `common/kv_pages.h`'s; a model says which arrays its pages lie in. `scripts/kv_offload_test.py` checks it with each model.
- **Lookup** is a linear scan with `memcmp` over the token sequences; there are at most a few dozen checkpoints.
- **Exactness**: the state is kept in FP32 and the boundaries follow the GDN chunks, so a request resumed from a
  checkpoint produces exactly the tokens it would produce without the cache (`scripts/prefix_cache_test.py`).

- **On disk** (`QJET_CACHE_DISK_GIB`, off by default; `common/disk_cache.h`): an engine that stops writes its
  checkpoints to one file, states and KV pages each once, with an index at the end, beside the old file and then renamed
  over it. The next engine reads the index when it starts and an entry only when a prompt starts with it (and it has at
  least 1,024 tokens more than any checkpoint in memory); the entry then is an ordinary checkpoint. Entries of the old
  file that were not used are copied over while there is room. Pages are told apart by a hash of their bytes, so a
  conversation read back and written again shares its pages with the old entries. The engine checks sizes; that the
  weights and settings are the same is in the file's name (`frontend/diskcache.py`: a digest of the library, the weight
  files' names, sizes and times, and the engines' variables). `scripts/cache_disk_test.py` checks it with each model.

An agent's turn after a 20K-token conversation reaches its first token in about 0.2 s: everything but the new tool
output and user message comes from the cache.

## 10. Scheduler and concurrency

Up to `MAX_SEQS` (8; at most 16, Qwen4-35B-A3B 32, NemoChonk 8) requests are in the engine at once. One of them owns the "running" state buffers; the others
are parked ([§5](#5-memory-plan)). KV pages stay where they are; only the state moves, by an in-place swap with a
parking area (about 1 ms).

- **Batched decode** (P6-10): all requests in decode advance in one speculative step. Request z is lane z: its
  8 verify rows are rows 8z to 8z + 7 of every row buffer, so the GEMMs have up to 64 rows and read the weights
  once. Attention, GDN, the draft and the acceptance run as kernels with the lane as a grid dimension; each lane's
  state is passed by pointer (the running buffers or a parking area), so nothing is copied. Each request's tokens
  are bit-identical to running it alone (`scripts/batch_test.py check`), and the kernels of a single request are
  unchanged down to the SASS.
- **Prefill and decode interleave by time**: prefills go first, shortest remaining first (so an agent's short warm
  turn is not stuck behind a long cold prompt; a prompt's rest counts 2,000 tokens shorter per second it has
  waited, so a steady stream of short turns cannot starve a long prompt), one chunk at a time, and every second of prefill gives the decoding
  requests `DECODE_SHARE` (0.5) seconds.
- **Admission** (P7-14): a waiting request starts only if fewer than `target_seqs` requests run (settable through
  `/admin/concurrency`), the KV pool has room for every running prompt plus `KV_RESERVE_TOKENS` (4,096) of output
  each and one more parking area (`ADMIT_KV`), and, if `MIN_SEQ_TPS` is set, one more request would not slow each
  below it (measured per number of requests). Requests start in arrival order.
- **When the KV pool runs out anyway**, the most recent request is suspended: its state becomes a checkpoint, its
  pages go back, and it returns to the head of the queue to resume from the checkpoint once there is room.
- **Requests sharing a prefix** that arrive together: the later one waits until the first has passed the shared
  part, then hits the cache.

A step takes 12.4 / 13.8 / 16.4 / 22.0 ms for 1 / 2 / 4 / 8 requests at short contexts, which is why eight
requests decode about 4.5 times as many tokens per second as one.

## 11. Vision tower

`VISION=host` (the default) keeps the vision tower's BF16 weights (0.86 GB) in pinned host memory. The ViT runs
stage by stage (patch embedding, 27 blocks, the merger), with each stage's weight matrices copied into one of two
staging buffers on a second stream while the previous stage computes. The staging buffers and the ViT's
activations reuse the prefill arena, so images cost almost no VRAM (192 tokens of KV pool). A 1024 x 1024 image
takes 47 ms (43 ms with the weights in VRAM, `VISION=bf16`); outputs are bit-identical between the two.
`VISION=fp8` keeps E4M3 weights (per-row scales) in VRAM: 0.43 GiB, slightly less accurate, faster only for small
images.

- The image processor is the checkpoint's own, so the inputs match the reference. The server reads only each
  image's size from its header (enough for the grid and the token ids) and passes the encoded image on; the engine
  process decodes and resizes (PIL bicubic, as transformers' PIL backend, on 8 threads with the same pixels as one
  call) only the images it has to encode, starting while the request waits. A chat client resends the whole
  history every turn: the images in a cached prefix cost nothing then (a follow-up turn with three 12 MP photos in
  its history: 1.2 s before, 55 ms). The engine normalizes the resized uint8 RGB ((x - mean) / std in
  fp32) and arranges the patches (2x2 merge blocks, repeated over the temporal patch) on the GPU, bit-identical to
  the processor's fp32 `pixel_values` rounded to BF16. A 2048 x 2048 image is 12 MB to send instead of 100 MB of
  fp32 patches, and the 0.3 s that numpy took for those on the CPU is gone.
- Image tokens enter the prompt as out-of-vocabulary ids derived from the image's content. The prefix cache, which
  compares token ids, therefore distinguishes images without any change and skips encoding images that are already
  in a cached prefix. The embeddings are written to a pinned host table (`IMAGE_TOKENS` rows of 10 KiB) that the
  embedding gather reads. The table holds only the images near the prefill call about to run: before each call the
  engine process encodes the images and video pairs it may reach (under two prefill chunks) into rows of images the
  prompt has already passed, so a request may hold any number of images, as an agent's history of screenshots
  grows. An image the prompt runs again (its cached prefix was evicted) is encoded again.
- M-RoPE: rows of an image get (t, h, w) positions; after the last image, positions continue as position + delta
  (one device integer), so decode and the speculative graphs are unchanged, and text-only requests are
  bit-identical to the text path.

**Videos.** The checkpoint's video processor samples 2 frames per second (4 to 768, an even count), resizes all of
them to one size and caps the pixels per frame as qwen-vl-utils does (at most 768 tokens per pair of frames, 12,288
per video; transformers' default from v5.22; `VIDEO_MAX_TOKENS` and `VIDEO_MAX_FRAMES` raise the bounds of a video).
Each pair of frames (the temporal patch) is, to the language model,
an image of its own after its time as text, `<1.3 seconds><|vision_start|>...<|vision_end|>`, with the M-RoPE
positions of an image (transformers' `get_rope_index` splits a video the same way), so the engine's image path
takes it unchanged. In the vision tower a pair differs from an image only in that its patches take the two frames
over the temporal patch instead of one image twice; attention, position embeddings and RoPE stay within the pair.

- The vision tower encodes many pairs of one grid in one pass (attention over each pair's patches: the third
  grid dimension of the attention kernel): the pairs one prefill call reaches, as many as `IMAGE_MAX_PIXELS`
  holds, so a 5-minute video's 300 pairs take a few weight streams (about 20 ms each with `VISION=host`) instead of
  300. The result is bit-identical to one pair per call. The frames are decoded once and kept until the prompt
  has passed the video.
- The engine library reads the container itself (`engine/src/common/video_mp4.cc`: MP4 / MOV, fragmented files and edit
  lists included; every offset and count checked against the file; `engine/src/common/video_mkv.cc`: Matroska / WebM on
  libwebm's `mkvparser`, the frame rate from `DefaultDuration` as libavformat rounds it, else from the frames'
  timestamps; compressed frames (`ContentEncoding`) are refused) and decodes on NVDEC through the driver's
  `libnvcuvid` with its bitstream parser (H.264, HEVC, AV1, VP9; 8 or 10 bits; 4:2:0, and 4:2:2 / 4:4:4 where NVDEC
  decodes them: H.264 and HEVC 4:2:2, HEVC 4:4:4 on an RTX 5090; `engine/src/common/video_nvdec.cu`). A rotation in the
  container (an MP4 track's display matrix, Matroska's `ProjectionPoseRoll`, in quarter turns) is applied as FFmpeg
  applies it: the frames are resized to the turned size and then turned, so a portrait phone video comes upright. No
  FFmpeg: PyAV's wheel doubled the serving image. The server reads the frame count, rate and size from the header
  (`q27_video_probe`, no GPU), enough for the plan (the frames, the size, the token ids and the times); the engine
  process decodes the videos it has to encode while the request waits. Pairs in a cached prefix are not encoded
  again, nor decoded: the decode starts at the closed key frame before the first pair past the prefix (asking a
  4K, 60-second video again with a new question decodes 0.24 s instead of 2.5 s).
- Only the sampled frames leave the decoder: the parser queues four pictures ahead, so decoding overlaps the
  mapping of a wanted one, which is converted to RGB (BT.601 / 709 / 2020 per the stream, each pixel taking its
  2x2 block's chroma as FFmpeg's default conversion does, which is what the reference readers give the model) and
  resized on the GPU in one pass per axis, PIL's bicubic bit for bit (fixed-point weights computed as
  `libImaging/Resample.c` does). Only the resized frames (at most 75 MB for a video) go to host memory, for the
  vision tower's input path.
- Under WSL2 a decode first wakes the GPU (`wake_gpu`): a CUDA context created and destroyed at once raises it to
  P1 for about 6 s, without a clock or power setting. It costs about 0.1 s and, for that long, 0.5 GiB of device
  memory, at most once in 2 s (`QJET_NVDEC_WAKE`; not part of the decode times below). Without it a decode starting
  in P8 could hang until Windows reset the engine (TDR), and the process lost its CUDA context. A decode that loses
  the context all the same returns -4 (`videoproc.DeviceLost`): the engine process exits, the request gets HTTP 503
  (not the 400 of a broken video) and the server starts a new engine.
- One decoding session keeps one NVDEC engine busy (the RTX 5090 has two): a video of 256 frames or more is cut at
  closed key frames (IDR / BLA, not CRA) into one part per engine, decoded at once; a part that shows another number
  of frames than its samples (an open GOP after all) makes the video decode again in one part. 60 s at 30 fps,
  120 frames sampled: 4K AV1 10-bit in 2.65 s (CPU time 1.3 s; FFmpeg on 24 CPU threads: 8.98 s, 43 s of CPU time),
  4K HEVC 10-bit 2.01 s (6.61 s), 1080p H.264 at 20 Mbit/s 1.01 s (1.28 s). Through the API, the 4K AV1 video
  (11,954 prompt tokens) answers in 5.7 s.

## 12. API server

`frontend/server.py` (asyncio, standard library HTTP) implements OpenAI chat completions, completions and the
Responses API (for Codex), and Anthropic messages and count_tokens (for Claude Code), all with streaming.

- The chat template is the checkpoint's Jinja template; reasoning (`<think>`) and tool calls (Qwen's XML format)
  are parsed by one state machine for streaming and non-streaming responses, and tool calls stream one by one.
  The state machine splits only at the marker tokens (the detokenizer writes them as private-use characters):
  the same strings written as ordinary tokens, as the model quotes them in code or in a log it repeats, stay text.
- Special tokens' strings in what a client writes (system, user and tool messages, tool definitions) stay text:
  they are marked before the template renders and encoded without the added tokens, so only the template opens
  and ends turns and places images (`Tokenizer.prompt_ids`; assistant turns, the model's own output, keep theirs).
- **Forced tool calls** (`tool_choice` naming a tool, or requiring any): the request carries tokens the output must
  continue with, `<tool_call>\n<function=name>\n` (for any tool, up to `<function`, as `=name` is often one token).
  Without thinking they follow the prompt at once. With thinking they follow the reasoning: when `</think>` comes
  out, the scheduler drops the step's tokens after it, turns the sequence's state into a prefix cache checkpoint (as
  a preemption does) and runs the prompt, the output and the forced tokens as a new prompt. The checkpoint matches
  when the tokens the step committed past `</think>` were the forced ones (the model was about to call a tool);
  otherwise the reasoning is computed again from an earlier checkpoint (about 0.1 s per 1,000 tokens). The forced
  tokens are output tokens (usage, logprobs with logprob 0) and go through the same parser. Muse Glimmer picks a
  message's recipient itself, so for any tool a forced header is not enough (it may write to the user): a grammar, as
  below, holds the output after the reasoning to a message to one of the tools with a complete call.
- **Structured output** (`response_format`, Responses `text.format`, vLLM `structured_outputs`, Anthropic
  `output_config.format`): the server compiles the format to an llguidance grammar (a JSON schema, any JSON object,
  a regex, a choice or a Lark / GBNF grammar; with tools and `tool_choice: auto`, also tool calls) and the scheduler
  matches every output token against it, from the start or, with thinking, after `</think>`. A masked sequence's
  speculative step runs in two parts: the draft (a graph of its own), then the host writes one bitmask per verify row
  (row i: what the grammar allows after the row's path, the drafted tokens it does not allow leave later rows open),
  and the verify graph copies them to the device and sets the disallowed logits to -inf before the top-k. The target
  distribution is the masked one (as vLLM: mask, then temperature, penalties and cuts) and the draft's proposals stay
  as they were, so the accept step stays lossless; a disallowed draft token is always rejected. No step is launched
  ahead while masked (that saves 0.07 ms per step); the masks cost about 0.07 ms of CPU per step, and the step about
  0.35 ms more in all. Sequences without a format run the graphs they ran before; in a batched step only the masked
  lanes' rows are masked. When the reasoning ends, the step's tokens after `</think>` were sampled without the masks:
  they stay if the grammar allows them (the engine masks from the next step on), else the sequence restarts from the
  prefix cache before the first one it does not allow. Logprobs are those of the masked logits.
- Anthropic `thinking` is honored; with `display: omitted`, the reasoning travels in the signature so that the next
  turn's prompt (and the prefix cache) still has it.
- The server marks message boundaries for the prefix cache and reports, per request, how many tokens came from it.
- OpenAI chat completions and completions also return llama.cpp's `timings` object (`cache_n`, `prompt_n`, `prompt_ms`,
  `predicted_n`, `predicted_ms` and the rates), on the response or the last streamed chunk, which front-ends such as
  llama-swap read (`prompt_ms` includes the vision tower for the images it encodes). With a draft, `draft_n` is 7 per verify step and `draft_n_accepted` the step's tokens minus the
  bonus token, as llama.cpp counts them; they are left out without a draft and with `Q27_SPEC_PATHS` above 1.
- `/metrics` exposes Prometheus metrics; `/admin/concurrency` reads and sets the admission settings. There is no
  authentication: the server is meant to listen on 127.0.0.1 for one user.
- `/ui` is a stats page (`frontend/stats.py`, `frontend/ui/index.html`): the engine process sends a snapshot of its
  requests, KV pool and device memory every 0.5 s while it works and its memory plan once at startup
  (`q27_memory_report`); the server adds NVML samples and a log of requests and engine events, and streams them to
  the page as server-sent events. The page (and `POST /admin/engine`) also stops, starts and restarts the engine
  process: it holds all the VRAM, the server none.
- `/chat` is a chat page (`frontend/ui/chat.html`, one file with no external resources) that calls
  `/v1/chat/completions` from the same origin and keeps conversations in the browser's `localStorage`.
- Settings: the configurator (`frontend/configurator.py`, a program of its own) writes the files, and the server only reads
  them. `frontend/reconcile.py` polls them and applies a change at once, by an engine restart or by a server restart, the
  last two when no request runs. The changes of the stats page and of `POST /admin/settings` take the same way as values
  over the files', kept in memory (`config.Environ.temporary`) until the files change or the server restarts.
- Start settings (`frontend/launch.py`): an engine can start with other weights, KV type, draft, vision tower,
  `MAX_SEQS`, `MAX_TOKENS` or VRAM budget. What each leaves for the context comes from the engine's own memory
  planner: `q27_plan` runs the constructor's planning (the pools, `MAX_TOKENS_FIT`, the KV pool) for a given free
  and total device memory and stops before the first CUDA call, so the prediction is the startup log's numbers
  exactly. A helper process per engine library (libq27, libglimmer) runs the plans, since
  each sets the environment the engine reads and a process loads one engine library. libqwen4 and libnemochonk have no planner:
  `frontend/pool_plan.py` and `frontend/moe_plan.py` compute theirs from sizes in the model's file, measured from the
  engine's memory report (for Qwen4-35B-A3B within 0.1 GiB and 1.2% of the context in ten settings). Every plan also has the
  most host RAM the engine pins, by what it is for, with the prefix cache full.
- Loading (`engine/src/common/prefetch.cc`): the loaders plan the byte ranges they read, `QJET_LOAD_THREADS` threads read
  them ahead into pinned slots (the embedding straight into its pinned table), and the loaders upload them in plan
  order as before. The prefix cache's pinned state slots (4 GiB) are allocated after startup, one by one while the
  engine is idle (`q27_cache_grow`) or when a checkpoint needs one. When host memory runs short
  (`QJET_RAM_RESERVE_GIB`) the cache stays at the slots it has, perhaps none (`scripts/cache_slots_test.py`).

## 13. Correctness

The engine is checked against `reference/`, a PyTorch implementation of the model that dequantizes the checkpoint
and computes plainly.

- **Kernels.** Unit tests (`engine/tests/`) compare every kernel with PyTorch, including boundary cases of pool
  sizes and offsets. The reference model's numerics follow transformers' implementation of the architecture, and
  its activation quantization can be switched off (`golden.py --no-act-quant`) to separate logic errors from
  rounding.
- **W4A4 logits are not reproducible bit for bit across implementations.** A different summation order flips the
  rounding of an FP4 or FP8 activation, and 64 layers amplify it. The reference model itself, run with an FP8
  instead of a BF16 KV cache, differs from itself by a mean KL of 0.036 and 89% top-1 agreement over the golden
  positions. The engine is accepted when its distance to the reference is of the same size: mean KL <= 0.05, top-1
  >= 88%, positions with KL > 0.5 <= 1% (`reference/golden.py`, [benchmarks.md](benchmarks.md)).
  Engine and reference must run the same number of lm_head terms: both take two by default (KL 0.028 between them),
  while the published recordings of NVIDIA's checkpoint have one, as do the floor and the limits above
  (`Q27_LM_HEAD_A4X2=0`, `golden ref --lm-head-terms 1`).
- **Invariants that are tested bit for bit** (they keep the tests simple and catch logic errors that the noise
  above would hide):
  - a verify row equals the decode of the same token (speculative and plain greedy decoding agree),
  - a request in a batch equals the request alone,
  - a prefill resumed from a checkpoint equals the prefill that ran through, at any 64-aligned boundary,
  - parking, swapping and moving KV pages change nothing, nor does lending KV pool memory for a video decode
    (`scripts/lend_test.py`) or mapping the pool through VMM (golden identical with `QJET_KV_VMM=0`),
  - `VISION=host` equals `VISION=bf16`.

  One caveat: the skinny GEMM splits K differently for one row than for several (it is faster), so a decode row
  and a verify row of the same token can differ in the last bit. Tests that compare across row counts set
  `QJET_SKINNY_EXACT=1`; the verify rows of a step and the rows of a batch always use the same split. Likewise a
  tree verify (`Q27_SPEC_PATHS` > 1, `Q27_SPEC_TREE`) sums each row's attention in another order than decode (its
  path's keys are not contiguous), so the tests set `QJET_ATTN_TC=0` for trees: then a tree's rows and decode both
  run on CUDA cores, greedy trees match plain decoding and the chi-square tests pass (batched steps, always on tensor
  cores, are then not compared).
- **Speculative sampling** (`scripts/spec_sampling_test.py`): for each of many seeds, speculative and plain decoding
  must give the same tokens, and the first token's frequencies over the seeds must match draws from the row's own
  probabilities (chi-square test). `--unkeyed` tests requests without a seed: the frequencies of the second and third
  tokens, speculative against plain.
- **Quality options** (weights, KV cache type, attention numerics) are judged on the BF16 original's distributions
  (golden), GSM8K, BFCL, needle retrieval, a Japanese set and images ([benchmarks.md](models/qwen3.8-27b.md#quality)).

## 14. Qwen4-35B-A3B

`engine/src/models/qwen4/` (`libqwen4.so`) runs Qwen4-35B-A3B from unsloth's GGUF files or RadixArk's
NVFP4 release. It shares the server, the
scheduler, the memory budget, the GGUF block kernels, GDN, sampling, the grammar masks, the vision tower's loader
(`common/mmproj.cc`) and video decoding with Qwen3.8-27B; the forward pass, the KV layout, the prefix cache and the
drafters are its own.

**The model.** Hidden size 2048, 40 layers: three GDN layers and one Qwen Sparse Attention (QSA) layer, ten times.
QSA has 16 query and 2 KV heads of 256; an indexer (4 heads of 128) scores the context in groups of four tokens and
each query attends to the best 2,048 tokens only. Every layer's MLP is a mixture of 256 experts of which 8 run per
token, plus a shared expert. The residual stream is four streams of 2048 mixed by learned hyper-connections around
every attention and MLP. An n-gram embedding table (bigrams and trigrams, 10 million rows) adds to the token
embedding. The BF16 checkpoint is 113.6 GB.

**Where it lives.**

| Part | Format | Where |
| --- | --- | --- |
| Experts and the other projections | the GGUF's blocks as they are (`UD-Q4_K_XL`: experts Q4_K to Q6_K, the other projections Q8_0), int8 tensor cores with q8_1 activations as for Qwen3.8-27B's GGUF | 24.7 GB of VRAM |
| n-gram embedding table | IQ4_NL, 11.5 GB (or `QWEN4_PLE_TABLE`'s: up to 16 bits a value) | the SSD, read as tokens need it (`QWEN4_PLE_IO=ssd`, the default); with `ram`, pinned host memory: the GPU reads the 16 rows a token needs (72 bytes each) over PCIe, inside the CUDA graph, on a side stream during prefill |
| KV cache | `KV_DTYPE` (FP8 by default) for K and V, FP8 indexer keys (`QWEN4_IDX_DTYPE`) | 10 layers, 12,160 bytes per token with FP8: 262,144 tokens with four requests |
| Recurrent state | GDN and the convolutions of the 30 GDN layers | 88 MiB per request, parked as with Qwen3.8-27B |
| Drafter | DFlash 2 (RadixArk) or the MTP layer of llama.cpp's MTP GGUF (`QWEN4_SPEC`), one of them loaded | 0.8 GB or 2 GB |

The table is the reason this model fits on a 32 GB card: in VRAM it would leave no room for a KV cache. A token
reads only 16 of its rows, little for the SSD or for PCIe; with the table in host memory the GPU reads them with no round
trip, which keeps decode in one CUDA graph.

**The NVFP4 release** (`release.cc`). The safetensors checkpoint is shown to the loader as a set of views under the
GGUF's tensor names, computed as they are read, so one forward pass and one loader serve both. The BF16 projections
become Q8_0 blocks; the experts stay NVFP4, as one more block type (`GgType::kNVFP4`): 256 values are their 4-bit codes
and 16 scales, whose unused sign bits carry the matrix's own scale. Decoding, and prompt passes of a few tokens, run
them on FP16 tensor cores (`gguf_tile.cu`, below). Passes of 65 tokens or more use FP4 tensor cores
(`gguf_fp4.cu`), which do twice the products per cycle. An NVFP4 activation alone costs accuracy (perplexity +2.5%), so
each activation is split into two NVFP4 terms, the second holding what the first rounded off, and the products are
summed: the accuracy of 8-bit activations, with prefill 15% faster than theirs at 16K tokens. The tiles are built per expert as for
the other types, and the activations are read through the tile's row map instead of being gathered first. A tile is 256
outputs by 64 tokens, one block per SM: its weights and rows move through a ring in shared memory, laid out so that the
tensor cores' reads meet no bank conflicts, and its outputs leave as whole BF16 rows.

**Decode steps** (`hc.cu`, `gguf_tile.cu`, `gg_flow_kernel` in `gguf.cu`). A step of 1 to 8 rows is about a thousand
kernels of a few microseconds. What they compute takes less time than what they wait for, so the kernels are shaped
by three rules:

- A kernel is at most one block per SM, and its warps walk through the work in order, the next tile's weights loading
  while the current one is multiplied. A grid of several waves hides its launch from the kernel after it: programmatic
  dependent launch only overlaps two kernels when every block of the first one is resident.
- An expert's weights are read from DRAM once for all tokens that chose it. The products are FP16: the NVFP4 codes
  become FP16 values, and the activations are not quantized.
- The four streams' read (the update by the sub-layer before, the norm, the down projection, the gates and the mix) is
  two or three kernels instead of seven. The norm's factor belongs to a whole stream and a block's integer codes do not
  depend on it, so the down projection runs on its own 256 values first and is multiplied by the factor afterwards.

Every sum is taken in an order that depends neither on the number of rows nor on a token's row, so a token's values are
the same alone, in a verify of any depth and in a batch.

The depth of a DFlash 2 step is chosen after its draft: the drafter's own probability of each draft, corrected by how
often drafts of that probability were accepted so far, gives the expected tokens of each depth, and the depth with
the most tokens per millisecond is verified (`QWEN4_SPEC_CONF`). A batched step does the same over all its requests: each
drafts up to 7 tokens, the drafts of all requests are ordered by the probability that the run reaches them, and the step
verifies the best of them, as many as give the most tokens per millisecond. So a request copying text gets 8 rows while
one writing prose gets 2.

Steps of 9 to 64 rows (several requests) read their weights as one stream too. The products of the dense layers run one block
per SM that stays on its range of inputs, with the activations staged once, and the experts' two products take their tiles
from a list one after another through rings in shared memory. With a block per tile, every block fills and drains
its own ring, and the last ones leave DRAM idle.

The attention of such a step (`qsa_attn_steps_kernel`), and the drafter's (`df_attn_kernel`), reads a cell's K and V once for
all rows of a request: a block has 64 cells of a KV head, a warp per row, and the scores and the weighted sums are products
on FP16 tensor cores. The cells are cut every 64 whatever their number, so a row's sums do not depend on the other
rows. The router's product and the shared expert's are built to leave most of the GPU free: what routes the experts is the
only thing the experts wait for, and it can only start once every block queued before it has a place on an SM.

Around the layers of a step:

- **LM head** (`head_screen.cu`). Sampling needs the 20 largest of 248K logits, not all of them. A copy of the head's high
  4 bits (half the bytes to read) gives every logit with a known error; the ids whose upper bound (8 standard deviations)
  reaches the 20th largest lower bound, some hundreds, are then computed in full, with the bits the whole product has. The
  drafter's candidates, which need not be exact, come from the same kernels reading the high 2 bits only: the 256 best
  ids by them are computed in full. The copy is stored as two planes of 2 bits for that. With 9 to 64 rows their
  activations do not fit on an SM beside the weights' ring, so a block takes half of the inputs, and the error's deviation is
  bounded by a constant of the id times one of the row (Cauchy-Schwarz) instead of being summed block by block.
- **The drafter's vocabulary** (`QWEN4_MTP_VOCAB`). A token the drafter cannot propose ends the accepted run, and the whole
  head costs 0.1 ms a step more than a part of it. The tokenizer's first 98,304 ids hold nearly all tokens of English and code;
  other languages have half of theirs behind them. So a request drafts from a window of the head, those ids and the special
  tokens, and changes to the whole vocabulary when about 1% of its recent tokens lie outside. The window is read in place:
  the head's last 512 rows, the special tokens among them, are stored once more in front of its first row, which makes
  the window one contiguous matrix.
- **The next draft is launched before the host reads the step** (`QWEN4_SPEC_CHAIN`). The sampler leaves the anchor token and
  the position on the GPU, where the draft takes them from; the commit of the recurrent states and the drafter's new context
  rows run beside it on a second stream. The host needs the tokens only to choose the depth and to send the text: a kernel
  writes them to its memory with a count it polls, since a copy and an event between two kernels left the GPU idle for
  about 30 us.
- **The verify's first layer is launched behind the draft too** (`QWEN4_SPEC_FRONT`). Which rows the verify has is known only
  once the host has read the draft's probabilities, so the embedding, the n-gram rows and layer 0 are computed for the
  anchor and all 7 drafts. By the time they end, the host has chosen the depth and launched the other layers for it.
- **A layer's first weights are read into the L2 cache while the layer before it ends** (`QWEN4_L2_AHEAD`). The product that
  opens a layer reads 27 MB, 17 of its 22 us, and the kernels before it (the residual streams' reads) leave DRAM mostly
  idle. A small kernel beside them reads those weights, 5% of a drafted step. Its strength decides: 25,600 threads with
  one load each on its way are best, and four loads each make the step 5% longer, since the kernels on the critical path
  then wait for memory. (The compiler's unrolling of the loop did just that.)
- **Copied text is verified only where it pays** (`QWEN4_SPEC_EXTEND`). When the tokens after the latest earlier occurrence of
  the text's end agree with all 7 drafts, more of them follow the drafts, up to 32 rows. How many comes from the same
  estimate as the depth: how often such tokens were right at that length of match, against the rows' cost.
- **The drafter's small operations are fused** (`df_proj_conv_quant`, `df_conv_norm`). Its 5 layers read 50 MB each, 32 us, but
  a layer was a chain of 20 kernels, each with about 2 us of latency. A convolution's coefficients, the convolution and
  the quantization of its result are one kernel now, its second half and the next norm another: 12 kernels a layer.
- **n-gram rows** come out of the OS page cache when they are there (`QWEN4_PLE_WARM_FREE_GIB`). The table's file is mapped and
  its pages entered into the page table while it is read at start-up, so a step's 128 rows are 128 copies with
  prefetches (7 us) and not 128 system calls (148 us). If the OS has taken pages back, the rows are read as before.

**Long prompt passes** (`bulk.cu`, `QWEN4_BULK_MIN`). A Q8_0 product on int8 tensor cores converts and scales its sums
every 32 values, and the residual of four streams is 32 KiB a token in FP32: with thousands of rows these, not the
experts, set the time. Passes of 65 tokens or more (192 with a GGUF's experts) therefore run everything else in other
formats:

- The dense products keep 8-bit integers but take one scale per 128 values of both operands instead of 32: a block's
  sum of products is exact, and is converted and scaled once per 128 values, so the tensor cores run near their full
  int8 rate. The Q8_0 weights stay the only copy: each matrix is converted right before its product (about 3 ms of a
  pass, 25 MB of scratch).
- The residual is BF16 from the second layer on, and so is what the kernels hand to each other: each sub-layer's input
  and output, the projections, the recurrent layers' q, k, v and output. An adapter's product stays in FP32. The combine of one sub-layer, the norm of the next one's read and its quantization are one kernel per
  token.
- The indexer scores a tile of 64 tokens by 128 groups on BF16 tensor cores, and each token's 512 groups are selected by
  the scores as FP16 codes, with two histogram passes.
- The sparse attention takes q and the softmax weights in FP8 too. With FP8 K and V in the cache the stored rows are the
  operands as they are: half the products, no conversion, and four blocks fit on an SM instead of two.
- The n-gram rows of the whole prompt are read ahead in order into a ring, by four kernel-AIO queues, so a pass finds
  its rows in memory also when the SSD has never read them.

- The NVFP4 release's routed experts take two kernels a layer. A tile of up to 128 rows of one expert runs gate and up
  together and writes silu(gate) * up as NVFP4 rows; the next one runs the down projection and adds each row, times its
  routing weight, straight into its token's sum. The sums are 16-bit fixed point, two outputs in a word, added by bulk
  atomic reductions. A token's step comes from a bound on its outputs (the norms of its rows times the largest row norm
  of its experts' matrices), so a sum cannot overflow and does not depend on the order of the additions. Before, the
  experts' outputs were written in full, 8 rows of 2,048 a token, and read again.
- The recurrence over blocks of 64 tokens runs a GPU core per value head and 32 columns of its state, which stays in
  registers for the whole pass. The core's 4 warps split a block's products by the key dimension, so the slowest one
  does half as many as before.

At 400 W such a pass is limited by power, not by any one unit: what makes it faster is less energy a token (fewer bytes
through DRAM and L2, fewer conversions), while a shorter stall changes nothing.

The first layer, which adds the n-gram embedding, keeps the arithmetic of the shorter passes. In the last layer only the
keys and values matter to later tokens, so its attention output and its experts are computed for the last row alone, as a
decode step, and only in a prompt's last pass (the MTP drafter, or a call that asks for the logits of every token, needs
them all).

The n-gram layer, the recurrent layers, the attention and the experts never run at the same time, so their work buffers
share one allocation: about 0.24 MiB of VRAM per token of the prefill chunk. The server's default chunk is 5,376 tokens;
beside other requests a prompt advances 2,048 at a time, so they wait no longer for their next tokens.

**A 1M-token context: the KV cache in host RAM** (`QWEN4_KV_RAM_GIB`). The model's native context is 1,048,576
tokens; its KV cache would take 12 GB. The KV pool is a set of CUDA virtual-memory arrays (a K, V, raw-key and
pooled-key array per attention layer, indexed by page): when the VRAM pages run out it maps the next range of every
K, V and raw-key array to pinned host memory (`cuMemCreate` with a host location, 65,536 tokens at a time, one
allocation per array since WSL2 allows a process about a thousand), while the pooled keys of those pages stay in VRAM.
The page tables and the kernels are unchanged: the selection reads the pooled keys of every group in VRAM, and the
attention reads the 512 groups it picks wherever their pages are, over PCIe for host pages (scattered 2 KiB reads run
at 27–29 GB/s). Decode selections change a lot from one token to the next (50–74% of the groups stay, and only
10–19% are among the last 4K tokens), so caching recent or recently selected groups in VRAM would save little; reading
host pages directly costs about 7% of decode at 146K tokens with three quarters in RAM. Prefill is different: each
of a chunk's rows picks its own 512 groups and together they read nearly every page many times. A prefill layer
therefore copies the sequence's host pages into a VRAM staging range first (one allocation mapped into every layer's K
and V arrays, as many pages as one request may have in RAM: about 1 GB at 1M tokens) and its attention reads them
through a page table that points there; the pages written before the chunk are copied on a side stream while the
three GDN layers before the attention layer run. A smaller range (`QWEN4_KV_STAGE_MIB`, the most-read pages staged and
the rest read over PCIe) was 6–16 times slower at prefill. The pool takes host pages only after the VRAM, and returns
them when a reset leaves them free (checkpoint pages move down into VRAM first).

**Steps.** Decode and speculative verify run batched steps over the requests in decode, as with Qwen3.8-27B (each
request's tokens and logprobs are the same as alone). The experts each request routes to differ, so a step's MoE
reads grow with the requests: a step of four takes about 2.3 times one request's. Prefill runs in chunks; at 16K
tokens about half of its time is the dense and grouped MoE GEMMs (power-bound at 400 W), the rest the norms and
hyper-connections, QSA, GDN and the table reads.

**Prefix cache.** As Qwen3.8-27B's ([§9](#9-prefix-cache)): a checkpoint is the sequence's state regions (the
parking area's layout, 88 MiB: GDN and convolution state, the drafters' rows) copied to a pinned host slot, plus
references to its KV pages, which are reference-counted and shared with the sequences that resume from it. The
prefill ends a chunk at each planned position (the server's message boundaries, `CHECKPOINT_INTERVAL` multiples) and
saves one there; a finished request and a suspended one are saved too. A restore copies only the pages the sequence
will write: the partial last page, and with MTP the pages from its first pending row on (the MTP writes those cells
once the next token is known, which differs between sequences). Pages only checkpoints hold count as free for
admission and are evicted oldest checkpoint first.

**Correctness.** There is no reference recording of the BF16 model; the engine is compared with llama.cpp on the same
GGUF (next-token distributions of a prefill and of decoding: KL 0.053 and 0.034 with the FP8 KV cache, where
llama.cpp's own prefill and decode differ by 0.027) and each part with a reference written from the model's
definition. The bit-for-bit invariants of [§13](#13-correctness) (speculative and plain decoding, a request in a
batch and alone, parking) are tested by `scripts/qwen4_test.py`.

## 15. Muse Glimmer 1.5 30B

`engine/src/models/glimmer/` (`libglimmer.so`) runs meta-models' NVFP4 checkpoint of Muse Glimmer 1.5 30B. It shares
the server, the scheduler, the memory planner, the NVFP4 kernels, sampling, the grammar masks and video decoding with
Qwen3.8-27B, and builds Qwen3.8-27B's DFlash 2 drafter again with this model's dimensions; the forward pass, the KV
layout, the prefix cache and the vision tower are its own.

**The model.** Hidden size 6656, 52 layers: three with sliding-window attention (2,048 tokens, RoPE) and one with
attention over the whole context (no position encoding), thirteen times. Attention has 32 query and 2 KV heads of
128, normalized queries and keys without weights, and a sigmoid gate on its output; the norms sandwich attention and
the MLP (SwiGLU, 19,968); the logits are scaled by 1/sqrt(26) and soft-capped at 20. Its native context is 1,048,576
tokens.

**Where it lives.**

| Part | Format | Where |
| --- | --- | --- |
| MLP | NVFP4 weights and activations (W4A4: activations quantized with the checkpoint's static scales), FP4 tensor cores | 15.7 GB of VRAM with the rest of the language model |
| Attention projections | NVFP4 weights (W4A16 in the checkpoint): a GEMV on BF16 activations for decode and verify rows; prefill chunks as W4A4, the activations NVFP4 with a scale per row (the o projection's in two terms) | |
| Embedding, LM head | NVFP4 weights, BF16 activations (W4A16): a GEMV for decode and verify rows, widened to BF16 for prefill GEMMs | |
| KV cache, the 13 global layers | `KV_DTYPE` (INT8 by default): 6.7 KiB per token (`fp8` 6.5, `fp8k_nvfp4v` 5.1, `nvfp4` 3.7) | the paged pool the prefix cache shares: 1.57M tokens with 8 requests and the drafter |
| KV cache, the 39 sliding layers | BF16, a request's last 2,048 tokens only | a separate pool of pages; pages that leave the window go back |
| Drafter | DFlash 2 (meta-models' `-assistant`), 5 layers, NVFP4 W4A16 | 1.8 GB of VRAM |
| Vision tower | MXFP8 and NVFP4 matrices (1.6 GB), widened to BF16 a layer at a time | pinned host memory (`VISION=host`), copied a layer ahead |

**From a GGUF** (`gguf.cc`; llama.cpp's `muse-glimmer`) the matrices stay in their block types, tiled as Qwen3.8-27B's
([section 4](#4-weights)) and multiplied by the same kernels with q8_1 activations; matrices of one type that
lie side by side (q, k, v and the gate; the MLP's two) run as one GEMM. The token embedding stays in pinned host memory
and a step reads its rows from there. Three things differ in the file from the checkpoint: the rows of q and k are
permuted within each head (undone at load, in the vision tower too), the norms are stored as 1 + w, and the vision
tower comes in BF16, which the loader rounds to MXFP8 blocks. The drafter shares the GGUF's LM head.

So the whole native context fits on the card: per token only the global layers keep KV, and the sliding layers'
cost does not grow with the context.

**Steps.** Each speculative step drafts 15 tokens in one pass over the drafter's context (the target's layers 1, 13,
25, 37 and 49 over the last 2,048 positions) and verifies them in one forward of 16 rows; on text that repeats the
prompt (a file being rewritten) a lookup in the request's own tokens extends the verify by up to 16 rows
(`GLIMMER_SPEC_EXTEND`). Every row's token is drawn with its position's key, so the output is that of plain decoding,
greedy or sampled. The small kernels between the large ones (the norms with their residual adds, the preparation of the
queries and keys) are launched while the kernel before them still runs and wait for its output on the device. A single request's step finds its kept path on
the device, commits it (the path's KV cells, the drafter's context) and drafts the next step at once, so the host reads
the tokens and launches the next verify while the GPU works (`GLIMMER_SPEC_CHAIN`). Batched steps compute each request's rows as in a step of its own.
They share a step's rows: every request drafts a best-first tree, and since a tree's first nodes are themselves the
best-first tree of that size, the engine ranks the nodes of all the trees by path probability and verifies the best
nodes within the batch's row budget (`GLIMMER_LANE_SHARE`). A request whose drafts are likely to hold gets more of them in that step, so four requests
accept 4.8 tokens a step each where equal chains of four rows accepted 3.1. The split is made on the device, which also
commits the kept paths and drafts the next step behind them.
When the batch changes, the engine uploads the current draft ring pointers alongside page tables and sampling data.
This lets requests in a different order reuse the same CUDA graph for a given shape. The cache evicts the least
recently used shape when it reaches `GLIMMER_GRAPH_CAP`.
Prefill attention runs on tensor cores; with the FP8 KV cache it reads the keys and values in FP8 and multiplies in
FP8 (`GLIMMER_ATTN_FP8`; with `fp8k_nvfp4v` the NVFP4 values are rounded to FP8 in shared memory for them, with
`nvfp4` both are widened to BF16). An INT8 KV cache (`KV_DTYPE=int8`) has a scale per row of 128 values (a
key or a value of one KV head), and its attention multiplies integers in prefill and in decode: the queries are quantized
to INT8 with a scale per row, Q K^T is a signed MMA over chunks of 64 keys, and P V takes the probabilities as unsigned 8-bit
numbers, the scales of the value rows folded into them. The accumulators are exact 32-bit integers, and the sums over the
chunks are FP32. The sliding layers' prefill runs on the same kernel whatever `KV_DTYPE` is: the BF16 keys and values a chunk
sees are converted to INT8 rows in a work area once a layer (`GLIMMER_PREFILL_SWA`). A query tile splits its keys
4 : 4 : 1 over three blocks, the long ones first, so that the short ones fill the GPU while the last long ones run; the
splits' partial results are normalized BF16 rows.

**The drafter's candidates.** The drafter shares the target's LM head: 202,048 rows of 6,656, 756 MB in NVFP4, read once a
step only to name 16 candidates a position. But the drafter's normed output rows vary in few directions: 512 of them hold
83% of the rows' energy, and nearly all that tells one token from another. So the engine projects the head on those
directions when it loads (64 MB in NVFP4, in place of 84 MB of rearranged block scales), ranks the whole vocabulary
with the projected head, and multiplies only the ids that rank best by the head itself (`engine/src/drafter/draft_head.cu`:
about 16 in each of 32 interleaved parts of the vocabulary; the candidates' logits are thus the head's own). On prompts the
directions were not measured on, 99.2% of the true top 16 are among the best 512 of the projection. The pass takes
0.08 ms instead of 0.49, the drafts are accepted as often, and the output cannot change: the target verifies every
draft. The directions (`bench/draft-vocab/glimmer-basis-512.bin`, 3.4 MB; `tools/draft_basis.py`) were measured on the
drafter's outputs for prompts in many languages; directions taken from the head's weights alone are much worse (88% of
the top 16).

**Prefill.** At 400 W the prefill is power-bound (the clock near 1.95 GHz), so it gains from doing less work rather
than from more parallelism. The attention projections run as W4A4 GEMMs with the activations quantized to NVFP4 per
row (`GLIMMER_PREFILL_W4A4`): with one term the KL to SGLang rose from 0.0373 to 0.0538, nearly all from the o
projection, whose activations therefore take a second NVFP4 term (the quantization of what the first left: 0.0424,
4% slower than one term; `GLIMMER_PREFILL_X2`). The MLP's gate | up GEMM writes silu(gate) * up NVFP4-quantized from its
epilogue, and only the prompt rows inside the drafter's window feed the drafter's context
(`GLIMMER_PREFILL_CTX_SKIP`). A 10K prompt: 8,000 -> 12,600 tokens/s in-process.

**Prefix cache.** A checkpoint keeps the global layers' KV pages in the pool by reference and copies the sliding
window (80 MiB) and the drafter's context (40 MiB) to pinned host memory (`STATE_HOST_CACHE`). Parking a request
moves the same state. As in the other models, checkpoint positions are rounded down to multiples of 64: they cut the
prompt's chunks, and chunks of 64 rows or fewer run on the decode GEMMs, so exact positions (some depend on what the
server saw before) would make a prompt's output depend on the cache's history.

**Images and video.** The vision tower (50 layers of width 1,536: window attention over 32 x 32 patches, every
fourth layer over the whole image; 2D rotary positions, a 32 x 32 position table resampled to the grid) runs per layer
with its matrices widened to BF16 in a scratch buffer; each block's output is rounded to BF16 as transformers'
modules give it, but the residual stream stays in FP32. A 2 x 2 fold, a two-layer adapter, the projection to 6,656 and an RMSNorm without weights give the
language model's rows. Images are resized as the checkpoint's processor does (at most 4,096 tokens of 28 x 28 pixels,
Lanczos); a video's pairs of frames (2 per second) go through the tower as temporal patches, its output averaged over
2 x 2 patches before the fold, at most 256 tokens per pair, each pair after its time as text.

**Correctness.** The engine is compared with SGLang's Muse Glimmer branch on the same checkpoint, at the level of
next-token distributions (KL 0.0445 over 23,040 prefill positions with the FP8 KV cache and the W4A4 prefill projections, 0.0367 before them, where a PyTorch reference of
the model differs from SGLang by 0.031) and of whole answers with images and videos (the same prompts to the token,
the same greedy text up to near-ties). The vision tower is checked against a PyTorch reference in FP32
(`reference/glimmer/vision.py`): it is closer to it than transformers' BF16 modules are. `scripts/glimmer_test.py` tests the bit-for-bit
invariants: speculative steps (with and without the lookup extension) and plain decoding, a parked or checkpointed
request and one that ran through, nearby checkpoint plans, and batched lanes and each request alone.


## 16. NemoChonk Nano 95B A7B

`engine/src/models/nemochonk/` (`libnemochonk.so`) runs Mistral's release of NemoChonk Nano 95B A7B (MXFP4 experts, MXFP8
for the other matrices) and GGUF files of it. It shares the server, the scheduler, the KV pages, the GGUF kernels,
sampling and the grammar masks with the other models; the rest is its own.

**The model.** Width 3072, 40 blocks: 32 with a gated delta product (a recurrent state of 24 heads x 128 x 64, three
Householder updates a token), 8 with sparse multi-query attention (an indexer picks 2,048 positions a token), 28 with a
mixture of 512 experts of which a token uses 10. Three residual streams are read as learned sums and written with a
scale; an MTP block after the last one drafts 3 tokens.

**KV cache.** Pages of 64 tokens, 9 attention layers (the MTP block's included), one K and one V row of 256 values and an
FP8 indexer key of 128 per token and layer. `fp8` is the release's format: E4M3 with a power-of-two scale per 128 values,
5,805 bytes a token. `nvfp4` keeps that scale and stores the values under it as E2M1 with an E4M3 scale per 16 (3,789
bytes); `fp8k_nvfp4v` does so for V only (4,797). The attention kernel reads the codes as they are, one instance of it per
type; the indexer, and so the choice of positions, works on FP8 keys with all three.

**Experts in two places.** The routed experts (46 GiB in MXFP4) do not fit in VRAM. Each is in VRAM or in pinned host
memory, never in both, so a PC with 32 GB of RAM for the engine holds them. A prompt
runs in passes of up to 16,384 tokens: each layer routes all of the pass's tokens, then copies the experts it needs from
RAM to a small stage, 32 at a time, and runs each over all its rows, so an expert crosses PCIe at most once per pass
(about 19 GB in 0.36 s; the rest of a layer runs in chunks of 1,024 tokens). A checkpoint inside a pass does not end it: each
layer's state after the chunk that ends there is saved. In a decode step the CPU computes them (`cpu_experts.cc`, AVX2) while the GPU computes its own: a
layer's kernel leaves the choices and the activations in host memory, a thread answers with the results and a sequence
number the GPU waits for. The rows of a step of more than 8 are grouped by expert over the whole step, so an expert's weights
are read once however many rows use it. Only 14% of the activations between an expert's two matrices are nonzero, so the second matrix is
stored by columns in both memories, and the CPU and a step's kernel read the columns of those alone (64 rows of a column
are one 32-byte sector of the GPU's memory); a prompt's pass turns them back into the tensor cores' order as it loads them. Both sides compute the same integer products and round alike (`expert_math.h`), so the output
does not depend on where an expert is. The experts found in RAM most often in the last steps trade places with the
least used ones in VRAM, copied by the steps' own kernels: WSL2 does not run a copy of another stream beside kernels.
Which experts start in VRAM comes from a table of how often each is used over a few dozen prompts
(`expert_uses.inc`, written by `scripts/nemochonk_expert_uses.py`), so the first answers move fewer.
An expert in RAM costs a step 0.03 to 0.04 ms; the bandwidth of the host's memory is the floor.

**A GGUF's experts** run the same way when their types are Q2_K to Q6_K, IQ1 to IQ4_XS or MXFP4: the joined launch and the CPU
(`cpu_gguf.cc`, AVX2 or AVX-VNNI) decode the blocks, add up the same integers and round in the same order. All types are in one
kernel (`step_gg.cu`), whose blocks hold their weights in rings in shared memory: a multiprocessor must hold two blocks, in 100
KiB, so the types with the widest blocks (Q5_K, Q6_K) come in halves instead of whole tiles. MXFP4 in a GGUF with other block
types is one more of them, in tiles of 136 bytes per 256 values; a file of MXFP4 and floating-point matrices alone runs as the
release does. ggml's blocks are by rows, so the GPU reads the whole second matrix; the CPU uses a copy by columns in ordinary
memory where it has one (`column_copies.cc`), which a background thread writes after an expert moves. A prompt's passes group
the rows by expert as for MXFP4, with the GGUF tensor-core kernels.

**A decode step.** A step takes 4 to 7 ms and has hundreds of short kernels, so launches would dominate. A
step's work that can run at the same time goes in one launch whose blocks take items from a list (`step.cu`), captured
as a CUDA graph; an item reads its weights into the L2 cache ahead of the products. A block loads the weights through a
ring in shared memory and starts on the next item's while it finishes this one's. Steps of up to 8 rows have a kernel of
their own: an item is one row's use of an expert, with no sorting by expert, and a recurrent layer's convolution, state
update and output are one item. It leaves out the code for many rows, since the compiler assigns registers over the whole
kernel and code that never runs made the rest spill. The output matrix (262,144 rows) is
read only where it matters: a 2-bit copy of it (220 MiB) gives every logit approximately, and the full product runs for
the rows that can still be sampled, within 8 standard deviations of the copy's error (`sift.cu`; 0.17 instead of
0.51 ms). A request without `top_k`, `top_p` and `min_p` draws by a race: each token's score is its logit over the temperature
plus Gumbel noise from the position's key, the best score wins, and only the rows whose approximate score can still win
are computed. That test is statistical, not a proof: over the recorded activations the largest error was 6.7.

**Speculative decoding.** The MTP block drafts up to 3 tokens. For a single request the step verifies only as many as
their probabilities are worth, since each row costs experts in RAM. Without a draft model, `lookup.cc` continues text
that repeats with a period in which numbers advance by a constant (tables, JSON arrays, counters) and copied text, by up
to 31 tokens. Every row samples with its position's key, so drafts change the speed only.

**DFlash2 drafter.** The engine can load `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` instead of the MTP block
(`SPEC=dflash2`), or another drafter of its shape (`QJET_DRAFT_MODEL`). It is the code of the other models' drafter (`engine/src/drafter/`) built for this model's dimensions
(`models/nemochonk/draft_dims.h`): 5 layers, 16 query and 2 key/value heads, causal blocks of 16. It reads what the mixers
of blocks 3, 12, 22 and 32 and the output matrix read (`dflash.cc`). Its context, the K / V of the last 2,047 tokens, is a ring in
the sequence's state slot, so parked, batched and checkpointed sequences carry it. A prompt's pass adds the five features
up as their blocks run, and only for the rows within a window of the pass's end or of a checkpoint inside it. The 16
candidates of a position come from the output matrix's 2-bit copy, ranked by their exact logits. A step verifies the
tokens whose probability of being reached is at least `NEMOCHONK_DRAFT_SURE`, the likeliest first when a batch has more
than its 32 rows. With the drafter the MTP block is not loaded: the weights take 1.2 GiB less.

**Host memory.** The start checks what will be pinned against the memory available: it leaves 3 GiB for the server when
it can by shortening a prompt's passes (their buffers take VRAM from the experts), pins fewer prefix-cache slots,
and reads the vision tower from the disk without leaving it in the file cache.

**Correctness.** Compared with a PyTorch reference written from the release's definition (`reference/nemochonk/`) and with
llama.cpp on GGUF files. `scripts/nemochonk_test.py` tests that speculative steps, batched lanes, parked and checkpointed
requests and moved experts give plain decoding's tokens.
