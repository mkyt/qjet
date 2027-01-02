# Muse Glimmer 1.5 30B

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) runs from meta-models' NVFP4
checkpoint or from GGUF files with an engine of its own (`libglimmer.so`): 52 dense layers, of which 39 attend to a sliding window of 2,048
tokens and 13 to the whole context, a sigmoid gate on attention, NVFP4 MLPs and a vision tower of 50 layers.

Contents: [Specification](#specification) · [Weights](#weights) · [How it runs](#how-it-runs) ·
[Settings and behavior](#settings-and-behavior) · [Speed](#speed) · [Quality](#quality) · [Reproduce](#reproduce)

## Specification

| | |
| --- | --- |
| Layers | 52: three with a sliding window of 2,048 tokens and one with attention over the whole context, thirteen times |
| Dimensions | hidden size 6656, MLP 19,968 |
| Weight formats | safetensors (NVFP4): **yes** · GGUF: **yes** |
| Context | 1,048,576 tokens (the model's limit), the KV cache in VRAM |
| KV cache | INT8 by default, 6.7 KiB per token (the 13 global layers): 1,448,640 tokens |
| Requests at once | 8 by default, up to 16 |
| Speculative decoding | DFlash 2, 15 tokens a step |
| Images and videos | yes |
| Host RAM | at least 16 GB (about 6 GB pinned) |
| Profiles | `muse-glimmer-30b-nvfp4` (NVFP4), `muse-glimmer-30b-gguf` |

Design: [architecture.md](../architecture.md#15-muse-glimmer-15-30b).

## Weights

| `WEIGHTS` | Format | Download, with the drafter | What it is |
| --- | --- | ---: | --- |
| `glimmer` | safetensors, NVFP4 | 19.3 GB | meta-models' checkpoint, the tested revision: the fastest |
| `unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL` | GGUF | 21.4 GB | the same speed class in decode, 0.4 times the prefill ([below](#gguf-files)) |
| `ORG/NAME[@REVISION]` | safetensors, NVFP4 | | another NVFP4 checkpoint of the model |
| `ORG/NAME:QUANT`, or a `.gguf` file | GGUF | | another GGUF of the model or a fine-tune |

### NVFP4 (safetensors)

```bash
scripts/download-weights.sh --weights glimmer   # the checkpoint and its DFlash 2 drafter, into ./hf
QJET_PROFILE=muse-glimmer-30b-nvfp4 docker compose up -d serve
```

The checkpoint is 17.4 GB and its drafter 1.9 GB. `WEIGHTS=ORG/NAME` names another quantized (NVFP4) safetensors
checkpoint of the model; its headers are checked before the download.

### GGUF files

```bash
scripts/download-weights.sh --profile muse-glimmer-30b-gguf   # the GGUF, its mmproj GGUF and the DFlash 2 drafter
QJET_PROFILE=muse-glimmer-30b-gguf docker compose up -d serve
```

A GGUF is named as llama.cpp's `-hf` names it ([GGUF files](qwen3.8-27b.md#gguf-files) has the forms and the checks,
which are the same here). The download is the model file, the repository's mmproj GGUF (the vision tower, 3.9 GB in
BF16; not with `VISION=off`) and the DFlash 2 drafter (1.9 GB), which drafts for the GGUF as it does for the NVFP4
checkpoint. The tokenizer, the chat template and the end-of-turn tokens come from the GGUF.

- **Which files run.** One file of llama.cpp's `muse-glimmer` architecture with the block types of
  [Qwen3.8-27B's GGUFs](qwen3.8-27b.md#gguf-files), also mixed from tensor to tensor. Measured: unsloth's `UD-Q4_K_XL`
  and `UD-IQ2_XXS` (10.7 GB). BF16 files and files split in parts are refused before the
  download. NVFP4 inside a GGUF runs too (unsloth's `NVFP4`, 16.4 GB;
  its speed was not measured).
- **The same numbers as llama.cpp.** Against llama.cpp on the same file, KL 0.0043 for `UD-Q4_K_XL` (6,656 positions,
  top-1 97.0%) and 0.0076 for `UD-IQ2_XXS` (2,560 positions). unsloth's `NVFP4` is the exception: 0.044 against llama.cpp
  (6,656 positions), but 0.0048 (top-1 96.9%, 23,040 positions) against SGLang running meta-models' NVFP4 checkpoint;
  llama.cpp on that file is itself 0.036 from SGLang.
- **Not the same model as the NVFP4 checkpoint, to the digit.** The two are different quantizations: KL 0.02–0.07
  between them on code and English and 0.10–0.44 on the Japanese texts, with llama.cpp as with QJet. Which of them is
  closer to the unquantized model was not measured.
- **Memory.** `UD-Q4_K_XL` takes 13.9 GiB of VRAM, the token embedding (0.7 GiB) stays in pinned host memory, and the
  pool holds 1,605,248 tokens with the profile's settings (NVFP4 checkpoint: 1,491,520). The vision tower's matrices are kept in
  MXFP8 (1.9 GB, pinned host memory with `VISION=host`).

## How it runs

- **Weights.** 15.7 GB on the GPU as the checkpoint stores them: NVFP4 weights and activations in the MLPs (FP4 tensor
  cores), NVFP4 weights in attention, with BF16 activations in decode and NVFP4 activations in prefill.
- **A 1M-token context in VRAM.** Only the 13 global layers keep the whole context (INT8: 6.7 KiB per token), the others
  their window: with eight requests, the vision tower and the drafter, the pool holds 1.49M tokens. A 931K-token
  prompt is answered after 427 s, all 24 needles found at 119K, 477K and 931K tokens.
- **Speculative decoding** with its [DFlash 2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
  (15 tokens a step) and the lookup extension, batched across requests; every token is the one plain decoding of the
  request alone gives (`scripts/glimmer_test.py`).
- **Images and videos** as the checkpoint's processor prepares them (Lanczos resize, 2 frames per second, each pair of
  frames after its time), checked against SGLang's Muse Glimmer branch: the same prompts to the token.
- **Its chat format**: reasoning, answers and tool calls go to different recipients; the server turns them into
  `reasoning_content`, `content` and `tool_calls` (and the Anthropic and Responses forms), with `reasoning_effort`
  low / medium / high / xhigh.
- **Quality.** Next-token distributions against SGLang on the same checkpoint: KL 0.0445 with the default NVFP4
  activations in the prefill's attention projections (0.0367 before them; a PyTorch reference differs from SGLang by
  0.031). GSM8K 95.3%, BFCL 93.6%, Japanese on par with Qwen3.8-27B
  ([Quality](#quality)).

## Settings and behavior

### Context and KV cache

Of its 52 layers, 13 attend to the whole context (their KV is the paged pool the prefix cache shares, `KV_DTYPE`) and
39 to the last 2,048 tokens (BF16, only that window per request), so the KV is about 6.7 KiB per token with INT8 (the
default; 13 with BF16, 6.5 with FP8, 3.7 with NVFP4): the native 1,048,576-token context with 8 requests at once and the drafter on a
32 GB card (a pool of 1.45M tokens the requests share, with the vision tower's buffers). INT8 is the default: more accurate
than FP8 and faster at long contexts ([KV types](#kv-types-of-the-global-layers)); BF16 does not hold 1M (262K it does). A needle test
finds 24 of 24 needles at 119K, 477K and 931K tokens (the 931K prompt: 427 s with the FP8 attention below, 765 s
without). A prefix-cache checkpoint keeps its global KV pages in the
pool and copies the sliding window (80 MiB) and the drafter's context (40 MiB) to pinned host memory
(`STATE_HOST_CACHE`); when the pool is full, pages that only checkpoints hold move to host memory too (`QJET_KV_RAM_GIB`).

### Speculative decoding

Speculative decoding (`SPEC`, on when the drafter is downloaded) uses meta-models' DFlash 2 drafter
(`Muse-Glimmer-1.5-30B-NVFP4-assistant`, 5 layers, NVFP4 W4A16, 1.8 GB): each step drafts 15 tokens in one pass over
the drafter's context (the target's layers 1, 13, 25, 37 and 49 of the last 2,048 positions) and the target verifies
them in one forward of 16 rows; every row's token is drawn with its position's key, so the output is the same as
without the drafter (greedy and sampled). One request, in-process, 256 tokens (RTX 5090 at 400 W): 2.9–6.9 tokens per
step greedy and 2.4–5.2 at temperature 1.0 (Japanese prose, English story, Python, arithmetic, C++ with Japanese
comments), 161–382 tokens/s greedy (a step of 16 rows: 18 ms). Without the drafter, one token per step: 77 tokens/s at a 1K context, 73 at 16K,
68 at 60K (decode attention splits each row's keys over 64 blocks). Prefill (FP8 KV, with the drafter; the W4A4 projections, `GLIMMER_PREFILL_W4A4`): 12,600 tokens/s for a 10K prompt, 11,200 for 40K (in-process); through the server 11,700 / 12,200 / 11,000 / 9,500 for 2.6K / 10K / 40K / 80K prompts (W4A16 projections: 8,000 for 10K). A request with grammar masks
is drafted first, then each verify row is masked by the grammar after the drafts before it (the same tokens as
without the drafter; 91 / 117 tokens/s greedy / sampled on a JSON answer, 77 one token at a time). Requests with
logprobs, logit bias or penalties decode one token per step.

### Chat format

The chat API takes the model's message format: the reasoning (`reasoning_content`), text for the user, and tool calls
(`<atem:function_calls>`, one per message, parallel calls as consecutive messages); `reasoning_effort` is `low`,
`medium`, `high` or `xhigh` (the template's default; [all values](../api.md#reasoning-effort)). The template has no thinking switch: thinking off
(`enable_thinking: false`, `reasoning_effort: "none"`) renders an empty reasoning message, so the model answers or calls
a tool at once; the server renders the history's assistant turns with the same empty reasoning, so a conversation's
next turn reuses the cached outputs. The sampling defaults are the checkpoint's (temperature 1.0, top_p
0.95, top_k 64).

### Images and videos

Images (`VISION=host` by default): the server resizes them as the checkpoint's processor does (the patch grid closest to
the image's aspect ratio with at most 4,096 tokens, Lanczos) and expands the template's `<|patch|>` to
`<|image_start|>`, a token per 28 x 28 pixels and `<|image_end|>` (as transformers' and vLLM's processors). The vision
tower (50 layers, window attention with a full-attention layer every fourth) runs its MXFP8 / NVFP4 matrices widened
to BF16 per layer, the residual stream in FP32: a 1036x1036 image (1,369 tokens) takes 175 ms, 616x392 (308) 40 ms.
Its embeddings are closer to an FP32 run of the tower than transformers' BF16 modules are (relative error 0.13 against
0.16), and with the same prompt the answers match SGLang's up to near-ties (log-probabilities within 0.05 on average).
`scripts/vision_quality.py`: 69 of 70.
Videos as vLLM's and SGLang's Muse Glimmer processors: 2 frames per second (at most `VIDEO_MAX_FRAMES`, the
checkpoint's 600), each frame resized (Lanczos, on the GPU after NVDEC) to at most 256 tokens of 56 x 56 pixels, a pair
of frames through the tower as one temporal patch and its output averaged over 2 x 2 patches (the checkpoint's
`video_compression_ratio` 4) before the fold: `<|vid_start|>`, then per pair `Time: 1.0s` and its tokens,
`<|vid_frame_separator|>` between pairs, `<|vid_end|>`. A 1080p video takes 252 tokens per second and 123 ms of the
tower per second (300 s, the most frames: 75,600 tokens, 37 s). The prompts are SGLang's to the token, the answers
the same up to near-ties.

### Concurrent requests

The requests decoding at once (`MAX_SEQS`, 8 by default and 16 at most) run batched steps: one forward over every
request's verify rows (each reads its own positions and pages), each row computed as in a step of its request alone, so
the tokens are the same as one at a time (greedy and sampled). The requests share the rows of a step
(`GLIMMER_LANE_SHARE`): each drafts a best-first tree, and the most probable nodes of all the trees are verified, 16 rows
with 2 requests, 32 with up to 8 and 4 a request above that, so that rows go to the text that can use them. A step with a
masked request gives each `GLIMMER_LANE_ROWS` rows instead (drafted before the masks are written); requests with
penalties, logit bias or logprobs verify their last token alone.
With the server, 1 / 4 / 8 requests decode 380 / 1,030 / 1,396 tokens/s in all ([Speed](#speed)). In-process, 16 requests
reach 1,900 with a reasoning prompt and 1,465 with code, against 1,530 and 1,185 with 8.

## Speed

v0.16.0 (2026-12-29), each model's defaults, the same scripts and settings ([All models](../benchmarks.md#all-models)):

| On one RTX 5090 at 400 W, through the server | Muse Glimmer 1.5 30B | Qwen3.8-27B (`gdnfp4`) |
| --- | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s) | 357 / 614 / 255 | **452 / 660 / 259** |
| Concurrent requests, total: 1 / 4 / 8 (tok/s) | **380 / 1,030 / 1,396** | 292 / 924 / 1,353 |
| Prefill of 19.5K / 73K / 152K-token documents (18.2K / 67.9K / 141K of its tokens; tok/s) | **11,818 / 9,909 / 8,055** | 11,477 / 8,958 / 6,771 |
| Time to first token for the 152K-token document | **17.5 s** | 22.4 s |
| Context of one request, KV cache in VRAM | **1,048,576 tokens** | 262,144 tokens |
| BFCL v3, all 1,000 | **93.6%** | 90.1% (GGUF `UD-Q4_K_XL`) |

### GGUF

`muse-glimmer-30b-gguf` (unsloth's `UD-Q4_K_XL`) through the server, 400 W, 2026-12-28, one run (decode: the median of
3); the NVFP4 column is of v0.14.0, before v0.16.0's changes to the decode:

| | GGUF `UD-Q4_K_XL` | NVFP4 |
| --- | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s) | 318 / 498 / 190 | 321 / 548 / 244 |
| Concurrent requests, total: 1 / 8 (tok/s; 1,024 tokens each, NVFP4 4,096) | 399 / 924 | 373 / 1,038 |
| Time to first token, 18.2K / 141K tokens | 4.9 / 44.2 s | 1.56 / 17.6 s |
| Synthetic images, 70 questions | 69 | 69 |

Prefill is slower as with Qwen3.8-27B's GGUFs: the blocks are multiplied in 8-bit integers on the CUDA cores, the NVFP4
weights on the tensor cores.

### Detailed runs

`WEIGHTS=glimmer` (meta-models' NVFP4 checkpoint, `QJET_PROFILE=muse-glimmer-30b-nvfp4`) with the defaults of then: the global
layers' KV cache in FP8 (INT8 since), its DFlash 2 drafter with the lookup extension, `MAX_SEQS=8`, `MAX_TOKENS=1048576`,
`VISION=host`. Measured on 2026-12-20 on v0.13.0 (the serve image built from the tag), the same GPU, power limit, host and
scripts as above. The Qwen3.8-27B column repeats the 2026-12-28 runs of `gdnfp4` with DSpine. Glimmer's tokenizer
makes the long documents shorter: the documents of 19.5K / 73K / 152K Qwen tokens are 18.2K / 67.9K / 141K.

| Through the server | Muse Glimmer 1.5 30B | Qwen3.8-27B (`gdnfp4`) |
| --- | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s, median of 3) | 339 / 591 / 231 | 492 / 696 / 257 |
| ... range | 324–348 / 587–603 / 219–237 | 376–530 / 648–699 / 256–272 |
| Concurrent, sum at C=1 / 4 / 8 (tok/s; reasoning prompt, 4,096 tokens each, 2 runs) | 389 / 696 / 1,023 | 284 / 856–868 / 1,303–1,305 |
| Concurrent, wall at C=8 (tok/s) | 983 | |
| Prefill of 18.2K / 67.9K / 141K tokens (tok/s, cold) | 11,669 / 9,752 / 7,910 | |
| Time to first token, the same documents (19.5K / 73K / 152K Qwen tokens) | 1.56 / 6.96 / 17.9 s | 1.68 / 8.06 / 22.2 s |

The concurrent runs sample at the model's defaults (temperature 1.0, top_p 0.95, top_k 64). The model is dense
(15.7 GB of NVFP4 weights on the card); the drafter proposes 15 tokens a step and a step verifies 16 rows (more with
the lookup extension when the answer copies the context).

### Agent sessions and long documents

- **agent**: one session: time to the first token of a later turn 0.62 s (p50), decode 334 tok/s (p50), 99.6% of the
  reusable prompt tokens from the prefix cache. Four at once: 1.30 s, 120 tok/s each, 99.99%.
- **longctx**: a follow-up question on the same document: 18.2K tokens 0.06 s (first question 1.56 s), 67.9K 0.12 s
  (6.96 s), 141K 0.22 s (17.9 s).

### KV cache capacity

Only the 13 global layers keep the whole context (INT8 K and V, 2 heads of 128 and their scales: 6.7 KiB per token); the 39
sliding-window layers keep their last 2,048 tokens. With `MAX_SEQS=8`, the vision tower in host memory and the
drafter, the pool holds 1,448,640 tokens (9.26 GiB; 1,491,520 with FP8): the full 1,048,576-token context of one request, or eight
requests sharing about 1.45M tokens. `KV_DTYPE=bf16` does not fit 1M; `nvfp4` costs KL (0.0400 against 0.0367, measured before the NVFP4 prefill projections).

### A 1M-token context

`scripts/needle_test.py` (8 access codes spread through filler code, `temperature` 0) at 119K, 477K and 931K tokens:
24 of 24 codes. The 931K-token prompt takes 427 s to the first token (about 2,180 tok/s: the global layers' attention
reads the whole context). A 921K-token prompt also runs at the end of the soak test below, after 1,000 other requests,
in 415 s.

### KV types of the global layers

`KV_DTYPE`, in-process with one request, `MAX_TOKENS=131072` and the drafter (2026-12-27, one run each, 400 W). KL and
top-1 are against SGLang over the golden prompts: 23,040 prefill positions, and the last 128 tokens of six prompts
decoded one at a time.

| | `fp8` | `int8` (default) | `fp8k_nvfp4v` | `nvfp4` |
| --- | ---: | ---: | ---: | ---: |
| KV per token | 6.5 KiB | 6.7 KiB | 5.1 KiB | 3.7 KiB |
| KV pool, tokens | 1,761,088 | 1.71M | 2,254,208 | 3,130,816 |
| Prefill at 60K / 120K, tok/s | 10,618 / 8,763 | 11,402 / 9,507 | 10,459 / 8,331 | 8,604 / 6,247 |
| Plain decode at 120K, tok/s | 74.8 | 76.7 | 74.9 | 74.9 |
| KL, prefill / decode | 0.0425 / 0.0340 | 0.0410 / 0.0324 | 0.0434 / 0.0349 | 0.0458 / 0.0368 |
| Top-1, prefill / decode | 90.4 / 93.6% | 90.6 / 93.5% | 90.4 / 94.0% | 90.3 / 92.3% |

The `int8` column is from 2027-01-01, with the sliding layers' prefill attention in INT8 too (`GLIMMER_PREFILL_SWA`); the others
are with it in FP8, where `int8` gives 11,012 / 9,215 tok/s and a prefill KL of 0.0421. `fp8` measured again that day gave the same
KL, 10,602 / 8,742 tok/s and 72.2 tok/s. A
drafted step takes as long with either at a 1K context, and with `int8` 15.1 ms against 16.0 at 64K and 16.1 against 17.9 at
120K.

Most of the KL in the table is the 4-bit rounding of the activations, not the KV cache. The GGUF weights (`UD-Q4_K_XL`) have
none of it, so they show what the KV type alone costs: KL to the same weights with a BF16 KV, 23,040 positions.

| | `fp8` | `int8` |
| --- | ---: | ---: |
| Read in rows of 16, as decode does | 0.00172 | 0.00119 |
| Read in prefill chunks, the sliding layers in FP8 | 0.00386 | 0.00339 |
| Read in prefill chunks, the sliding layers in INT8 (the default) | 0.00227 | 0.00161 |

## Quality

The engine is compared with SGLang's Muse Glimmer branch (`lmsysorg/sglang:dev-cu13-muse-glimmer-15`) on the same
checkpoint: next-token distributions over the 23,040 prefill positions of the golden prompts, KL 0.0410 with the defaults, most of it from the NVFP4 activations in the prefill's attention projections
(before them 0.0367, BF16 KV 0.0364) where a PyTorch reference of the model differs from SGLang by 0.031; with images and videos, the same prompt
ids to the token and the same greedy text up to near-ties. Tasks through the server, thinking off, greedy:

| Task | Muse Glimmer 1.5 30B | Qwen3.8-27B, GGUF `UD-Q4_K_XL` | Qwen4-35B-A3B |
| --- | ---: | ---: | ---: |
| GSM8K (300 fixed questions) | 95.3% | 95.7% | 95.3% |
| BFCL v3 simple / multiple / parallel / parallel_multiple | 97.5 / 96.5 / 89.5 / 87.0% | 97.0 / 96.5 / 78.5 / 81.5% | 90.2 / 90.5 / 63.5 / 73.0% |
| BFCL v3, all 1,000 | 93.6% | 90.1% | 81.5% |
| Japanese: JSQuAD EM / F1, ja-en / en-ja chrF, XL-Sum ROUGE-L | 88.7 / 96.3, 60.0 / 39.2, 29.7 | 89.3 / 96.7, 59.3 / 37.2, 28.6 | |
| Synthetic images, 70 questions (`scripts/vision_quality.py`) | 69 | 67 | |

A 30-minute soak test with eight workers (`scripts/soak_test.py`: agents, cancellations, documents of up to 148K
tokens, images) ran 1,047 requests without a failure; a later 6-minute run after the fixes of `507f5d1` gave the same
greedy answer before and after. The speculative steps, parking, checkpoints and batched lanes give the same tokens as
plain decoding of each request alone (`scripts/glimmer_test.py`).

## Reproduce

```bash
scripts/download-weights.sh --weights glimmer
QJET_PROFILE=muse-glimmer-30b-nvfp4 docker compose up -d serve
uv run scripts/bench_agentic.py --label decode --scenarios decode --decode-reps 3
uv run scripts/bench_concurrent.py --label concurrent --prompts reason --concurrency 1,4,8 --max-tokens 4096 --reps 2 \
  --extra-body '{"temperature":1.0,"top_p":0.95,"top_k":64,"presence_penalty":0}'
uv run scripts/bench_agentic.py --label agent --scenarios agent,longctx
uv run scripts/bench_agentic.py --label prefill-s0 --seed 0 --scenarios longctx --longctx-tokens 32000,120000,250000
```

The runs are [results/](../results/) `20261220-*-glimmer-*.json`.
