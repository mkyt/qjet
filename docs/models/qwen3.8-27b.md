# Qwen3.8-27B

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) is a dense model with images and videos. QJet runs it from NVFP4
checkpoints (safetensors) or from GGUF files, with the engine library `libq27.so`.

Contents: [Specification](#specification) · [Weights](#weights) · [How it runs](#how-it-runs) ·
[Long context on a 32 GB card](#long-context-on-a-32-gb-card) · [Speed](#speed) · [Quality](#quality)

## Specification

| | |
| --- | --- |
| Layers | 64: 48 of Gated DeltaNet (linear attention with a recurrent state), 16 of full attention |
| Dimensions | hidden size 5120, MLP 17,408, vocabulary 248,320 |
| Weight formats | safetensors (NVFP4): **yes** · GGUF: **yes** |
| Context | 262,144 tokens (the model's limit) |
| KV cache | NVFP4 by default, 18 KiB per token; 601,856 tokens with `gdnfp4`, 521,600 with the GGUF `UD-Q4_K_XL` |
| Requests at once | 8 by default, up to 16 (`MAX_SEQS`) |
| Speculative decoding | DSpine (default) or DFlash2 (`SPEC=dflash2`) |
| Images and videos | yes |
| Host RAM | at least 16 GB (about 8 GB pinned) |
| Profiles | `qwen3.8-27b-nvfp4` (NVFP4, the default settings), `qwen3.8-27b-gguf` |

Settings: [configuration.md](../configuration.md#profile-settings). Design: [architecture.md](../architecture.md), sections 2 to 13.

## Weights

| `WEIGHTS` | Format | Download, with the draft | What it is |
| --- | --- | ---: | --- |
| `gdnfp4` (default) | safetensors, NVFP4 | 23 GB | NVIDIA's checkpoint with its Gated DeltaNet projections in NVFP4 too: the fastest |
| `nvidia` | safetensors, NVFP4 | | NVIDIA's checkpoint as it is |
| `quasar` | safetensors, NVFP4 | | QUASAR's checkpoint |
| `ORG/NAME[@REVISION]` | safetensors, NVFP4 | | another NVFP4 checkpoint of the model, such as a fine-tune ([below](#nvfp4-checkpoints-safetensors)) |
| `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` | GGUF | 22.7 GB | the closest to the original, slower ([below](#gguf-files)) |
| `ORG/NAME:QUANT`, or a `.gguf` file | GGUF | | another GGUF of the model or a fine-tune |

How to download them: [Downloads](README.md#downloads).

### NVFP4 checkpoints (safetensors)

Fine-tunes of Qwen3.8-27B published in NVFP4 load as well, when they are quantized like NVIDIA's checkpoint
(modelopt), QUASAR (compressed-tensors) with 4-bit activations, or unsloth's and Red Hat's mixed-precision
checkpoints (FP8 layers with per-channel scales and per-token activations), for example
[ukisai/Swift-1.5-Qwen3.8-27b-NVFP4](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b-NVFP4):

```bash
python3 scripts/download_weights.py --weights ukisai/Swift-1.5-Qwen3.8-27b-NVFP4   # (HF_HOME=hf for the compose services)
WEIGHTS=ukisai/Swift-1.5-Qwen3.8-27b-NVFP4 docker compose up -d serve
```

Before downloading, the script runs the engine's own checks on the checkpoint's safetensors headers (a few hundred
KB), so a checkpoint it cannot serve (weight-only NVFP4A16, mixed precisions, other engines' formats) is
refused with the tensor at fault rather than after 20 GB. The checks need the engine library: they run in the
Windows package and in the `dev` container (`docker compose --profile dev run --rm dev-cpu python
scripts/download_weights.py ...`, which writes to `./hf`), and are skipped with a note from a plain host Python. A
BF16 `lm_head` is quantized to NVFP4 at load. To serve a downloaded checkpoint, choose it in the configurator, which saves
it as a preset of yours. It is also among the start settings of the stats page, to try it until the server restarts, if
its tokenizer has the vocabulary of the profile's model. Prompts are rendered with its own chat template.

Swift-1.5 passes the API and image tests. The DFlash2 draft, trained on the original model, keeps its acceptance on
it (4.13 tokens per verify step against 4.10 with gdnfp4); it decodes 298 / 1,300–1,324 tok/s (one / eight requests)
against 322 / 1,389 with gdnfp4 on the same server, as its GDN projections are FP8 like NVIDIA's checkpoint. Quality
is the fine-tune's own: it is not compared with a reference here.

[unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) is a quantization of the model itself
with its own chat template. On the golden prompts its KL to the BF16 model is
0.0259 (top-1 agreement 90.86%), against 0.0343 for NVIDIA's checkpoint and 0.0426 for gdnfp4, at 21.65 GB of
weights (KV pool 393,920 tokens) and 289–291 / 1,299–1,310 tok/s (one / eight requests; gdnfp4 322 / 1,383–1,396 on
the same build).

GGUF files of the model and its fine-tunes: [Models and downloads](README.md#downloads).

#### Layouts, tokenizers and drafts

`WEIGHTS=ORG/NAME[@REVISION]` serves another NVFP4 checkpoint of Qwen3.8-27B from the Hugging Face cache. The engine
takes the layouts it already reads: the modelopt one of NVIDIA's checkpoint (projections in FP8 or NVFP4) and the
compressed-tensors one of QUASAR, with NVFP4 activations (W4A4) and the model's dimensions. A BF16 `lm_head` (kept by
QUASAR and its fine-tunes) is quantized to NVFP4 at load, with the block scales chosen for the smallest error (on
QUASAR: KL to the BF16 model 0.0469, against 0.0462 with NVIDIA's NVFP4 `lm_head`). An NVFP4 `lm_head`, either kind,
takes its activations in two terms (`Q27_LM_HEAD_A4X2`). The compressed-tensors
"mixed-precision" layout of unsloth's and Red Hat's checkpoints loads as well: FP8 weights with per-output-channel
scales (the GDN and attention projections, the last eight MLPs, unsloth's `lm_head`) run as they are, with the
activations quantized per token at run time as the checkpoint specifies (`gemm_fp8_scaled`, `skinny_fp8_scaled`);
an FP8 `lm_head` gives the logits itself, and the DFlash2 draft reads an NVFP4 copy of it made at load (with the
draft vocabulary, only to build its own head: the copy then lives in the KV pool during the load and takes no VRAM
afterwards). Weight-only checkpoints
(NVFP4A16), other engines' formats and checkpoints that mix in other types are refused with the tensor at
fault (GGUF files: [below](#gguf-files)). `scripts/download_weights.py` runs the engine's checks on the safetensors headers before it downloads anything
(it needs the engine library, `QJET_LIB`).

The stats page lists the downloaded checkpoints of the model under the start settings. There the server keeps the
tokenizer of the profile in use, so it takes only weights whose tokenizer has the same ids (vocabulary, merges, added
tokens); a checkpoint with another one needs a profile of its own (the configurator makes it), which brings its tokenizer. A
`tokenizer.json` that another transformers version rewrote (e.g. Huihui's abliterated checkpoint: another
pre-tokenizer pattern) counts as the same, and the server keeps its own. Prompts are rendered with the chat template
of the weights the engine runs (e.g. unsloth's, which merges several system messages and takes conversations without
a user message), switched with the engine. The DFlash2 draft was trained on the original
model: it stays correct on a fine-tune (the target model checks every token), but accepts fewer tokens the further
the fine-tune drifts.

### GGUF files

`WEIGHTS` takes a GGUF of Qwen3.8-27B (llama.cpp's `qwen35` export, a fine-tune's too) the way llama.cpp's `-hf`
names it:

| `WEIGHTS` | File |
| --- | --- |
| `ORG/NAME:QUANT` | the file of that quantization in the repository's main branch: its name ends with the tag (case-insensitive), e.g. `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` -> `Qwen3.8-27B-UD-Q4_K_XL.gguf` |
| `ORG/NAME@REVISION:QUANT` | the same at a commit, branch or tag |
| `ORG/NAME` | for a repository of GGUF files: `Q4_K_M`, as llama.cpp, or the repository's only model file |
| a path ending in `.gguf` | that file |

`scripts/download_weights.py --weights ORG/NAME:QUANT` downloads the one file and the repository's mmproj GGUF (the
vision tower, `mmproj-BF16.gguf`; not with `VISION=off`); nothing else is needed. The server makes `tokenizer.json`,
the chat template and the end-of-turn tokens from the GGUF's header (once per file, under
`$HF_HOME/qjet/gguf/`), and the engine reads the vision tower from the mmproj GGUF next to the model file
(`QJET_MMPROJ` names another). Before it downloads, the script reads the file's header (a few MB) and refuses a GGUF
the server would not run:

- another model than Qwen3.8-27B's text model (architecture, width, layers);
- block types the engine does not run. It runs Q4_0, Q4_1, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ1_S,
  IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4 and NVFP4 (and F32 for the norms and the GDN's
  small tensors), and F8_E4M3 for the attention and GDN projections, but no F16 or BF16 matrices. NVFP4 and F8_E4M3
  keep a matrix's scale in the tensor `<name>.scale` (NVFP4 without one: 1). Of unsloth's files every one qualifies
  except `UD-Q8_K_XL` (BF16 attention projections and `lm_head`);
- another vocabulary than Qwen's (the byte-level BPE with Qwen's pre-tokenizer, its 248,044 normal tokens and the
  ids of the end-of-turn, vision and reasoning marks), or no chat template (`tokenizer.chat_template`);
- a file split in parts (`-00001-of-0000N`; `llama-gguf-split --merge` makes one file).

The server checks the same when it starts. [`reasoning_effort`](../api.md#reasoning-effort) works the same with every
checkpoint. Prompts are rendered with the GGUF's chat template
(`tokenizer.chat_template`) and its special tokens, as llama.cpp does. unsloth's differs from the original's: it
merges several system and developer messages, takes `reasoning_effort: high` as `xhigh`, and refuses tool-call
arguments given as a JSON string (the server always passes them parsed). The engine runs the text model only
(`blk.64`, llama.cpp's MTP layer, is not read). The vision tower needs the `mmproj-BF16` file (its matrices are BF16,
bit for bit the original model's; an `F16` or `F32` mmproj is refused).

Smaller files cost quality: golden KL to the BF16 original (13 prompts, 35,328 positions, KV bf16) is 0.0076 for
`UD-Q4_K_XL`, 0.0103 for `UD-Q4_K_M` and 0.090 for `UD-IQ3_XXS` (top-1 agreement 96.0 / 95.2 / 85.6%), within 0.001 of
llama.cpp's on the same files.

**NVFP4 and F8_E4M3** were measured on `nvidia/Qwen3.8-27B-NVFP4` converted by llama.cpp's `convert_hf_to_gguf.py`, with
the matrices the checkpoint leaves in BF16 rewritten as Q8_0: golden KL to the BF16 original (13 prompts up to 4,096
tokens, 18,944 positions, KV bf16) 0.0151 with the FP8 projections kept as F8_E4M3 and 0.0147 with them as Q8_0
(`--fp8-as-q8`). The activations are 8-bit (the NVFP4 checkpoint's are 4-bit). Speed was not measured.

The weights take about the VRAM of their file (17.7 GB for `UD-Q4_K_XL`, 21.0 GB for `UD-Q5_K_XL`, 29.0 GB for
`Q8_0`), so the larger ones leave less for the KV pool (the engine lowers `MAX_TOKENS` to what fits, `MAX_TOKENS_FIT`), and
the largest may not fit with a draft model and the vision tower on a 32 GB card. `UD-Q4_K_XL`, `UD-Q4_K_M` and
`UD-IQ3_XXS` have been measured (quality and speed: [benchmarks.md](#gguf-weights)); the other block
types run the same kernels.

Before v0.10.0 a GGUF of Qwen3.8-27B took its tokenizer, configuration and vision tower from the gdnfp4 checkpoint,
which the download fetched with it. Now everything comes from the GGUF and its `mmproj-BF16.gguf`: after the update,
run the download of the GGUF once more to add the mmproj file (0.9 GB; the Windows package does it at its next
start). gdnfp4 is then not needed for the GGUF.

## How it runs

- **Speculative decoding** with the [DSpine](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) block drafter (blocks of up to
  16 tokens, the verify width adapting to the acceptance; [DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) with
  `SPEC=dflash2`), batched across concurrent requests. A request decoding alone verifies a best-first tree of 16
  draft tokens (about 8% faster than the adaptive chain); the output distribution is always plain decoding's, and
  [`deterministic`](../configuration.md#engine-memory-and-the-engine) makes every request's tokens bit-identical to
  plain decoding, alone or batched.
  DSpine is faster for one request on structured text (JSON 1.37x, code 1.26x; prose 0.97x). In a batch each DSpine
  request verifies 4 to 16 rows of its own, chosen from its recent acceptance; on long reasoning DFlash2 is about 3%
  faster with four requests at once and level with eight, so a server that mostly runs many such requests may prefer
  `SPEC=dflash2`.
- **NVFP4 weights including the Gated DeltaNet projections**
  ([juzbox/Qwen3.8-27B-NVFP4-GDN](https://huggingface.co/juzbox/Qwen3.8-27B-NVFP4-GDN), GPTQ from the BF16 original;
  the attention projections stay FP8 because quantizing them cost parallel tool calls): decode reads 14 GiB of
  weights per step, and the GEMMs and attention run on FP4 / FP8 tensor-core MMAs.
- **GGUF weights as llama.cpp stores them**: the blocks are copied bit for bit and run on int8 tensor cores, with the
  tokenizer and chat template from the file's header ([GGUF files](#gguf-files)).
- **Prefix cache** of the recurrent (GDN) state in host memory, so an agent's growing conversation and repeated
  questions on a long document are prefilled once.

## Long context on a 32 GB card

| Qwen3.8-27B | QJet (`ac7333c`) | NInfer (`ebdc67e`) | SGLang (v0.5.23) | vLLM (v0.34.0) |
| --- | ---: | ---: | ---: | ---: |
| KV cache (tokens) | **601,856** | about 220,000 | 214,219 | 169,491 |
| Longest context of one request | **262,144** (the model's limit) | 131,072 | 196,608 | 160,000 |
| ... at the same time as | 8 concurrent requests, images, DSpine | 8 requests, DFlash2 | 4 requests, MTP | 8 requests, MTP |

The other engines' columns are the settings measured here with concurrency and speculative decoding, not the
largest each could start; SGLang needs other configurations for other scenarios (one request at 90K for its DFlash2
mode, 160K for eight requests). Here one configuration serves everything: the defaults.

Where the memory comes from: the weights and the draft take about 15 GiB, and the engine plans the rest once at
startup against an explicit budget (no allocator slack, no profiling run). One GiB holds about 58K tokens of NVFP4
KV cache, so every GiB not spent elsewhere becomes context:

| Choice | VRAM it saves | About this many tokens of KV cache |
| --- | ---: | ---: |
| **KV cache in NVFP4** (4-bit values, an FP8 scale per 16), with prefill attention's QK^T on native FP4 MMAs: prefill is as fast as with FP8 KV or faster | 42% of the KV cache | 1.7x the tokens of FP8 (590K against 340K) |
| **Vision tower streamed from pinned host memory**, one layer ahead of the computation (47 ms for a 1024x1024 image, output identical to keeping it in VRAM) | 0.86 GiB of weights | 40K (measured against keeping it in VRAM) |
| **Embedding table in pinned host memory**, read over PCIe one row per token | 2.37 GiB | 138K |
| **Draft model quantized to NVFP4** at load time (same acceptance as BF16) | 2.4 GiB | 140K |
| **No per-row GDN state copies** for speculative verification (the next step replays the accepted tokens instead) | 0.9 GiB per request | 52K per request |
| **Idle requests' state lent to the KV cache**: the 189.6 MiB parking area of each waiting request holds KV pages until it is needed | 1.3 GiB with `MAX_SEQS=8` | 72K (measured) |

Long prompts stay fast and accurate:

| Context | Prefill | Decode, no speculation |
| ---: | ---: | ---: |
| 73K tokens | 9,524 tok/s (7.7 s) | 87 tok/s |
| 194K tokens | 6,288 tok/s (31 s) | 77 tok/s |

Needle retrieval finds 16 of 16 facts at 190K tokens and 58 of 64 at 256K.

## Speed

These are the detailed runs of 2026-12-28 on `ac7333c` (after v0.15.1) in the default configuration (`docker compose up -d serve` with no
settings changed: weights `gdnfp4`, KV cache `nvfp4`, DSpine, `MAX_SEQS=8`, `MAX_TOKENS=262144`), DSpine and DFlash2 on
the same build, under the [conditions](../benchmarks.md#conditions) of all benchmarks; other dates are given where they
apply. The numbers of v0.16.0 beside the other models are in [All models](../benchmarks.md#all-models), the comparison with vLLM, SGLang
and NInfer in [other-engines.md](../other-engines.md).

### One request

Through the server (`scripts/bench_agentic.py --scenarios decode`): three short prompts, 1,024 output tokens, the
checkpoint's default sampling (temperature 1.0, top-k 20, top-p 0.95), thinking off, three runs each. Decode tok/s is
(tokens - 1) / (time of the last token - time of the first).

| Prompt | DSpine (default), decode tok/s, median (range) | DFlash2 | DSpine / DFlash2 (median) |
| --- | ---: | ---: | ---: |
| code | 492 (376–530) | 390 (341–433) | 1.26 |
| JSON | 696 (648–699) | 509 (509–517) | 1.37 |
| prose | 257 (256–272) | 266 (244–278) | 0.97 |

The speed depends on how many draft tokens are accepted, which depends on the text: structured output goes faster
than prose. DSpine drafts blocks of 16 tokens and verifies 16 or 8 rows depending on how many it has been getting
accepted, so it gains most where long runs of tokens are predictable (JSON, code); on prose DFlash2 is a little
faster. Without speculative decoding (`SPEC=none`) one request decodes at about 92 tok/s at a 19K-token context.

### Prefill and decode by context length

In-process, one request, no speculative decoding (`scripts/bench_decode.py`). Prefill is the best of two cold runs
after a warm-up; decode is the median of 64 greedy steps after the prefill. The context is the longest golden prompt
(Japanese prose) repeated.

| Context | Prefill tok/s | Prefill time | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 19,000 | 12,509 | 1.52 s | 92.5 |
| 73,000 | 9,524 | 7.67 s | 86.6 |
| 194,000 | 6,288 | 30.9 s | 76.6 |

### Concurrent requests

Through the server (`scripts/bench_concurrent.py`): C requests start together on the same reasoning prompt with
distinct seeds, 4,096 output tokens each, the default sampling. "Sum" adds each stream's own decode rate; "wall"
divides all output tokens by the time from the start to the last response. Two runs each.

| C | Sum tok/s | Per request (p50) | Wall tok/s | DFlash2, sum tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 284 | 284 | 281–282 | 302–303 |
| 4 | 856–868 | 216–218 | 817–827 | 886–887 |
| 8 | 1,303–1,305 | 164 | 1,237–1,239 | 1,310 |

All C requests run as one batch, and each request's tokens are bit-identical to running it alone. With DFlash2 every
request verifies 8 rows per step; with DSpine each request verifies 4, 8, 12 or 16 rows of its own, chosen from the
tokens it has been getting accepted at each width and a model of the step's time (`Q27_SPEC_ADAPT_BATCH`,
[configuration.md](../configuration.md)). On this reasoning prompt wider blocks hardly raise the acceptance, so DSpine
keeps most requests at 8 rows and accepts fewer of them than DFlash2. Since v0.7.0 each request then verifies only the
prefix of its draft that is worth its time, judged from the draft's own confidence before any token is drawn
(`Q27_SPEC_CUT`), which made four and eight requests 2.5% and 2.7% faster here; DFlash2 is about 3% faster with four
requests, and the two are level with eight. These two sums are 3–5% below those of v0.7.0 at the same time per step: since
v0.11.0 a seed gives the same tokens whatever the draft and the batch, which accepts 4–7% fewer tokens per step on this
prompt ([decisions.md](../decisions.md#sampling)). The benchmark sends a seed with every request; requests without one
are accepted by rejection sampling, and in a run of the same prompt gave 1,384 (DFlash2) and 1,359 tok/s (DSpine) with
eight requests, 5–6% more than the seeded runs beside them. With one request this prompt is a single fixed-seed text, so its rate moves
with any change of the numerics that changes the text: over eight seeds one request runs within about ±7% of the
mean. The per-request rows pay off when the requests differ or produce predictable text: in-process,
greedy (`scripts/batch_test.py bench --temperature 0`), against 8 rows each, four and eight mixed requests (code, JSON,
prose, Japanese) are 9% and 4% faster and four code requests 21% faster. `SPEC=dflash2` remains a choice for a server
that mostly runs many requests of long prose or reasoning at once.

### Agent sessions and long documents

Through the server (`scripts/bench_agentic.py --scenarios agent,longctx`).

- **agent**: sessions that share a 4,000-token system prompt and 20 tools, each running 8 turns of tool calls with
  800–3,000-token tool results (the history grows to about 20K tokens). One session: time to the first token of a
  later turn 0.30 s (p50; DFlash2 0.25 s), 0.12 s per 1K tokens the turn adds, decode 325 tok/s (DFlash2 275), prefix
  cache hit rate 82% of the prompt tokens, all of the ones that can be reused. Four at once: 0.23 s (DFlash2 0.65 s),
  180 tok/s each (DFlash2 159), 96% of the reusable tokens. The turns differ between runs (the model decides when to
  call tools), so the times to the first token and the decode rates are rough.
- **longctx**: a long unique document, then a follow-up question on it. 19.5K tokens: first token after 1.70 s cold,
  0.05 s for the follow-up. 73K tokens: 8.05 s cold, 0.12 s for the follow-up.

### Video input

A 60-second video at 30 fps is sampled to 120 frames (60 pairs, 11,400 tokens at 608 x 320); the engine decodes it
on NVDEC and resizes the sampled frames on the GPU ([results/20261115-video-decode.json](../results/20261115-video-decode.json);
FFmpeg's CPU decoder and RGB conversion through PyAV, `pyav_cpu` in
[results/20261115-video-decode-cpu.json](../results/20261115-video-decode-cpu.json)):

| Video | 2 decoders | 1 decoder | FFmpeg on 24 CPU threads (PyAV) |
| --- | ---: | ---: | ---: |
| 4K AV1 10-bit, 160 MB | 2.55 s | 4.17 s | 8.98 s (43 s of CPU time) |
| 4K HEVC 10-bit, 227 MB | 2.00 s | 3.36 s | 6.61 s (51 s) |
| 1080p H.264, 160 MB | 1.07 s | 1.47 s | 1.28 s (15 s) |

Through the API, the 4K AV1 video with a question takes 5.3 to 5.7 s to the first token (decode, vision tower,
prefill); asking about it again with another question takes 1.8 s, since only the pair the prefix cache does not
hold is decoded and encoded. While a video decodes, the KV pool lends the decoder's memory (about 1 GiB for 4K on
two decoders) and takes it back afterwards: the process never goes past its VRAM budget, and the KV cache holds as
many tokens as without video support.

On video prompts the engine is as close to the reference model as on images: on the text after the video, top-1
agreement 95 to 100% and mean KL 0.01 to 0.10 ([results/20261115-video-golden.txt](../results/20261115-video-golden.txt)).
The timestamp text between the frame pairs is far more sensitive: there the reference model differs from itself by as
much when only its vision embeddings are the engine's.

### KV cache capacity

The KV pool holds 601,856 tokens with the defaults (605,504 with `SPEC=dflash2`: DSpine's tables take 0.25 GiB more) (the server log prints the memory plan at startup). One request can
use the full 262,144-token context; the scheduler admits a new request only when the free KV cache can hold its prompt
plus 4,096 output tokens, so eight long requests wait in line instead of evicting each other.

### GGUF weights

`WEIGHTS=unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` runs unsloth's `UD-Q4_K_XL` GGUF ([architecture.md](../architecture.md#4-weights)): much closer to the
BF16 original (see [Quality](#quality)), slower. Measured on 2026-11-24 on `a0e36a3` (after v0.8.1), DSpine, NVFP4 KV
cache, the same scripts and settings as above
([results/20261124-231359-gguf-dspine-decode.json](../results/20261124-231359-gguf-dspine-decode.json),
[results/20261124-231633-gguf-dspine-concurrent.json](../results/20261124-231633-gguf-dspine-concurrent.json),
[results/20261124-pg8-gguf-prefill-decode.json](../results/20261124-pg8-gguf-prefill-decode.json)). The rows through the
server by prompt length were added on 2026-12-08 on `c3c1c3c`, which reads the tokenizer and the vision tower from the
GGUF files instead of the gdnfp4 checkpoint, with the same engine kernels
([results/20261208-015213-gguf27-prefill-s0.json](../results/20261208-015213-gguf27-prefill-s0.json)).

| | `UD-Q4_K_XL` | `gdnfp4` (default, above) |
| --- | ---: | ---: |
| Decode, one request, code / JSON / prose (tok/s, median) | 380 / 552 / 213 | 492 / 696 / 257 |
| Concurrent, sum at C=1 / 4 / 8 (tok/s) | 251–252 / 713–738 / 982–997 | 284 / 856–868 / 1,303–1,305 |
| Prefill at 19K / 73K / 194K (tok/s) | 4,008 / 3,633 / 2,984 | 12,509 / 9,524 / 6,288 |
| Time to first token, 19K / 73K / 194K | 4.74 / 20.1 / 65.0 s | 1.52 / 7.67 / 30.9 s |
| Prefill through the server, 19.5K / 73K / 152K (tok/s, cold; 2026-12-08) | 3,985 / 3,654 / 3,203 | 11,569 / 9,054 / 6,850 |
| Time to first token through the server, 19.5K / 73K / 152K | 4.88 / 20.0 / 47.4 s | 1.68 / 8.06 / 22.2 s |
| Decode without speculation at 19K / 73K / 194K (tok/s) | 79.8 / 74.9 / 67.2 | 92.5 / 86.6 / 76.6 |
| KV pool (tokens) | 521,600 | 601,856 |

Decode reads 1.3 GiB more weights per step (0.85 times without speculation); prefill and the batched verify steps run
int8 tensor cores at half the FP4 rate with a scale multiply-add per 32 values (prefill about 0.35 times).

#### Smaller files

Measured on 2026-12-06 on `78db528` the same way (DSpine, NVFP4 KV cache). The `UD-Q4_K_XL` column repeats the
2026-11-24 runs above. Results: [results/](../results/) `20261206-*-ud-q4-k-m-*.json` and `20261206-*-ud-iq3-xxs-*.json`.

| | `UD-Q4_K_XL` | `UD-Q4_K_M` | `UD-IQ3_XXS` |
| --- | ---: | ---: | ---: |
| Decode, one request, code / JSON / prose (tok/s, median) | 380 / 552 / 213 | 360 / 568 / 232 | 368 / 652 / 226 |
| Concurrent, sum at C=1 / 4 / 8 (tok/s) | 251–252 / 713–738 / 982–997 | 284–285 / 726–754 / 1,010–1,031 | 267 / 731–733 / 1,010–1,018 |
| Prefill at 19K / 73K / 194K (tok/s) | 4,008 / 3,633 / 2,984 | 4,233 / 3,839 / 3,139 | 3,573 / 3,285 / 2,786 |
| Time to first token, 19K / 73K / 194K | 4.74 / 20.1 / 65.0 s | 4.49 / 19.0 / 61.8 s | 5.32 / 22.2 / 69.6 s |
| Decode without speculation at 19K / 73K / 194K (tok/s) | 79.8 / 74.9 / 67.2 | 85.0 / 80.3 / 71.1 | 94.5 / 87.7 / 76.8 |
| KV pool (tokens) | 521,600 | 583,616 | 864,512 |
| GSM8K (300 fixed questions) | 95.7% | 96.0% | 94.0% |
| Golden vs the BF16 original, KV bf16: top-1 / KL | 96.0% / 0.0071 | 95.2% / 0.0103 | 85.6% / 0.0902 |

With 300 questions the GSM8K differences are within sampling noise; the golden comparison separates the files.

### Reproduce

```bash
docker compose up -d serve
uv run scripts/bench_agentic.py --label decode --scenarios decode --decode-reps 3
uv run scripts/bench_concurrent.py --label concurrent --prompts reason --concurrency 1,4,8 --max-tokens 4096 --reps 2 \
  --extra-body '{"temperature":1.0,"top_p":0.95,"top_k":20,"presence_penalty":0}'
uv run scripts/bench_agentic.py --label agent --scenarios agent,longctx
uv run scripts/bench_agentic.py --label prefill-s0 --seed 0 --scenarios longctx --longctx-tokens 32000,120000,250000
SPEC=dflash2 docker compose up -d serve   # the DFlash2 columns: the first three commands again
WEIGHTS=unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL docker compose up -d serve   # the GGUF table: the first two commands again
docker compose stop serve
docker compose --profile dev run --rm dev python scripts/bench_decode.py --weights gdnfp4 --kv-dtype nvfp4 \
  --ctx 19000,73000,194000 --tokens 64 --prefill-reps 2   # (and --weights unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL)
```

The results go to `bench/results/`. The runs above are [results/](../results/) `20261228-*-dspine-ac7333c-*.json`
(DSpine), `20261228-*-dflash2-ac7333c-*.json` (DFlash2) and
[results/20261228-ac7333c-prefill-decode.json](../results/20261228-ac7333c-prefill-decode.json) (by context length).

## Quality

### Next-token distributions (golden)

Teacher forcing over 13 prompts, 35,328 positions (Japanese and English prose, Python and C++; `bench/golden/`).
Each recording keeps the top-20 next-token distribution at every position; two recordings are compared by top-1
agreement and KL divergence. The NVFP4 lm_head takes its activations in two terms since 2026-11-23 (W4A4x2; one
term before, still `Q27_LM_HEAD_A4X2=0`): [results/20261123-pq21-lm-head.json](../results/20261123-pq21-lm-head.json).

| Compared | Top-1, two terms (default) | KL | Top-1, one term | KL |
| --- | ---: | ---: | ---: | ---: |
| Engine vs reference model (NVIDIA's checkpoint, KV bf16) | 90.8% | 0.0278 | 89.2% | 0.0366 |
| NVIDIA's checkpoint vs the BF16 original (reference model) | 89.8% | 0.0322 | 88.7% | 0.0361 |
| Engine, default (`gdnfp4`, KV nvfp4) vs the BF16 original | 87.9% | 0.0426 | 87.1% | 0.0467 |
| Engine, `nvidia`, KV nvfp4 vs the BF16 original | 89.4% | 0.0343 | 88.2% | 0.0383 |
| Engine, `quasar`, KV nvfp4 vs the BF16 original | 87.7% | 0.0462 | 86.8% | 0.0500 |
| Engine, GGUF `UD-Q4_K_XL`, KV nvfp4 vs the BF16 original | 94.7% | 0.0099 | | |
| Engine, GGUF `UD-Q4_K_XL`, KV bf16 vs the BF16 original | 96.0% | 0.0071 | | |

The noise floor of W4A4 rounding, the reference model with a BF16 against an FP8 KV cache, is 89.1% / 0.0359 (one
term). With the FP8 KV cache, measured on 2026-10-11 with one term
([results/20261011-pr2-golden-v2.json](../results/20261011-pr2-golden-v2.json)): `gdnfp4` 87.6% / 0.0445, `nvidia`
88.7% / 0.0362 and `quasar` 87.2% / 0.0475 against the BF16 original.

The engine is no further from the reference model than the reference model is from itself with another KV cache
type, so the kernels compute the model correctly; what remains against the BF16 original is the quantization of the
weights, the activations and the KV cache.

**code-cpp overlaps `gdnfp4`'s calibration text** (83.7% of code-cpp-4096 in runs of 32 tokens), which flatters
`gdnfp4` against the other checkpoints. Without code-cpp (30,592 positions) the default is at 87.1% / 0.0445 and
`nvidia` at 88.8% / 0.0351.

### Tasks

The default configuration through the server (thinking off, greedy unless noted):

| Task | Result | Script |
| --- | --- | --- |
| GSM8K (300 fixed questions) | 95.0% | `quality_gsm8k.py` |
| BFCL v3 non-live AST (simple, multiple, parallel, parallel_multiple; 1,000 questions) | 89.0% | `quality_tools.py` |
| Needle retrieval, 16 facts at 190K tokens | 16 / 16 | `needle_test.py --tokens 190000 --needles 16` |
| Needle retrieval, 16 facts at 256K tokens, seeds 0–3 | 58 / 64 | `needle_test.py --tokens 256000 --needles 16 --seed N` |
| Japanese: reading (JSQuAD), translation both ways (FLORES-200), summarization (XL-Sum), LLM-judged | 100 / 96.8 / 92.0 / 100 of 100, none worse than with the one-term lm_head | `quality_ja.py` |
| Synthetic image questions (70, exact answers) | 67 / 70 (vLLM 70) | `vision_quality.py` |

Notes:

- GSM8K, BFCL, needle retrieval and the Japanese set are from 2026-11-23, with the two-term lm_head; the one-term
  one on the same build got 94.7%, 89.4%, the same needles and 100 / 96.5 / 91.0 / 98.8
  ([results/20261123-pq21-lm-head.json](../results/20261123-pq21-lm-head.json), [decisions.md](../decisions.md#weights)).
- The NVFP4 KV cache costs parallel tool calls on short prompts: over BFCL's parallel categories (400 questions,
  temperature 0.7, three seeds) it gets 11 fewer right than the FP8 KV cache, nearly all by stopping a parallel
  call list early. After an agent's 32K- or 96K-token history (`quality_tools.py --context`) the difference is gone
  (-4 and +2 questions), which is how agents use the server. `KV_DTYPE=fp8` trades 42% of the KV capacity for it.
- The image questions were measured with NVIDIA's weights and the one-term lm_head; the three misses are close
  counting questions that the reference model gets wrong the same way.
- `WEIGHTS=unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` (2026-11-24; its lm_head is Q6_K, so the two-term columns do not apply): golden as
  above, GSM8K 95.7%, BFCL 90.1% (parallel 78.5%), needles 16 / 16 at 190K and 61 / 64 at 256K, Japanese
  99.3 / 96.5 / 92.8 / 100 (none worse than `gdnfp4`, paired), image questions not run.
- The evaluation data is downloaded on first use into `bench/quality-data/` (pinned revisions). XL-Sum is
  CC BY-NC-SA 4.0 and is not redistributed here.
