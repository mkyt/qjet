# Qwen4-35B-A3B

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) runs from unsloth's GGUF or RadixArk's NVFP4
release with an engine of its own (`libqwen4.so`) behind the same server: 40 layers of Gated DeltaNet and Qwen Sparse Attention (an indexer picks the
2,048 tokens each query reads), 256 experts of which 8 run per token, and a 10-million-row n-gram embedding table.

Contents: [Specification](#specification) · [Weights](#weights) ([the NVFP4 release](#the-nvfp4-release) · [another n-gram table](#another-n-gram-table)) · [How it runs](#how-it-runs) ·
[Settings and behavior](#settings-and-behavior) · [A 1M-token context](#a-1m-token-context) · [Speed](#speed) ·
[Quality](#quality) · [Reproduce](#reproduce)

## Specification

| | |
| --- | --- |
| Layers | 40: three of Gated DeltaNet and one of Qwen Sparse Attention, ten times |
| Experts | 256 per layer, 8 per token, plus a shared one (3B active parameters) |
| Dimensions | hidden size 2048; an n-gram embedding table of 10 million rows |
| Weight formats | safetensors: **yes** (NVFP4 experts) · GGUF: **yes** |
| Context | 262,144 tokens with the NVFP4 release, 223,232 with the default GGUF on a 32 GB card ([more](#settings-and-behavior)); 1,048,576 (the model's limit) with the KV cache partly in host RAM |
| KV cache | FP8 by default, 12,160 bytes per token (10 layers, with the indexer's keys) |
| Requests at once | 4 by default, up to 32 |
| Speculative decoding | DFlash 2 (default) or MTP (`QWEN4_SPEC=mtp:5`) |
| Images and videos | yes |
| Host RAM | at least 16 GB; 32 GB for 1M tokens or `QWEN4_PLE_IO=ram` |
| Profiles | `qwen4-35b-nvfp4`, `qwen4-35b-gguf`, `qwen4-35b-gguf-1m` |

Design: [architecture.md](../architecture.md#14-qwen4-35b-a3b).

## Weights

| `WEIGHTS` | Format | Download | |
| --- | --- | ---: | --- |
| `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | GGUF | 37.9 GB | the profiles' weights |
| `qwen4-nvfp4` | safetensors, NVFP4 experts | 38.7 GB | RadixArk's release: 2.7 GiB less VRAM and faster prefill, a little less accurate ([below](#the-nvfp4-release)) |

The engine library is its own (`libqwen4.so`, `qwen4.dll`). A GGUF is named in `WEIGHTS` as llama.cpp names one, and the
model is the one of its header. The measured and tested one is
unsloth's `UD-Q4_K_XL` (24.7 GB on the GPU plus the 11.5 GB n-gram table, which stays on the SSD):

```bash
scripts/download-weights.sh --weights unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL   # into ./hf
WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL docker compose up -d serve
```

The download takes the two files of the quantization (the second holds the n-gram table), the repository's
`mmproj-BF16.gguf` (the vision tower; not with `VISION=off`), RadixArk's DFlash 2 drafter (0.8 GB; not with
`SPEC=none`) and, with `QWEN4_SPEC=mtp:D`, llama.cpp's MTP GGUF of the repository (2 GB; of unsloth's repository the updated MTP layer of 2026-12-07, at its own commit, whichever commit the model files are at): 37.9 GB by default. Before
that it checks the headers (`scripts/download_weights.py --check --all-quants --weights unsloth/Qwen4-35B-A3B-GGUF`
reads every one and says), and nothing else is needed. The engine reads every unsloth quantization but `UD-Q8_K_XL`
(BF16 experts) and `BF16`: the token embedding in IQ4_NL, Q5_K, Q6_K or Q8_0, the n-gram table in IQ4_NL (11.5 GB),
Q5_1 (15.4 GB, `UD-Q5_*`) or Q8_0 (21.8 GB, `UD-Q6_*` and `Q8_0`). Only `UD-Q4_K_XL` is measured. The quantizations
that share a table share its file: a second one links it rather than downloading it again. What the VRAM holds
besides the weights, with the default profile (4 requests, DFlash 2, images), estimated from the
headers:

| Quantization | Weights in VRAM | The default profile |
| --- | ---: | --- |
| `UD-IQ1_S` to `UD-Q4_K_M` | 9.2 to 22.0 GiB | fits, with room for a longer context (1M in VRAM up to `UD-IQ2_M`) |
| `UD-Q4_K_XL` | 23.0 GiB | fits (measured) |
| `UD-Q5_K_S` | 24.1 GiB | about 180K tokens in VRAM; 262K with the KV cache and about 5 GiB of experts in host RAM |
| `UD-Q5_K_M`, `UD-Q5_K_XL` | 25.1, 25.9 GiB | about 85K and 15K tokens in VRAM; 262K with host RAM as above (6, 6 GiB of experts) |
| `UD-Q6_K`, `UD-Q6_K_XL` | 27.0, 28.3 GiB | only with experts in host RAM (about 7 and 9 GiB, `engine.experts_ram_gib`) |
| `Q8_0` | 35.3 GiB | only with about 16 GiB of experts in host RAM, the n-gram table on the SSD |

The configurator's plans size the host RAM from these (`frontend/models/qwen4_moe.toml`). The tokenizer is made from the GGUF's
vocabulary (the same ids as Qwen3.8-27B's), with the GGUF's chat template (the compatible Jinja template of Qwen4's
chat protocol), into `$HF_HOME/qjet/gguf/`. A path to the first `.gguf` file works too, with the second next to it.
The server serves one model at a time: another profile changes it with an engine restart
([Switching models by request](../configuration.md#switching-models-by-request), the configurator, the stats page).

### Basalt packs

A single-file Qwen4-35B-A3B `.basalt` pack (container version 2) with v6 NVFP4 experts runs too, which is how many
fine-tunes of this model are published. Packs with other experts (MXFP8, STQ, EXL3, a GGUF's IQ3) and container
version 3 do not. `model.weights` (`WEIGHTS`) names one in three ways:

- `ORG/NAME`: the pack of a repository that has only one, and no GGUF or safetensors weights.
- `ORG/NAME:PACK`: the pack whose file name ends with `PACK` (`jesdga/Qwen4-35B-A3B-Basalt:NVFP4`), or has it as its
  whole name. A name that is exactly the last part comes first: `:NVFP4` is `...-NVFP4.basalt`, and
  `:NVFP4-PLE-Q8_0` the pack with the larger n-gram table. Where several packs fit, none is taken: the download lists
  them, with which of them run.
- the path of a `.basalt` file.

A repository with several packs always needs the second form, even when only one of them runs today, so that a name
means the same file in every version of QJet. `@REVISION` after `ORG/NAME` names a commit. The configurator finds the
packs under **Other checkpoints** (search, or paste a repository or the page of a file), shows which ones run and
writes the full name.

```bash
scripts/download_weights.py --check --weights jesdga/Qwen4-35B-A3B-Basalt            # lists the packs, a few MB each
scripts/download_weights.py --weights jesdga/Qwen4-35B-A3B-Basalt:NVFP4              # 34.4 GB, and the DFlash 2 drafter
```

The download reads the pack's header first and refuses one that does not run before it downloads the weights. The
engine reads the n-gram table and embedded vision tower from the file. DFlash 2 still uses its separate
checkpoint. Use `SPEC=none` to run without a drafter. Loading the pack's MTP block is unsupported.

The loader uses the pack's tokenizer and prefers its chat template. For packs without a template it uses the
Apache-2.0 Qwen4 template from the unsloth GGUF, with the source revision recorded in
`frontend/templates/qwen4.jinja`. Row-scaled INT8 and FP8 matrices are adapted to Q8_0 during loading.
When GDN combines Q6_K projections with BF16 rows it converts both to Q8_0.

**Quality.** `jesdga/Qwen4-35B-A3B-Basalt:NVFP4` (`e986e97`) against the other two checkpoints, on one build through the
server with each one's defaults, thinking off, greedy, 1 run on 2027-01-02:

| | Basalt NVFP4 | `qwen4-nvfp4` (RadixArk) | `UD-Q4_K_XL` |
| --- | ---: | ---: | ---: |
| GSM8K, all 1,319 questions | 96.5% | 96.5% | 96.1% |
| BFCL v3 tool calls, 1,000 cases | 80.5% | 82.1% | 80.0% |
| ... simple / multiple / parallel / parallel_multiple | 91.2 / 92.5 / 57.5 / 70.0% | 91.2 / 90.5 / 66.0 / 71.5% | 88.8 / 89.5 / 59.5 / 73.5% |
| KL against llama.cpp on `UD-Q4_K_XL` (35,328 positions) | 0.161 | 0.161 | |

These tests do not tell the three apart (paired sign tests of the pack against the others: p = 1.00 and 0.50 on GSM8K, 0.22
and 0.75 on BFCL). Fine-tunes in this format were not measured.

With thinking off, this pack sometimes garbles the start of a tool call, and the call then arrives as text: 2 of 8 short
requests with one tool ("Read README.md and tell me what it says."), against none with RadixArk's release. Basalt's own engine
does the same with this pack (1 of 8, FP16 KV). With thinking on, the default, all 8 were right, and so were the calls of
tools with `strict: true` ([API](../api.md)), which hold a call to its format.

To check a pack from a program of your own, pass a byte-range reader and the file size to
`qjet.basalt.read(read_at, size)`. The callback takes an offset and a length. Only the directory and
JSON metadata are read. Pass the returned pair to `basalt.problem(*pair)` for a rejection reason or
`None`. The engine validates the dense index and expert layout when it opens the file.

### The NVFP4 release

[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) has the routed experts in NVFP4,
calibrated by its publisher, and the rest in BF16:

```bash
scripts/download-weights.sh --profile qwen4-35b-nvfp4
QJET_PROFILE=qwen4-35b-nvfp4 docker compose up -d serve
```

- **Downloads.** The shards the engine reads (26.4 GB; not the 21 GB of its BF16 n-gram table), the DFlash 2 drafter,
  and the n-gram table of unsloth's `UD-Q4_K_XL` (11.5 GB, without the model file). `QWEN4_PLE_TABLE` names
  [another table](#another-n-gram-table).
- **In one place.** The vision tower and the updated MTP layer are part of the release: no `mmproj` GGUF, and
  `QWEN4_SPEC=mtp:5` downloads nothing more.
- **What the engine runs.** The experts' NVFP4 values as they are; the BF16 projections in Q8_0, converted when the
  model loads. Prompt passes of 65 tokens or more run the experts on FP4 tensor cores
  (`QWEN4_MOE_FP4_MIN`), shorter ones and decoding on FP16 tensor cores, with the activations unquantized.
- **Compared with `UD-Q4_K_XL`** (RTX 5090 at 400 W, WSL2, the defaults with `MAX_SEQS=8`; the speeds on v0.16.0,
  2026-12-29; the quality 2026-12-28):

| | `qwen4-nvfp4` | `UD-Q4_K_XL` |
| --- | ---: | ---: |
| Weights in VRAM | **20.3 GiB** | 23.0 GiB |
| Prefill of 19.5K / 73K / 152K tokens (tok/s) | **32,733 / 35,002 / 33,967** | 24,745 / 24,847 / 24,268 |
| Time to first token, 19.5K / 73K / 152K-token prompt | **0.60 / 2.09 / 4.47 s** | 0.79 / 2.94 / 6.26 s |
| Decode, one request: code / JSON / prose (tok/s, mean of 10) | **887 / 1,129 / 621** | 772 / 978 / 545 |
| Concurrent requests, total: 1 / 4 / 8 (tok/s) | **1,026 / 2,003 / 2,955** | 926 / 1,854 / 2,609 |
| GSM8K, all 1,319 questions | 96.1% | 96.5% (p = 0.50) |
| BFCL v3 tool calls, 1,000 cases | 82.8% | 81.5% |
| Perplexity of text and code (28,668 tokens) | +1.7%, nearly all of it on Japanese prose | reference |

- **Which to take.** The release for speed and long prompts, or when the VRAM is short (a 1M-token context needs less host
  RAM). The tests above do not tell their answers apart; for Japanese prose the GGUF is the safer choice.
- **Other checkpoints in the same format** (ModelOpt's NVFP4 experts, `ORG/NAME`) run too. The BF16 original does not.

### Another n-gram table

llama.cpp calls the n-gram embedding table PLE (per-layer token embedding). It is separate from the rest of the model,
and `model.ple_table` (`QWEN4_PLE_TABLE`) takes it from another file: to run a small quantization with a finer table,
or a model published without one (`no-ple-...`).

```bash
# unsloth's UD-Q4_K_XL with a Q8_0 table (21.8 GB, instead of the 11.5 GB one)
export WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL QWEN4_PLE_TABLE=banyohavlusu23/Qwen4-35B-A3B-PLE-Q8_0-GGUF:Q8_0
scripts/download-weights.sh && docker compose up -d serve
```

- **The value** is `ORG/NAME[@REVISION]:QUANT`, for a repository of tables or for the table of a model's quantization
  (`unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K`: only its second file is downloaded), or the path of a `.gguf` file.
- **Types.** IQ4_NL, Q5_0, Q5_1, Q8_0, F16 and BF16, with 160,003,584 rows of 128 values.
- **Memory.** The table stays on the SSD, so a larger one takes no VRAM or host RAM; with `QWEN4_PLE_IO=ram` it needs
  its size in host RAM.
- **Models in one file.** A GGUF that holds the table beside the rest runs as it is, without this setting. One without a
  table is refused at the start and by the download, with a message naming the setting.
- **Other publishers' quantizations** run when their types are ones the engine reads: the token embedding and the small
  matrices of the indexer and the n-gram layer (`indexer.*_proj`, `ple_key`, `ple_value`) in any GGUF block type or
  BF16, the other matrices in block types (MXFP4 and NVFP4 among them, not yet run with this model). BF16 projections
  or experts are refused.
  `scripts/download_weights.py --check --all-quants --weights ORG/NAME` says which run.
- **Checked** with the table of `UD-Q4_K_XL` rewritten in other types: in Q8_0 and BF16, and with the model in one file,
  the outputs are the same bit for bit.

## How it runs

- **Weights.** 24.7 GB on the GPU as unsloth's `UD-Q4_K_XL` stores them (the experts in Q4_K to Q6_K, the other
  projections in Q8_0), run without requantizing. unsloth's other quantizations, from `UD-IQ1_S`
  to `Q8_0`, run too ([Models and downloads](README.md#downloads)).
- **The n-gram table stays on the SSD.** Of its 11.5 GB (IQ4_NL) a token needs 16 rows: a kernel hands the row ids to
  a host thread that reads them with direct I/O (kernel AIO on Linux, IoRing on Windows) behind the first layer, with a
  row cache and read-ahead of the prompt (and, when requests decode together, of each one's next step). With
  `QWEN4_PLE_IO=ram` the table is pinned in RAM instead and the GPU reads
  the rows over PCIe itself, inside the CUDA graph (the same outputs, a few percent faster;
  [configuration](../configuration.md)). Host RAM is better spent on experts moved out of VRAM
  (`QWEN4_EXPERTS_RAM_GIB`).
- **A small KV cache.** Only the 10 attention layers keep one, in FP8 with FP8 indexer keys: 12,160 bytes per token,
  so a context of 223K tokens (262K with the NVFP4 release) fits next to the weights with four requests, the vision tower
  and the drafter.
- **Speculative decoding** with RadixArk's [DFlash 2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter
  (`QWEN4_SPEC=mtp:5`: the model's own MTP layer, faster on prose; [comparison](#dflash-2-or-mtp)), batched across requests like Qwen3.8-27B's;
  MTP drafts for all of them in one pass per draft depth. `MAX_SEQS` goes up to 32: with 32 requests decoding at once,
  2,512 tok/s in all with MTP and 2,418 with DFlash 2 (v0.14.0, in-process, without HTTP;
  [benchmarks](#batched-decode-through-32-workers)).
- **The same prefix cache** as Qwen3.8-27B's, with checkpoints inside a prompt (the end of the system prompt, of a
  document) as well as after each request: a later agent turn starts in 0.52 s (four agents at once: 0.21 s), and a
  new question on a 73K-token document in 0.10 s instead of 4.8 s.
- **A 1M-token context.** See [below](#a-1m-token-context).
- **What it does not do as well.** The model is weaker than Qwen3.8-27B at parallel tool calls
  (BFCL 81.5% against 90.1%, the same as llama.cpp's 80.8% on the same file) and a little at Japanese
  ([Quality](#quality)).

## Settings and behavior

Compared with Qwen3.8-27B:

| | Qwen4-35B-A3B |
| --- | --- |
| Requests | Up to `MAX_SEQS` at once (default 4 for Qwen4, 1–32); prompts take turns on the GPU (a prefill chunk each, as with Qwen3.8-27B); requests in decode advance together in one batched speculative step (`BATCH_DECODE=1`, the default: each request's tokens and logprobs are the same as alone). The experts each request routes to differ, so the MoE reads grow with the requests: a step of 8 requests with 36 rows takes 10.0 ms (NVFP4 release). With DFlash 2 each request drafts 7 tokens, and the step verifies the rows likeliest to be accepted over all requests. With `SPEC=none` the requests in decode also advance in one batched step (one row each, the recurrent states updated in place). Each request beyond the first has an 88 MiB parking area for its recurrent state (with the vision tower on 32 GB and the defaults, `MAX_SEQS=8` fits a context of 243,712 tokens); the KV cache is paged (64 tokens a page) and shared by all requests |
| Prefix cache | As Qwen3.8-27B's (`STATE_HOST_CACHE`, `CHECKPOINT_INTERVAL`): checkpoints inside a prompt and after each request, their KV pages shared by reference. A checkpoint is 88 MiB of host memory, so the default 4 GiB holds 46 |
| Context | `MAX_TOKENS`, lowered to what the free VRAM holds (`MAX_TOKENS_FIT=1`), shared by the requests running at once. On a 32 GB card with `VISION=host` and the defaults (FP8 KV, FP8 indexer keys, DFlash 2 alone) 223,232 tokens with `MAX_SEQS=4`, or the full 262,144 with the NVFP4 release, with `KV_DTYPE=nvfp4`, or with `PREFILL_CHUNK=2048` (shorter prompt passes take 0.75 GiB less VRAM than the default 5376); with the default and `MAX_SEQS=8` about 196,000. `QWEN4_EXPERTS_LEND=1` also gives the GGUF the full 262,144 and keeps the longer passes: the KV cache takes the VRAM of up to 1 GiB of experts only while it needs it, and decoding is slower while they are in host RAM. The KV cache is `KV_DTYPE` (default `fp8`; see `KV_DTYPE` in [Serving](../configuration.md#engine-memory-and-the-engine)); per token and attention layer it holds K and V (2 KV heads of 256) and the sparse attention's indexer keys (`QWEN4_IDX_DTYPE`: 192 bytes as FP8, 640 as FP32), 1,216 bytes with FP8 KV. MTP adds a layer: with `QWEN4_SPEC=mtp:D` 168,960 tokens |
| Speculative decoding | The drafter `QWEN4_SPEC` names is loaded alone (default `dflash:7`, DFlash 2; `mtp:5` suits prose, and makes the download take the MTP GGUF), none with `SPEC=none`. The other drafter's VRAM goes to the KV: with both loaded (FP32 indexer keys) the context was 126,976 tokens, with DFlash 2 alone 199,680 |
| Sampling | Greedy or sampled (lossless with the drafts; a seed gives the same tokens with or without drafts and in any batch), top-k / top-p / min-p, presence / frequency penalties, `logit_bias`, `min_tokens`, `ignore_eos`, logprobs, stop strings, `tool_choice` |
| Structured output | `response_format`, `structured_outputs`, the Responses / Anthropic formats (the grammar masks every verify row, as with Qwen3.8-27B) |
| `reasoning_effort` | `xhigh`, `high` (the default), `low`, `off` / `none` (no reasoning); `medium` is `high` ([all values](../api.md#reasoning-effort)) |
| Images and videos | The vision tower of unsloth's `mmproj-BF16.gguf` (`VISION`, `IMAGE_MAX_PIXELS`, `IMAGE_TOKENS` as with Qwen3.8-27B; its workspace, 0.4 GiB for 4 MP images, is not shared with the prefill's buffers) |

Tests that need the weights: `scripts/qwen4_test.py` checks the engine (speculative steps against plain decoding,
logprobs, penalties, logit bias, stops, grammar masks, parked sequences, checkpoints and batched steps, each against
the same sequence run another way); against a running server, `scripts/api_test.py`, `scripts/vision_api_test.py`
and `scripts/concurrency_api_test.py` (second turns after other requests, images and text at once).

## A 1M-token context

Qwen4-35B-A3B's native context is 1,048,576 tokens. Its sparse attention reads only 2,048 cells of the context per
token and layer, so the KV cache does not have to be on the card: with the shipped profile `qwen4-35b-gguf-1m`
(`scripts/serve.sh up --profile qwen4-35b-gguf-1m`, or `profile = "qwen4-35b-gguf-1m"` in `config/qjet.toml`), which sets

```toml
[engine]
max_tokens = 1048576
kv_ram_gib = 12        # QWEN4_KV_RAM_GIB
experts_ram_gib = 3    # QWEN4_EXPERTS_RAM_GIB
```

the KV pool fills the free VRAM first (about 110K tokens next to all the weights) and then goes on into 12 GB of pinned
host RAM (1.11M tokens at 12,160 bytes a token). Pages in RAM are mapped into the same arrays as the VRAM ones (CUDA
virtual memory with host-located memory, under WSL2 and on Windows), so the same kernels read them over PCIe and the
outputs are the same as with everything in VRAM; only the indexer's pooled keys, which every token reads in full,
and a staging range for prefill (about 1 GB at 1M tokens) take VRAM.

| One RTX 5090 at 400 W, through the server | 1,002,176-token prompt |
| --- | ---: |
| Time to first token | 148 s |
| Decode (DFlash 2) | 154 tok/s |
| Needles found (`scripts/needle_test.py --tokens 1000000`) | 7 of 8 |

Measured on 2026-12-09 with 3 GiB of experts in RAM as well (`QWEN4_EXPERTS_RAM_GIB=3`, 339K tokens of the KV in VRAM);
the missed code is a close call of the model's ([benchmarks](#measurements-at-1m-tokens)).
A 146K-token prompt with 111K of it in RAM: outputs identical, prefill 10.5 s against 10.1 s, decode 7% slower (FP16 KV).
On native Windows, 100K tokens with 70K in RAM: outputs identical, prefill and decode 7% slower. Shorter requests
use VRAM pages first and run as before. Details: [configuration](../configuration.md) (`QWEN4_KV_RAM_GIB`).

### Measurements at 1M tokens

`MAX_TOKENS=1048576 QWEN4_KV_RAM_GIB=12 QWEN4_EXPERTS_RAM_GIB=3`, otherwise the defaults (the KV pool: 339,264 tokens
in VRAM and 1,114,112 in host RAM, a 1 GiB staging range for prefill). `scripts/needle_test.py --tokens 1000000`
(8 access codes spread through filler code, `temperature` 0), measured on 2026-12-09:

| Drafter | Prompt | Time to first token | Decode | Needles |
| --- | ---: | ---: | ---: | --- |
| DFlash 2 (default) | 1,002,176 tokens | 148.1 s | 153.6 tok/s | 7 of 8 |
| none (`QWEN4_SPEC=none`) | 1,002,176 tokens | 143.3 s | 100.6 tok/s | 7 of 8 |

The missed code is the fifth of the eight (56% deep). The model leaves it out of its ordered list (0.06% where it
belongs) and, after the eighth, either ends the answer or adds it (through the engine library: 42% against 58%), so
small numerical differences decide it: the server ends there with or without the drafter, the engine library adds it.
It does not come from the KV pages in host RAM (the same outputs as in VRAM), the FP8 indexer keys (FP32 keys miss it
too) or the prefill chunk. Prefill slows down as the context grows (12,000 tokens/s at the start, 4,400 at
1M), since every token's indexer scores all the groups before it. A larger prefill chunk takes about 0.24 MiB of VRAM
per token of the chunk for its work buffers, so the KV in VRAM shrinks; the default is 4096. Through the engine
library with an 8,192-token chunk and FP32 indexer keys, without the drafter: 1,002,390 tokens in 127 s, and all 8 of
another set of needles. With all experts in VRAM the server starts the same
1M context with 110,208 tokens of the KV in VRAM.

Where the KV pages are does not change the outputs. A 146K-token prompt (FP16 KV, 111K of it in host RAM against all in
VRAM): prefill 10.5 against 10.1 s, decode 162 against 173 tok/s; native Windows, 100K tokens (FP8 KV, 70K in RAM):
prefill 7.2 against 6.7 s, decode 226 against 243 tok/s.

## Speed

v0.16.0 (2026-12-29), the defaults with `MAX_SEQS=8`, the same scripts and settings ([All models](../benchmarks.md#all-models)):

| On one RTX 5090 at 400 W, through the server | NVFP4 (`qwen4-nvfp4`) | GGUF `UD-Q4_K_XL` (default) | Qwen3.8-27B (`gdnfp4`) |
| --- | ---: | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s) | **887 / 1,129 / 621** | 772 / 978 / 545 | 452 / 660 / 259 |
| Concurrent requests, total: 1 / 4 / 8 (tok/s) | **1,026 / 2,003 / 2,955** | 926 / 1,854 / 2,609 | 292 / 924 / 1,353 |
| Prefill of 19.5K / 73K / 152K tokens (tok/s) | **32,733 / 35,002 / 33,967** | 24,745 / 24,847 / 24,268 | 11,477 / 8,958 / 6,771 |
| Time to first token for a 152K-token prompt | **4.5 s** | 6.3 s | 22.4 s |
| Requests at once, at the full 262,144-token context | 8 | 223,232 tokens with 4 (8: about 196,000) | 8 by default, up to 16 |

### DFlash 2 or MTP

`QWEN4_SPEC` chooses the drafter; the server loads one. DFlash 2 drafts 7 tokens in one pass. The MTP layer drafts one
token per pass, and the engine decides at every step how many are worth it, up to 5 with `mtp:5`. Tokens per second of
one request (`UD-Q4_K_XL`, 320 tokens, in-process, RTX 5090 at 400 W, 2026-12-28):

| Text | `mtp:5`, t = 0.6 | `dflash:7`, t = 0.6 | `mtp:5`, greedy | `dflash:7`, greedy |
| --- | ---: | ---: | ---: | ---: |
| JSON records | 735 | 707 | 650 | 689 |
| Python module / C++ with explanations | 532 / 507 | 553 / 462 | 569 / 576 | 558 / 553 |
| Reasoning: mathematics / a travel plan | 750 / 479 | 902 / 428 | 780 / 483 | 961 / 457 |
| English explanation / essay / story / email | 528 / 443 / 384 / 520 | 476 / 427 / 324 / 463 | 495 / 442 / 394 / 491 | 466 / 390 / 355 / 500 |
| Japanese explanation / essay | 446 / 384 | 429 / 326 | 455 / 374 | 453 / 313 |
| Continuing a document: Python / English / Japanese | 584 / 388 / 311 | 569 / 342 / 290 | 577 / 417 / 290 | 506 / 350 / 287 |
| **Harmonic mean of the 14 texts** | **472** | 437 | **471** | 444 |

- **MTP** suits chat and writing; its layer keeps a KV cache of its own, so the context that fits is shorter with a GGUF
  (168,960 tokens with the defaults).
- **DFlash 2** suits long mathematical reasoning and repetitive structured output.
- Choosing between the two within a request does not pay: telling them apart takes as many steps as it gains.

### Detailed runs

`WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` with its defaults: KV cache `fp8` with FP8 indexer keys, the
DFlash 2 drafter (`QWEN4_SPEC=dflash:7`), `MAX_SEQS=4`, `MAX_TOKENS=262144`, `VISION=host`. Measured on 2026-12-08
on `c3c1c3c` (the serving image built from the checkout, CUDA 13.3), the same GPU, power limit, host and scripts as
above. The Qwen3.8-27B column repeats the 2026-12-28 runs of `gdnfp4` with DSpine.

| Through the server | Qwen4-35B-A3B | Qwen3.8-27B (`gdnfp4`) |
| --- | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s, median of 3) | 669 / 729 / 411 | 492 / 696 / 257 |
| ... range | 600–671 / 709–764 / 395–437 | 376–530 / 648–699 / 256–272 |
| Concurrent, sum at C=1 / 4 (tok/s; reasoning prompt, 4,096 tokens each, 2 runs) | 632 / 1,275–1,277 | 284 / 856–868 |
| Concurrent, wall at C=4 (tok/s) | 1,203–1,206 | |
| Prefill of 19.5K / 73K / 152K tokens (tok/s, cold) | 15,868 / 15,012 / 14,097 | 11,569 / 9,054 / 6,850 |
| Time to first token, 19.5K / 73K / 152K | 1.23 / 4.86 / 10.8 s | 1.68 / 8.06 / 22.2 s |
| Decode after the 19.5K / 73K / 152K-token prompt (tok/s, 256 tokens) | 298 / 282 / 275 | |

The prompts, sampling and timing are those of [One request](qwen3.8-27b.md#one-request), [Concurrent requests](qwen3.8-27b.md#concurrent-requests)
and [Agent sessions and long documents](qwen3.8-27b.md#agent-sessions-and-long-documents). Decode reads only the 8 experts each
token routes to (3B active parameters) instead of every weight. With four requests the experts they
route to differ, so the reads grow with the requests: the sum is twice one request's, not four times. Prefill time
per token grows little with the position: attention reads at most 2,048 tokens per query (the indexer that picks
them still scores the whole context, in groups of four tokens).

### Agent sessions and long documents

- **agent** (the scenario above): one session: time to the first token of a later turn 0.52 s (p50), decode
  500 tok/s (p50), 99.96% of the reusable prompt tokens from the prefix cache. Four at once: 0.21 s, 210 tok/s each,
  all of the reusable tokens. The turns differ between runs, so the decode rates are rough.
- **longctx**: a follow-up question on the same document: 19.5K tokens 0.05 s (first question 1.24 s), 73K 0.10 s
  (4.83 s).

The prefix cache works as Qwen3.8-27B's ([architecture.md](../architecture.md#9-prefix-cache)): checkpoints of the
recurrent state in pinned host memory, at the positions the server asks for (the end of the system prompt, of each
message) and every `CHECKPOINT_INTERVAL` tokens, with the KV pages shared by reference. Before it had them (the
`c3c1c3c` build of 2026-12-08) a request could only continue a finished one kept in a free parking area: a follow-up
question on a document took as long as the first, and four agents at once reused 22% of the reusable tokens (4.5 s to
the first token of a later turn). Decode is unchanged (code / JSON / prose 670 / 734 / 412 tok/s,
`20261208-051803-qwen4-decode-pm32.json`; agent and longctx in `20261208-051723-qwen4-agent-pm32.json`).

### KV cache capacity

12,160 bytes per token (10 attention layers of FP8 K and V, 2 heads of 256, and FP8 indexer keys): the full
262,144-token context with `MAX_SEQS=4`, the vision tower, DFlash 2 and `PREFILL_CHUNK=2048`, 1.24 GiB of VRAM still free; 243,712 tokens
with `MAX_SEQS=8`; 148,480 with an FP16 KV cache. Other KV types and drafters:
[configuration.md](qwen4-35b-a3b.md).

### Batched decode through 32 workers

With the engine built and `HF_HOME` pointing to the tested GGUF and DFlash 2 downloads, run

```sh
python scripts/bench_qwen4_lanes.py --workers 4 8 12 16 24 32 32 --steps 128
```

On v0.14.0 under WSL2 (2026-12-23), 32 workers and 96 measured steps: 2,418 tokens/s with DFlash 2 and 2,512
with the standalone MTP GGUF (`--mtp` with its path; one draft per worker in the default 64 rows).

This measures aggregate output tokens/s for a fixed number of active sequences, excluding prefill,
eight warmup steps and HTTP overhead. The benchmark uses distinct short prompts, fixed seeds,
temperature 0.7, NVFP4 KV, a 65,536-token pool and a prefill chunk of 768. It ignores EOS to keep all
workers active. Set `QJET_LIB` to compare builds. The full token hashes should match across builds
with the same settings. Use the prefix hashes to compare equal output lengths with `--no-draft`.
Use `--mtp builtin --depth 3` for the MTP layer in shard one or `--mtp PATH` for a standalone
MTP GGUF. The depth is an upper bound. With 32 workers the default 64 verification rows allow one draft
per worker. When serving with `QWEN4_SPEC=mtp:3`, Qjet prefers a standalone MTP GGUF and falls
back to the built-in layer if present. The benchmark selects the requested file directly.

On an RTX 5090 under Windows, the grouped expert reduction and packed draft normalization gave
the following results against the previous local build. The last row repeats the same prompts
with the n-gram rows already cached. These are individual runs and will vary with clock speed and cache state.

| Workers | Before (tokens/s) | After (tokens/s) |
|---:|---:|---:|
| 4 | 871 | 884 |
| 8 | 1,345 | 1,380 |
| 12 | 1,735 | 1,778 |
| 16 | 1,977 | 2,053 |
| 24 | 2,290 | 2,370 |
| 32 | 2,499 | 2,607 |
| 32 (repeat) | 2,588 | 2,686 |

#### Batched MTP

The same Windows RTX 5090 setup with the December 7 built-in MTP layer, sampled decoding and
128 measured steps gave the following aggregate rates. Both builds used the grouped expert
improvements above. The full output token hashes matched for each worker count.

```sh
python scripts/bench_qwen4_lanes.py --mtp builtin --depth 3 --workers 2 4 8 16 24 32 --steps 128
```

| Workers | Per-worker MTP (tokens/s) | Batched MTP (tokens/s) |
|---:|---:|---:|
| 4 | 847 | 1,027 |
| 8 | 1,070 | 1,433 |
| 16 | 1,249 | 1,806 |
| 24 | 1,888 | 2,447 |
| 32 | 2,023 | 2,714 |

Set `QWEN4_BATCH_MTP=0` to repeat the comparison with the same build. Both paths verify together.
The default 64-row budget caps the draft depth at one for 24 and 32 workers. Measure the same prompts
with `--no-draft` to see whether drafting pays off for your workload.

At 32 workers, wider verification helped on a repetitive JSON task and slowed the mixed prompts.
The table uses the second run of each prompt set on the RTX 5090. The mixed test uses temperature
0.7 and 128 steps. The JSON test uses greedy decoding and 96 steps. It asks for sequential IDs
with a constant Boolean field, without a grammar mask. Both the prompts and sampling differ.

| Verification rows | Drafts per worker | Mixed (tokens/s) | Repetitive JSON (tokens/s) |
|---:|---:|---:|---:|
| 64 | 1 | 2,790 | 3,452 |
| 96 | 2 | 2,606 | 3,914 |
| 128 | 3 | 2,310 | 3,877 |

The 128-row run used about 0.20 GiB more VRAM than 64 rows. To repeat, run each benchmark
with `--batch-rows` set to 64, 96 and 128. The last command checks all three widths against
plain decoding, including a request beyond the sparse attention threshold.

```sh
python scripts/bench_qwen4_lanes.py --mtp builtin --workers 16 24 32 32 --steps 128 --batch-rows 128
python scripts/bench_qwen4_lanes.py --mtp builtin --workers 32 32 --steps 96 --workload json --temperature 0 --batch-rows 128
python scripts/qwen4_test.py --suites wide --kv-dtype nvfp4
```

#### Adaptive MTP

Set `QWEN4_BATCH_ROWS=auto` with `QWEN4_SPEC=mtp:3` to let Qwen4 choose the batch's draft depth.
The controller starts at one draft and estimates the chance of accepting each successive draft.
It uses the median of up to seven recent step times per depth, excluding graph setup and time
spent between the draft and verify calls. It holds a depth for at least five eligible steps
and normally requires a 2% estimated throughput gain to change it. Occasional longer steps
measure acceptance beyond the current depth.

The switching test keeps one engine loaded across mixed prompts, repetitive JSON, then mixed
prompts again. These are aggregate tokens/s on the second cycle of each setting at 32 workers
on the Windows RTX 5090, with 96 timed steps per phase and eight warmup steps. The first 96
tokens per worker matched across settings. Timing can change the width sequence on each run.

| Row budget | Mixed | Greedy JSON | Back to mixed |
|---|---:|---:|---:|
| 64 | 2,810 | 3,435 | 2,819 |
| 96 | 2,653 | 3,906 | 2,626 |
| 128 | 2,325 | 3,847 | 2,296 |
| auto | 2,799 | 3,825 | 2,752 |

Repeat with `--batch-rows 64`, `96`, `128` and `auto`. The benchmark prints a histogram of the first
worker's block length, including the anchor. The test checks adaptive output against plain decoding.

```sh
python scripts/bench_qwen4_lanes.py --workers 32 32 --steps 96 --workload switch --mtp builtin --batch-rows auto
python scripts/qwen4_test.py --suites adaptive --kv-dtype nvfp4 --n 160
```

#### Graph cache

The lane graph cache holds 128 layouts. A first visit runs eagerly, a second captures the graph,
and subsequent visits replay it. Capacity misses evict the least recently used layout.
Set `QWEN4_GRAPH_STATS=1` for counts on shutdown. To alternate a hot layout with
seeded permutations of the same workers, run

```sh
python scripts/bench_qwen4_lanes.py --no-draft --workers 8 --steps 320 --churn
```

On Windows RTX 5090 this synthetic stress test reached 810 tokens/s with whole-cache clearing
and 889 with selective eviction (95th percentile step 16.43 and 12.00 ms), with the same full token
hashes. A regular 4–32 worker sweep saw no evictions, so the stress result does not predict a gain
for fixed layouts.

#### Single-row lanes and n-gram read-ahead

A worker that verifies only its anchor always commits that row, so its recurrent state is
updated during verification even when other workers have drafts; only workers verifying
several rows enter the recurrent replay kernel.

With the SSD n-gram table, the next anchor is known as soon as the sampler returns. QJet
uses each request's last two committed tokens and its new anchor to start reading the next
step's rows while the GPU updates recurrent state (`QWEN4_PLE_ANCHORS`, on by default).
Only the GPU's actual request decides which rows are used. On the Windows RTX 5090 (built-in
MTP, 64 verification rows, 96 measured steps, mixed prompts at temperature 0.7, warm medians
of three cycles per process, full token hashes matching across all runs):

| Workers | Read-ahead off (tok/s) | Read-ahead on (tok/s) | Change |
|---:|---:|---:|---:|
| 8 | 1,599.3 | 1,620.6 | +1.33% |
| 16 | 2,148.2 | 2,188.0 | +1.85% |
| 24 | 2,634.0 | 2,699.2 | +2.48% |
| 32 | 2,989.0 | 3,053.0 | +2.14% |

The off sweep ran first, so OS file caching may have helped the second process. At 32 workers
the first run's 95th percentile step time fell from 78.06 to 19.66 ms (a single comparison;
SSD stalls vary between runs). On WSL2 (in-process, FP8 KV, greedy, mean of three rounds), MTP
at 8 / 16 / 32 workers gained 4.0 / 2.8 / 2.4% and DFlash 2 0.3–1.4%, with identical outputs.

#### Grouped MoE tile shapes

Two shapes of the grouped routed-expert kernels are tuned for the tested GGUF: the Q5_K
gate / up projection stages its activations in shared memory (`QJET_MOE_Q5_STAGE`) and the
Q6_K down projection runs four warps per block (`QJET_MOE_Q6_SMALL`). Both are on by default
and keep the outputs identical. On the 32-worker mixed test on Windows (64 verification rows,
128 steps, NVFP4 KV, median warm throughput, same build):

```sh
python scripts/bench_qwen4_lanes.py --workers 32 32 32 32 --steps 128 --mtp builtin --batch-rows 64
```

| Grouped projection settings | Aggregate tokens/s |
|---|---:|
| Both off | 2,799.8 |
| `QJET_MOE_Q5_STAGE` only | 2,822.7 |
| `QJET_MOE_Q6_SMALL` only | 2,826.2 |
| Both (default) | 2,846.0 |

All four settings returned the same 6,710 measured tokens. On WSL2 (in-process, FP8 KV,
greedy, mean of three rounds), both together gave DFlash 2 at 8 / 16 / 32 workers +1.7 / +2.0 /
+1.7% and MTP at 16 / 32 workers +2.9 / +1.2%.

## Quality

There is no reference recording of the BF16 model (113.6 GB); the engine is checked against llama.cpp (`db7654fe`) on
the same GGUF. Next-token distributions over a prefill and over 128 decoded tokens
(teacher forcing, the top-20 distribution at each position): KL 0.053 (top-1 89.3%) and 0.034 with the default FP8 KV
cache, 0.050 and 0.029 with FP16; llama.cpp's own prefill and decode differ by 0.027. Tasks through the server,
thinking off, greedy, measured on 2026-12-07 on an earlier build:

| Task | Qwen4-35B-A3B | llama.cpp, same GGUF | Qwen3.8-27B, GGUF `UD-Q4_K_XL` |
| --- | ---: | ---: | ---: |
| GSM8K (300 fixed questions) | 95.3% | | 95.7% |
| BFCL v3 simple / multiple / parallel / parallel_multiple | 90.2 / 90.5 / 63.5 / 73.0% | 89.2 / 90.5 / 59.5 / 75.5% | 97.0 / 96.5 / 78.5 / 81.5% |
| BFCL v3, all 1,000 | 81.5% | 80.8% | 90.1% |
| Japanese: JSQuAD / ja-en / en-ja / XL-Sum, LLM-judged | 98.0 / 93.0 / 86.0 / 93.8 | | 99.3 / 96.5 / 92.8 / 100 |

The parallel losses are mostly one call where several are expected, and llama.cpp makes the same ones, so they are
the model's. The Japanese set says Qwen4-35B-A3B writes Japanese a little worse than Qwen3.8-27B (translation into
Japanese and summaries most), not that the engine loses quality. The scripts are those of [Tasks](qwen3.8-27b.md#tasks)
(`quality_gsm8k.py`, `quality_tools.py`, `quality_ja.py`).

## Reproduce

```bash
scripts/download-weights.sh --weights unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL
WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL docker compose up -d serve
uv run scripts/bench_agentic.py --label decode --scenarios decode --decode-reps 3
uv run scripts/bench_concurrent.py --label concurrent --prompts reason --concurrency 1,4 --max-tokens 4096 --reps 2 \
  --extra-body '{"temperature":1.0,"top_p":0.95,"top_k":20,"presence_penalty":0}'
uv run scripts/bench_agentic.py --label agent --scenarios agent,longctx
uv run scripts/bench_agentic.py --label prefill-s0 --seed 0 --scenarios longctx --longctx-tokens 32000,120000,250000
```

The runs are [results/](../results/) `20261208-*-qwen4-*.json`.
