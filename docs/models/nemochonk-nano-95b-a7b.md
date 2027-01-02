# NemoChonk Nano 95B A7B

[NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano, preview) runs
from Mistral's release (MXFP4 experts, 63 GB) or from a GGUF, with an engine of its own (`libnemochonk.so`).

Contents: [Specification](#specification) · [Weights](#weights) · [How it runs](#how-it-runs) ·
[Settings and behavior](#settings-and-behavior) · [What fits](#what-fits) · [Speed](#speed) ·
[KV cache types](#kv-cache-types) · [Basalt on the same PC](#basalt-on-the-same-pc) · [Reproduce](#reproduce)

## Specification

| | |
| --- | --- |
| Layers | 40 blocks: 32 with a gated delta product (a recurrent state), 8 with sparse multi-query attention; an MTP block |
| Experts | 512 per layer in 28 of the blocks, 10 per token (7B active parameters) |
| Dimensions | width 3072 |
| Weight formats | safetensors (MXFP4): **yes** · GGUF: **yes** |
| Context | 131,072 tokens by default, up to 1,048,576 with fewer experts in VRAM |
| KV cache | FP8 by default, 5,805 bytes per token |
| Requests at once | 8 |
| Speculative decoding | DFlash 2, up to 15 tokens a step (default), or MTP, up to 3 (`SPEC=mtp`), and lookup |
| Images and videos | images only |
| Host RAM | about 28 GB free for the release, about 13 GB for the GGUF `IQ3_XXS` ([What fits](#what-fits)) |
| Profiles | `nemochonk-nano-mxfp4`, `nemochonk-nano-gguf` |

Design: [architecture.md](../architecture.md#16-nemochonk-nano-95b-a7b).

## Weights

| `WEIGHTS` | Format | Download | |
| --- | --- | ---: | --- |
| `nemochonk` | safetensors, MXFP4 | 63 GB | Mistral's release, with its MTP block and vision tower |
| `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS` | GGUF | 37 GB | less host RAM, and the faster one: 15% more for one request, 35% for four |
| `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:QUANT` | GGUF | 27–53 GB | `UD-IQ2_XXS`, `UD-Q2_K_XL`, `UD-IQ3_XXS`, `UD-Q3_K_XL`, `UD-Q4_K_XL` (these files' speed is not measured; [GGUF types](#gguf-types)) |

NemoChonk Nano 95B A7B (Mistral 5 Nano, preview) has its own engine library (`libnemochonk.so`). `WEIGHTS=nemochonk` (or
the profile `nemochonk-nano-mxfp4`) serves Mistral's release, 63 GB: the routed experts in MXFP4, the other matrices in FP8.
A GGUF of the model is named like any (`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS`; also those in
several files), with its images' tower from the repository's `mmproj*.gguf`. Images as mistral_common 2.0 prepares them (at
most 1540 pixels a side, a token per 28 x 28 pixels and one per line); no videos.

```bash
scripts/download-weights.sh --weights nemochonk
QJET_PROFILE=nemochonk-nano-mxfp4 docker compose up -d serve
```

## How it runs

- **Experts in VRAM and in host RAM.** The routed experts take 46 GiB: about half stay in VRAM, the others in pinned
  host memory, each in one place only. In decode steps the CPU computes the ones in RAM while the GPU computes its own,
  with the same bits, and the experts a conversation uses move into VRAM as it goes.
- **Speculative decoding** with a DFlash 2 drafter (up to 15 tokens a step, as many as their probabilities are
  worth) and guesses that continue tables, counters and copied text (up to 31 tokens). Every token is the one plain
  decoding of the request alone gives, also in batches of up to 8 (`scripts/nemochonk_test.py`).
- **Or the checkpoint's MTP block** (`SPEC=mtp`, nothing more to download): 9% slower over nine kinds of text, 4% faster in
  Japanese ([measured](#mtp-or-dflash-2)).
- **It always reasons.** `reasoning_effort` is low, high or max; with thinking off it reasons briefly and the server
  leaves the reasoning out, also before structured output and a forced tool call.
- **Host RAM decides the speed.** With about 28 GB free the engine reads prompts 4,096 tokens at a time, with a few GB more
  up to 16,384 (5,100 and 8,300 tok/s on a 14.9K-token prompt), and with too little it stops with a message; under WSL2 raise `memory` in `.wslconfig`. The GGUF `IQ3_XXS` (37 GB, profile `nemochonk-nano-gguf`)
  needs about 13 GB and is faster, since fewer of its experts are in RAM ([measured](#mtp-or-dflash-2)). The configurator and the stats page show
  [what fits](#what-fits) before a load.

## Settings and behavior

The model is larger than the card, so the routed experts (45 GiB in MXFP4) are split: as many as fit stay in VRAM, the
others in pinned host memory, where the CPU computes them in decode steps
(`NEMOCHONK_VRAM_MARGIN_GIB`, `NEMOCHONK_EXPERTS_VRAM_GIB`). The experts used most move into VRAM as the server runs
(`NEMOCHONK_ADAPT`). With a 32 GB card the release needs about 28 GB of free host RAM; under WSL2, which takes half of the
PC's memory by default, raise `memory` in `.wslconfig` when the engine says it is short. A longer context (`MAX_TOKENS`, up to
1,048,576; 131,072 by default), more requests and longer prompt chunks take VRAM from the experts: where host RAM is short
of them, the engine shortens the chunks (its log says so), which slows long prompts. The vision tower (`VISION=disk`, the default) stays on the disk and is read when an
image comes.

<a id="gguf-types"></a>**GGUF types.** The same holds for a GGUF whose experts are Q2_K to Q6_K, IQ1_S to IQ4_XS or MXFP4 blocks, in any mix, and whose other
matrices are those, Q4_0, Q8_0 or IQ4_NL (or not quantized): ISTA-DASLab's `IQ3_XXS` and unsloth's files. With free RAM the CPU also
keeps up to 4 GiB of second copies that it reads faster (`NEMOCHONK_CPU_COPIES_GIB`; not of Q5_K and Q6_K experts). With other types
(Q4_1, Q5_1, or experts in Q4_0, Q8_0 or IQ4_NL) the GPU reads the experts in RAM over PCIe, which takes up to twice as long a step.
In-process, one request, DFlash 2, 128K, greedy, tok/s (chat / JSON / prose; the files but `IQ3_XXS` made with `llama-quantize`):

| Experts, other matrices | Experts | v0.18.1 | v0.19.0 |
| --- | ---: | ---: | ---: |
| MXFP4 and Q3_K up, Q2_K down; Q5_K, Q6_K, Q8_0 | 34.1 GiB | 195 / 412 / 189 | 316 / 687 / 280 |
| Q3_K; Q6_K | 36.8 GiB | 127 / 365 / 126 | 208 / 582 / 218 |
| MXFP4; Q8_0 | 44.6 GiB | 182 / 328 / 216 | 293 / 616 / 295 |
| IQ3_XXS and others (ISTA-DASLab) | 31.2 GiB | 343 / 691 / 323 | 340 / 681 / 320 |

The KV cache is FP8 as the release is trained (`KV_DTYPE=fp8`), or `fp8k_nvfp4v` or `nvfp4`, which take 17% and 35% less
VRAM and leave it to the experts. That matters for long contexts: 2 GiB at 1M tokens, 0.3 GiB at 128K. Decoding is no
faster for it, but less host RAM is needed, and a PC short of it can keep longer prompt passes ([measured](#kv-cache-types)).

<a id="kv-cache-size"></a>**Several conversations.** `MAX_TOKENS` is the limit of one request; all requests and the prefix cache share one KV
pool in VRAM (`KV_POOL_TOKENS`: by default `MAX_TOKENS` and 32,768 tokens more, so 163,840). What no running request needs moves
to host RAM when the pool is full (`QJET_KV_RAM_GIB`, 4 GiB by default: about 740,000 tokens) and comes back when its
conversation goes on, instead of being read again ([measured](#more-conversations-than-the-kv-pool-holds)). A larger pool lets more long requests run at the same time; every 131,072
tokens take 0.6 to 0.7 GiB of VRAM, and that much more of the experts goes to host RAM.

Speculative decoding (`SPEC=dflash2`, the default) drafts up to 15 tokens per step with a DFlash 2 drafter, for a single
request no more than their probabilities promise; a single request's steps also continue tables, counters and copied text
by up to 31 tokens (`NEMOCHONK_LOOKUP`). Up to 8 requests decode in one batched step, each with its own drafts. Every
row's token is drawn with its position's key, so drafts and other requests do not change what is sampled. Requests with
penalties, logit bias or logprobs decode one token per step.

<a id="mtp-or-dflash-2"></a>**MTP or DFlash 2.** The default drafts with [tlwu/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2)
in blocks of 16, of which a step verifies the tokens likely enough (`NEMOCHONK_DRAFT_SURE`), and the lookup. `SPEC=mtp`
drafts up to 3 tokens with the checkpoint's MTP block instead; so does the server, with a note in its log, until the
drafter is downloaded. With the drafter the engine leaves the MTP block out, so it needs 1.2 GiB less memory in all. Measured in-process with the release (RTX 5090 at 400 W,
FP8 KV, temperatures 0 to 1 with fixed seeds), the text being the same in every case:

| tok/s | MTP | DFlash 2 |
| --- | --- | --- |
| One request, nine kinds of text | 351 | 383 (+9%) |
| - CSV to JSON / edits / structured / code / math | | +54% / +16% / +9% / +7% / +5% |
| - conversation, tools / English prose / Japanese | | +4% / −1% / −4% |
| 2 / 4 / 8 requests, sum | 366 / 439 / 436 | 433 / 551 / 574 |

With the GGUF (`IQ3_XXS`), through the server, greedy, 500 tokens, one run each, again the same text for both drafters:

| tok/s, code / JSON / prose / Japanese | MTP | DFlash 2 |
| --- | --- | --- |
| One request | 335 / 339 / 316 / 268 | 388 / 381 / 315 / 273 (0 to +16%) |
| The four at once, each | 144 / 142 / 134 / 119 | 189 / 177 / 155 / 141 (+16 to +31%) |
| One request, the release | | 326 / 296 / 292 / 270 |
| The four at once, each, the release | | 144 / 117 / 118 / 109 |

Another drafter of the same shape can be named with `QJET_DRAFT_MODEL` ([Another DFlash 2
drafter](README.md#another-dflash-2-drafter)). NemoChonk has two families of them: those with 16 heads that read the features
as tlwu's does run; those with 24 heads (TensorFold's and its derivatives) are another shape, and are refused with the reason.

The server renders prompts with its own template of the release's format (`frontend/templates/nemochonk.jinja`).
`reasoning_effort` is `low`, `high` (the default) or `max` ([all values](../api.md#reasoning-effort)); thinking off (`enable_thinking: false`) is `low`, whose
reasoning is not returned. The sampling defaults are the release's (temperature 1.0, top_p 1.0, min_p 0.005).

## What fits

The configurator and the stats page say before a load whether the model runs on this PC: how many of its experts stay
in VRAM, how many go to host RAM, the free host RAM that takes and the decode speed (`frontend/moe_plan.py`, from the
sizes in `frontend/models/nemochonk.toml`, or a GGUF's header; within 0.2 GiB of the engine's log in the six settings
it was checked with). With 32 GB of VRAM, 8 requests at once, `SPEC=mtp` and enough RAM for the longest prompt passes:

| Weights | Context | Experts in host RAM | Free host RAM | Decode, one conversation (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `nemochonk` | 128K | 24.6 GiB | 30 GiB | 314 |
| `nemochonk` | 256K | 25.4 GiB | 30 GiB | 310 |
| `nemochonk` | 1M | 29.6 GiB | 35 GiB | 269 |
| GGUF `IQ3_XXS` | 128K | 9.6 GiB | 14 GiB | 314 |
| GGUF `IQ3_XXS` | 1M | 14.5 GiB | 19 GiB | 281 |

The release also runs with about 1 GiB less, in shorter prompt passes (a WSL2 of 32 GB). The speeds were measured on one
PC (an RTX 5090 at 400 W, a Core Ultra 9 285K).

That is what must be free for the start. As conversations come the server takes more, which the configurator shows as
"Host RAM at most" with its parts: with the default settings 32 GiB for the release and 21 GiB for `IQ3_XXS` (the experts, 4 GiB
for the KV cache of waiting conversations, 2 GiB for the prefix cache's states, and for the GGUF 4 GiB of copies). These parts
are allocated as needed and stay smaller on a PC that does not have the RAM. Measured through the server: 32.4 and 21.4 GiB, of which
3.5 GiB for KV cache that six conversations did not fill are added.

What counts as the PC's RAM, and what the messages suggest, depends on where the server runs:

| Where | The RAM that counts | When it is short |
| --- | --- | --- |
| Linux | All of it, less about 2 GiB for the system | Close programs, a smaller GGUF, a shorter context |
| WSL2 (Docker Desktop too) | What WSL2 gets, by default half of the PC's, less about 2 GiB | The same (programs in WSL2), or raise `memory` in `.wslconfig` |
| Windows package | All of it, less about 5 GiB; the GPU can read at most half of the RAM ("Shared GPU memory" in the Task Manager), so the release needs a PC with 64 GB | Close programs, a smaller GGUF, a shorter context |

On a PC with too little RAM for the release the first run of the
configurator starts with a GGUF that fits. A load that finds too little memory says so in the log, on the stats page,
at `/health` and in the answer to requests (503), with what to change.

## Speed

`WEIGHTS=nemochonk` (Mistral's release, `QJET_PROFILE=nemochonk-nano-mxfp4`) with FP8 KV cache, `SPEC=mtp`
(the default until DFlash 2 [replaced it](#mtp-or-dflash-2)) and lookup, `MAX_SEQS=8`, `MAX_TOKENS=131072`. Measured on 2026-12-27 on the code before v0.15.0 (GSM8K at an earlier
commit), the same GPU and 400 W power limit. WSL2 has 40 GB of RAM (Core Ultra 9 285K, DDR5-4800): 21.7 GiB of the
experts are in VRAM, 24.6 GiB in host memory, and prompts run in passes of 16,384 tokens.

| Through the server | NemoChonk Nano, MXFP4 |
| --- | ---: |
| Decode, one request: code / JSON / prose (tok/s, median of 3) | 281 / 296 / 264 |
| ... range | 259–291 / 281–300 / 234–269 |
| Concurrent, sum at C=1 / 4 / 8 (tok/s; reasoning prompt, 4,096 tokens each, 1 run) | 304 / 649 / 824 |
| Prefill of 18.3K / 68.8K tokens (tok/s, cold) | 7,428 / 8,023 |
| Time to first token, cold / the same prompt again | 2.47 / 0.18 s, 8.57 / 0.13 s |
| GSM8K, 100 questions, 8 at once | 93 / 100 |

While another request decodes, a prompt runs 4,096 tokens at a time: beside a 16K-token prompt the longest pause of the
other's stream was 0.59 s. With 32 GB for WSL2 the passes shrink to 4,096 tokens: 5,510 / 6,112 tok/s and 3.33 / 11.25 s
to the first token for the same two prompts.

The model always reasons, so the decode runs return the reasoning (`enable_thinking` true): most of their 1,024 tokens
are reasoning about the task, also for JSON. The GGUF `IQ3_XXS` reads a 15,000-token prompt at 7,800 tok/s (in-process, after the first). These numbers cannot be compared row by row with the other models', which
answer directly.

## KV cache types

`KV_DTYPE` on 2026-12-27, in-process, `MAX_SEQS=8`. Next-token log loss over 21,500 tokens of fixed text (English and
Japanese prose, Python, C++), and its difference to FP8, which the release is trained with, with the standard error:

| | `fp8` | `fp8k_nvfp4v` | `nvfp4` |
| --- | ---: | ---: | ---: |
| KV cache, bytes per token | 5,805 | 4,797 | 3,789 |
| Log loss, English prose (4,096 tokens) | 1.962 | +0.002 ± 0.002 | +0.001 ± 0.002 |
| Log loss, Japanese prose (16,384 tokens) | 2.007 | +0.001 ± 0.001 | +0.003 ± 0.001 |
| Log loss, Python and C++ (512 tokens each) | 1.535, 1.079 | +0.006, -0.003 (± 0.006) | +0.006, -0.003 (± 0.007) |
| KL divergence to the FP8 run, the four texts | | 0.006–0.012 | 0.006–0.014 |
| Experts in host RAM at 128K / 1M (GiB) | 24.6 / 29.0 | 24.5 / – | 24.4 / 27.6 |
| Decode at 128K, conversation / JSON / prose (tok/s, 1 run) | 311 / 1,315 / 300 | 287 / 1,290 / 299 | 298 / 1,291 / 294 |
| ... at 1M | 279 / 1,215 / 272 | – | 262 / 1,216 / 274 |
| Prefill of 14.9K tokens at 128K / 1M (tok/s) | 8,179 / 6,257 | 8,218 / – | 8,253 / 7,955 |

The sampled answers differ between the types, and with them the accepted drafts; a step takes
about the same time (6.1 / 6.3 / 6.1 ms on conversation at 128K, 6.8 / – / 6.9 ms at 1M). At 1M the VRAM that `nvfp4` leaves kept
prompt passes of 16,384 tokens within the host RAM (40 GB for WSL2), where FP8 fell back to 8,192: that is its faster prefill.

## More conversations than the KV pool holds

Six conversations that begin with the same 3,000-token prompt, one of 60K and five of 40K tokens (260K in all, as a coding agent
and its subagents), in a pool of 163,840 tokens: three turns one after the other, then one turn with all six at once. GGUF
`IQ3_XXS`, DFlash 2, through the server, 1 run on 2027-01-02; the texts of the first three turns are the same.

| | `QJET_KV_RAM_GIB=0` (up to v0.18.1) | 4 GiB, the default |
| --- | ---: | ---: |
| Prompt tokens from the cache, turns 2 and 3 | 7% | 100% |
| Time to first token, 60K / 40K | 7.8 / 5.1 s | 0.18 / 0.15 s |
| ... with all six at once | 9.1–36.9 s | 0.22–0.54 s |

## Basalt on the same PC

[Basalt](https://github.com/jesdga95/basalt) `d2c6d8d` (2026-12-26, `--kv int8 --seed 1`, otherwise its defaults) and
QJet, on Basalt's own three prompts and its 14.9K-token prompt, each engine in-process and started cold (decode: every
run, two of Basalt and three of QJet):

| tok/s, WSL2 with 40 GB | Basalt, `--ram-reserve-mib 1024` | QJet |
| --- | ---: | ---: |
| Conversation (1,200 tokens) | 223, 202 | 317, 315, 309 |
| Structured output (about 7,500 tokens) | 1,012, 1,027 | 1,313, 1,316, 1,329 |
| Prose (1,200 tokens) | 242, 224 | 298, 297, 302 |
| Prefill, 14.9K tokens | 3,591 | 8,282, 8,334 |

Both hold all experts in VRAM and RAM here (Basalt 216 of 512 a layer in VRAM). QJet's slowest run is
23 to 39% faster than Basalt's fastest, and QJet reads the prompt 2.3 times as fast. With 32 GB for WSL2 (the same day,
QJet before its last decode work):

| tok/s, WSL2 with 32 GB | Basalt, defaults | Basalt, `--ram-reserve-mib 256` | QJet | QJet without speculation |
| --- | ---: | ---: | ---: | ---: |
| Conversation | 62 | 99 | 223 | 172 |
| Structured output (without speculation 1,200 tokens) | 399 | 565 | 906 | 195 |
| Prose | 91 | 105 | 230 | 180 |
| Prefill, 14.9K tokens | 1,078 | | 5,113 | |

There Basalt read 7.1 GiB of the experts (4.0 GiB with the smaller reserve) from the SSD. On a PC whose RAM holds a copy
of every expert Basalt's documentation gives 401 / 1,770 / 372 tok/s and a 16K prefill at 14,565 tok/s; QJet has not
been measured on such a PC.

## Reproduce

```bash
scripts/download-weights.sh --weights nemochonk
QJET_PROFILE=nemochonk-nano-mxfp4 docker compose up -d serve
X='{"chat_template_kwargs":{"enable_thinking":true}}'
uv run scripts/bench_agentic.py --label decode --scenarios decode --decode-reps 3 --extra-body "$X"
uv run scripts/bench_concurrent.py --label concurrent --prompts reason --concurrency 1,4,8 --max-tokens 4096
uv run scripts/bench_agentic.py --label prefill-s0 --seed 0 --scenarios longctx --longctx-tokens 32000,120000 --extra-body "$X"
```

The runs are [results/](../results/) `20261227-*-nemochonk-nano.json` and `20261226-205349-gsm8k-nemochonk-mxfp4.json` (its name is in UTC).
