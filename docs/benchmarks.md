# Benchmarks

The models side by side, the conditions of every number, and what holds for all of them. The detailed runs, the quality
and the commands that reproduce them are on each model's page:

| Model | Speed | Quality | Reproduce |
| --- | --- | --- | --- |
| Qwen3.8-27B, NVFP4 and GGUF | [Speed](models/qwen3.8-27b.md#speed), [GGUF](models/qwen3.8-27b.md#gguf-weights) | [Quality](models/qwen3.8-27b.md#quality) | [commands](models/qwen3.8-27b.md#reproduce) |
| Qwen4-35B-A3B | [Speed](models/qwen4-35b-a3b.md#speed), [1M tokens](models/qwen4-35b-a3b.md#measurements-at-1m-tokens) | [Quality](models/qwen4-35b-a3b.md#quality) | [commands](models/qwen4-35b-a3b.md#reproduce) |
| Muse Glimmer 1.5 30B | [Speed](models/muse-glimmer-1.5-30b.md#speed) | [Quality](models/muse-glimmer-1.5-30b.md#quality) | [commands](models/muse-glimmer-1.5-30b.md#reproduce) |
| NemoChonk Nano 95B A7B | [Speed](models/nemochonk-nano-95b-a7b.md#speed) | [KV cache types](models/nemochonk-nano-95b-a7b.md#kv-cache-types) | [commands](models/nemochonk-nano-95b-a7b.md#reproduce) |

QJet against vLLM, SGLang and NInfer: [other-engines.md](other-engines.md). The JSON files of the speed numbers are in
[results/](results/).

## Conditions

| | |
| --- | --- |
| GPU | RTX 5090 (32 GB), power limit **400 W** (below the card's default 575 W; every number here is at 400 W) |
| Host | WSL2 (kernel 6.18), Docker with the NVIDIA Container Toolkit, NVIDIA driver 621.01 |
| Build | the serving image (CUDA 13.3) of the version or commit each table names; Qwen3.8-27B's detailed runs: `ac7333c` (after v0.15.1) |
| Date | each table's; Qwen3.8-27B's detailed runs: 2026-12-28 |

Prefill is power-bound at 400 W: the FP4 / FP8 GEMMs and attention all run at the power limit. The card's default
575 W limit and the energy per token at both limits are in [Power limit and energy](#power-limit-and-energy).

## All models

The numbers the README shows, measured on 2026-12-29 on v0.16.0 (the serving image built from the release's engine),
each model's shipped profile (`qwen3.8-27b-nvfp4`, `qwen4-35b-gguf`, `muse-glimmer-30b-nvfp4`), the same GPU, power limit and host as
above. Decode is the mean of ten runs, the concurrent sums of two, each long prompt ran once. The sampling is the same
for all (temperature 1.0, top-p 0.95, top-k 20, no seed); Qwen4-35B-A3B ran with `MAX_SEQS=8`. The column of the
Qwen3.8-27B GGUF is from v0.14.0 (2026-12-23; decode the median of three runs).

| Through the server | Qwen3.8-27B (`gdnfp4`) | Qwen3.8-27B GGUF `UD-Q4_K_XL` | Qwen4-35B-A3B NVFP4 (`qwen4-nvfp4`) | Qwen4-35B-A3B GGUF (default) | Muse Glimmer 1.5 30B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s) | 452 / 660 / 259 | 341 / 559 / 224 | **887 / 1,129 / 621** | 772 / 978 / 545 | 357 / 614 / 255 |
| ... standard error of the mean | 11 / 16 / 5 | | 24 / 10 / 5 | 20 / 9 / 11 | 14 / 16 / 4 |
| Concurrent, sum at C=1 / 4 / 8 (tok/s; reasoning prompt, 4,096 tokens each) | 292 / 924 / 1,353 | 223 / 683 / 974 | **1,026 / 2,003 / 2,955** | 926 / 1,854 / 2,609 | 380 / 1,030 / 1,396 |
| Prefill of 19.5K / 73K / 152K tokens (tok/s, cold) | 11,477 / 8,958 / 6,771 | 3,893 / 3,586 / 3,184 | **32,733 / 35,002 / 33,967** | 24,745 / 24,847 / 24,268 | 11,818 / 9,909 / 8,055 |
| Time to first token, 19.5K / 73K / 152K | 1.70 / 8.15 / 22.4 s | 5.00 / 20.3 / 47.7 s | **0.60 / 2.09 / 4.47 s** | 0.79 / 2.94 / 6.26 s | 1.54 / 6.85 / 17.5 s |

Muse Glimmer's prompts are 18.2K / 67.9K / 141K tokens of its own tokenizer. More requests at once: 16 on
[Muse Glimmer](models/muse-glimmer-1.5-30b.md#concurrent-requests), 32 on
[Qwen4-35B-A3B](models/qwen4-35b-a3b.md#batched-decode-through-32-workers).

v0.15.1, measured the same hour with the same scripts:

| Through the server, v0.15.1 -> v0.16.0 | Qwen3.8-27B (`gdnfp4`) | Qwen4-35B-A3B GGUF | Muse Glimmer 1.5 30B |
| --- | ---: | ---: | ---: |
| Decode, one request: code (tok/s) | 436 -> 452 | 640 -> 772 | 354 -> 357 |
| ... JSON | 668 -> 660 | 716 -> 978 | 599 -> 614 |
| ... prose | 261 -> 259 | 424 -> 545 | 228 -> 255 |
| Concurrent, sum at C=1 | 295 -> 292 | 681 -> 926 | 372 -> 380 |
| ... C=4 | 848 -> 924 | 1,590 -> 1,854 | 690 -> 1,030 |
| ... C=8 | 1,306 -> 1,353 | 2,110 -> 2,609 | 1,027 -> 1,396 |
| Prefill, 19.5K-token prompt (tok/s) | 11,370 -> 11,477 | 14,633 -> 24,745 | 11,759 -> 11,818 |
| ... 73K tokens | 8,907 -> 8,958 | 14,526 -> 24,847 | 9,852 -> 9,909 |
| ... 152K tokens | 6,726 -> 6,771 | 13,756 -> 24,268 | 7,994 -> 8,055 |
| Time to first token, 152K tokens | 22.6 -> 22.4 s | 11.0 -> 6.26 s | 17.7 -> 17.5 s |

The runs of a prompt differ: with these prompts single decode runs spread by 10 to 30%, so compare the means. Results:
[results/](results/) `20261229-*-v0151.json` and `*-v0160.json`.

NemoChonk Nano (`nemochonk`) was measured on 2026-12-27, before v0.15.0, with its MTP block (`SPEC=mtp`), in WSL2
with 40 GB of RAM. It always reasons, so its rows include the reasoning and do not compare with the others' one by one:

| Through the server | NemoChonk Nano 95B A7B |
| --- | ---: |
| Decode, one request: code / JSON / prose (tok/s, median of 3) | 281 / 296 / 264 |
| Concurrent, sum at C=1 / 4 / 8 (tok/s) | 304 / 649 / 824 |
| Prefill of 18.3K / 68.8K tokens (tok/s, cold) | 7,428 / 8,023 |
| Time to first token, 18.3K / 68.8K | 2.47 / 8.57 s |

## Quality at a glance

Tasks through the server, greedy; Qwen3.8-27B, Qwen4-35B-A3B and Muse Glimmer with thinking off. Each model's page has
the conditions and the other tests.

| | Qwen3.8-27B (`gdnfp4`) | Qwen3.8-27B GGUF `UD-Q4_K_XL` | Qwen4-35B-A3B | Muse Glimmer 1.5 30B | NemoChonk Nano |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K (300 fixed questions; NemoChonk Nano 100) | 95.0% | 95.7% | 95.3% | 95.3% | 93% |
| BFCL v3, tool calls (1,000 questions) | 89.0% | 90.1% | 81.5% | 93.6% | not run |

## Power limit and energy

The same scripts at 400 W and at the card's default 575 W, on the same day (2026-10-27) and the same code (`1b1b430`),
serving with the defaults. The energy is the whole board's, read from NVML's cumulative energy counter before and after
each request (`scripts/bench_energy.py`), so it includes the idle power (about 30 W) during the request.

| | 575 W | 400 W | 400 W vs 575 W |
| --- | ---: | ---: | --- |
| Decode, one request, code / JSON / prose (tok/s, median) | 391 / 507 / 263 | 386 / 500 / 259 | 1–2% slower |
| Concurrent, sum at C=1 / 4 / 8 (tok/s) | 319 / 1,020 / 1,546 | 313 / 939 / 1,403 | 2 / 8 / 9% slower |
| Time to first token, 19.5K / 73K-token document | 1.48 / 7.04 s | 1.86 / 8.71 s | 20% slower |
| Board power: decode / C=8 / prefill (W) | 420–456 / 564 / 570 | 374–408 / 402 / 390–396 | |
| Energy, decode code / JSON / prose (tok/J) | 0.72–0.88 / 1.09–1.14 / 0.58–0.59 | 0.80–0.95 / 1.22 / 0.63–0.66 | 8–13% more tokens per joule |
| Energy, concurrent C=1 / 4 / 8 (tok/J) | 0.62 / 1.68 / 2.45 | 0.70 / 2.14 / 3.15 | 13 / 27 / 29% more |
| Energy, prefill of 11.9K / 44.4K tokens (prompt tok/J) | 23.3 / 20.5 | 27.1 / 23.6 | 15–16% more |

Decode of one request draws 420–456 W even when it may draw 575 W, so the 400 W limit barely slows it. Prefill and
many concurrent requests use whatever the limit allows: 575 W buys 9–26% more speed for 40% more power. At 575 W the
board peaked at 580 W and 81 °C. The energy rows of the concurrent requests are one run of 2,048 tokens per stream,
timed until the last stream ends, so their tok/s is below the rows above (4,096 tokens, decoding streams only).

```bash
uv run scripts/bench_energy.py --label energy
```

The runs are [results/](results/) `20261027-*-pl575-*.json` and `20261027-*-pl400-*.json`.

## Known weak spots

- **NemoChonk Nano's long prompts** with 32 GB of host RAM: about 6,000 tok/s, half of the time spent copying the
  experts in host RAM over PCIe, once per 4,096 tokens.
- **Several long requests decoding at once.** Decode attention is tuned for one long request or several short ones;
  four requests with long contexts each decode slower per request than the bandwidth would allow.
- **Prefill beyond 100K tokens** slows down as attention takes over (6,288 tok/s at 194K), and is power-bound.
- **More than 16 concurrent requests** need Qwen4-35B-A3B (32). With Qwen3.8-27B and Muse Glimmer the batched GEMMs handle
  up to 64 rows: 16 requests of 4 tokens. NemoChonk Nano takes 8.
- Only the RTX 5090 is supported.
