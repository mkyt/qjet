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

The numbers the README shows, measured again on 2026-12-23 on v0.14.0 (the serving image built from the tagged code),
each model's shipped profile (`QJET_PROFILE=qwen3.8-27b`, `qwen3.8-27b-gguf`, `qwen4-35b`, `muse-glimmer-30b`), the
same GPU, power limit and host as above, with the commands of [Reproduce](models/qwen3.8-27b.md#reproduce): decode with `--decode-reps 3`
(the median of the three runs), concurrent requests with `--reps 1`, the prefill commands as they are.

| Through the server | Qwen3.8-27B (`gdnfp4`) | Qwen3.8-27B GGUF `UD-Q4_K_XL` | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
| --- | ---: | ---: | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s, median of 3) | 487 / 691 / 255 | 341 / 559 / 224 | 602 / 713 / 435 | 321 / 548 / 244 |
| ... range | 373–527 / 643–693 / 254–269 | 337–399 / 554–576 / 210–234 | 578–605 / 669–733 / 413–447 | 307–344 / 520–587 / 230–246 |
| Concurrent, sum at C=1 / 4 / 8 (tok/s; reasoning prompt, 4,096 tokens each) | 283 / 852 / 1,306 | 223 / 683 / 974 | 683 / 1,626 / (4 at most) | 373 / 700 / 1,038 |
| Prefill of 19.5K / 73K / 152K tokens (tok/s, cold) | 11,565 / 9,049 / 6,831 | 3,893 / 3,586 / 3,184 | 21,479 / 21,898 / 21,300 | 11,820 / 9,924 / 8,047 |
| Time to first token, 19.5K / 73K / 152K | 1.68 / 8.06 / 22.2 s | 5.00 / 20.3 / 47.7 s | 0.91 / 3.33 / 7.14 s | 1.54 / 6.84 / 17.6 s |

Qwen4-35B-A3B's prefill was measured again on 2026-12-28, after the change of its long prompt passes (v0.14.0: 1.34 /
5.01 / 11.0 s; the NVFP4 release: 0.77 / 2.62 s for 19.5K / 73K). Muse Glimmer's prompts are 18.2K / 67.9K / 141K tokens of its own tokenizer. In-process, Qwen3.8-27B (`gdnfp4`,
`bench_decode.py`, the command in [Reproduce](models/qwen3.8-27b.md#reproduce)) prefills 73K / 194K tokens at 9,280 / 6,149 tok/s and decodes
after them at 87.1 / 76.9 tok/s without speculation. Qwen4-35B-A3B with 32 requests decoding at
once: [Qwen4 batched decode](models/qwen4-35b-a3b.md#batched-decode-through-32-workers).

The three decode runs of a prompt differ by up to 40% (the first one after the start is the slowest), but each run
gives the same rate again in another process. The serving images of v0.13.1 and v0.14.0, alternated twice, gave the
same rates within 1% (Qwen3.8-27B and Muse Glimmer). Muse Glimmer's lower JSON rate than on 2026-12-20 (591) is the
same on v0.13.1 today. Results: [results/](results/) `20261223-*-v0140.json`.

NemoChonk Nano (`nemochonk`) was measured on 2026-12-27, before v0.15.0, in WSL2 with 40 GB of RAM. It always reasons, so
its rows include the reasoning and do not compare with the others' one by one:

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
- **More than eight concurrent requests** with Qwen3.8-27B need kernel changes (the batched GEMMs handle up to 64 rows: 8 requests of
  up to 8 tokens).
- Only the RTX 5090 is supported.
