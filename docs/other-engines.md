# Other engines

Qwen3.8-27B on one RTX 5090 at 400 W in QJet ("this engine" below), measured on 2026-12-28 on `ac7333c` (after
v0.15.1), and in vLLM, SGLang and NInfer, measured on 2026-11-23 on the same PC with the same driver, their latest
releases of that day; newer releases of them were not measured. In short: 1.3–3.8x the others' single-request decode,
a 152K-token prompt answered in 22 s instead of 31–51 s, and a KV cache of 602K tokens against 169K–220K. With eight
concurrent requests QJet's total is level with NInfer's (2% more) and 1.4–1.5x vLLM's and SGLang's.

NemoChonk Nano is compared with Basalt on [its page](models/nemochonk-nano-95b-a7b.md#basalt-on-the-same-pc), and
Qwen4-35B-A3B's and the GGUF files' outputs with llama.cpp's on the models' pages.

## In short, by scenario

| On one RTX 5090 at 400 W | QJet (`ac7333c`) | NInfer (`ebdc67e`) | SGLang (v0.5.23) | vLLM (v0.34.0) |
| --- | ---: | ---: | ---: | ---: |
| Decode, one request: code / JSON / prose (tok/s) | **492 / 696 / 257** | 295 / 385 / 202 | 242 / 309 / 176 | 164 / 185 / 131 |
| Eight concurrent requests, total (tok/s) | **1,303–1,305** (1,310 with `SPEC=dflash2`) | 1,272–1,296 | 861–869 | 901–906 |
| Prefill of a 152K-token document: tok/s (time to first token) | **6,867** (22.1 s) | 4,853 (31.3 s) | 3,004 (50.6 s) | 3,154 (48.2 s) |
| Time to first token of an agent turn, per 1K tokens the turn adds | **0.12 s** | 0.13 s | 0.17 s | 0.22 s |
| Follow-up question on a 73K-token document | **0.12 s** | 1.55 s | 0.51 s | 0.43 s |

QJet runs `gdnfp4` with its default draft (DSpine); the numbers with `SPEC=dflash2` are below too.

In prefill, the deeper into the prompt, the wider the gap: every engine's time per prompt token grows in a straight line with
the position, and attention, the growing part, costs QJet 0.90 µs per 1K tokens of position against 1.42
(NInfer), 3.0 (vLLM) and 3.1 (SGLang). Between 73K and 152K tokens of a prompt QJet prefills 5,608 tok/s,
1.4–2.5x the others' 3,907 (NInfer `ebdc67e`), 2,346 (vLLM v0.34.0) and 2,239 (SGLang v0.5.23).

## Decode, concurrency and agents

The same scripts, GPU, driver (621.01) and 400 W limit, one engine at a time, each with its own serving setup (QJet on
2026-12-28, the others on 2026-11-23), with the sampling pinned for all of them
(`--extra-body '{"temperature":1.0,"top_p":0.95,"top_k":20,"presence_penalty":0}'`). Each engine runs its own
weights and KV cache type. SGLang needs different settings for different scenarios because one configuration cannot do
everything; the settings are listed below the table. The other engines' settings are working configurations for this
card, not the largest each could start.

| | This engine `ac7333c`, DSpine (default) | This engine `ac7333c`, DFlash2 | [NInfer](https://github.com/Neroued/ninfer) `ebdc67e` | [SGLang](https://github.com/sgl-project/sglang) v0.5.23 | [vLLM](https://github.com/vllm-project/vllm) v0.34.0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Context limit / KV cache, tokens | 262,144 / 601,856 | 262,144 / 605,504 | 131,072 / about 220,000 | 90,000 / 98,134 (fast), 196,608 / 214,219 (agent), 160,000 / 172,825 (parallel) | 160,000 / 169,491 |
| Decode, one request, code / JSON / prose (tok/s) | **492 / 696** / 257 | 390 / 509 / **266** | 295 / 385 / 202 | 242 / 309 / 176 (fast) | 164 / 185 / 131 |
| Concurrent, sum at C=1 (tok/s) | 284 | **302–303** | 243–244 | 183–198 (fast) | 131 |
| Concurrent, sum at C=4 | 856–868 | **886–887** | 792–799 | 443–446 (agent) | 558 |
| Concurrent, sum at C=8 | 1,303–1,305 | **1,310** | 1,272–1,296 | 861–869 (parallel) | 901–906 |
| Agent turn, time to first token, 1 / 4 sessions (p50) | 0.30 / **0.23 s** | **0.25** / 0.65 s | 0.27 / 0.56 s | 0.39 / 0.39 s (agent; 0.26 s for one session in fast) | 0.41 / 0.78 s |
| ... per 1K prompt tokens the turns add, 1 session | 0.12 s | **0.10 s** | 0.13 s | 0.17 s (agent; 0.19 s in fast) | 0.22 s |
| A second question on a 19.5K / 73K-token document, time to first token | **0.05 / 0.12 s** | **0.05 / 0.12 s** | 0.47 / 1.55 s | 0.23 / 0.51 s (agent) | 0.15 / 0.43 s |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/decode-dark.svg">
  <img alt="Decode speed of one request (code, JSON, prose) and the total of 1, 4 and 8 concurrent requests for this engine, NInfer, vLLM and SGLang" src="images/decode-light.svg">
</picture>

Decode is the median of three runs; the concurrent sums are two runs; prefill is below. The figure is drawn by `scripts/plot_decode.py` from the same files. The agent scenario's turns
differ between engines and runs: the model decides when to call tools, a turn adds between 0.7K and 3.8K tokens to the
prompt, and a turn that is only a tool call shows its first token when the call begins. So the median time to the first
token depends on the turns a run happened to have (QJet's one-session median was 0.21 s in the runs of v0.7.0, with
fewer tool calls, and a turn that added 2.0K tokens took 0.21 s both then and now). The row below it divides the sum
of the later turns' times by the sum of the tokens they added. With four sessions the median also depends on which
turns meet.

With four and eight requests QJet's sums are 3–5% below those published here for v0.7.0, at the same time per step: since
v0.11.0 a seed gives the same tokens whatever the draft and the batch, which accepts 4–7% fewer tokens per step on this
reasoning prompt ([decisions.md](decisions.md#sampling)). The benchmark's requests carry seeds; without them QJet's sums
are 4–8% higher (1,384 with DFlash2 and eight requests), since it then uses rejection sampling. The single request at C=1 is one text, so its rate also moves with the text.

## Prefill and each engine's settings

A long document that is not in any cache (`scripts/bench_agentic.py --scenarios longctx --longctx-tokens
32000,120000,250000`, seeds 0 and 1, two different documents), through the server. The first three rows are the usual
measure: prompt tokens divided by the time to the first token, an average over the whole prompt. Because attention
grows with the position, the speed at a given depth is lower; the second set of rows gives the speed between two
lengths, (difference in tokens) / (difference in time), the mean of the two seeds.

| Prompt tokens | This engine `ac7333c`, DSpine | This engine `ac7333c`, DFlash2 | NInfer `ebdc67e` | SGLang v0.5.23 | vLLM v0.34.0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19.5K, average tok/s (time to first token) | **11,569–11,625** (1.68 s) | 11,514–11,570 (1.69 s) | 8,717–9,661 (2.02–2.24 s) | 7,725–7,764 (2.52 s) | 8,499–8,523 (2.29 s) |
| 73K | **9,054–9,096** (8.02–8.06 s) | 9,006–9,039 (8.07–8.10 s) | 6,202–7,000 (10.42–11.76 s) | 4,763–4,777 (15.26–15.32 s) | 5,025–5,042 (14.46–14.52 s) |
| 152K | **6,850–6,883** (22.1–22.2 s) | 6,814–6,848 (22.2–22.3 s) | 4,786–4,921 (30.9–31.8 s) | 2,994–3,014 (50.4–50.8 s) | 3,150–3,158 (48.1–48.2 s) |
| 0 → 19.5K, tok/s in the interval | **11,594** | 11,542 | 9,189 | 7,744 | 8,511 |
| 19.5K → 73K | **8,408** | 8,357 | 5,986 | 4,184 | 4,381 |
| 73K → 152K | **5,608** | 5,580 | 3,907 | 2,239 | 2,346 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/prefill-depth-dark.svg">
  <img alt="Prefill speed against the position in the prompt for this engine, NInfer, vLLM and SGLang" src="images/prefill-depth-light.svg">
</picture>

The time per prompt token grows in a straight line with the position in every engine. Fitting it as a + b ×
position (from the three intervals above, at their middle positions; `scripts/plot_prefill_depth.py` draws the
figure) separates the part that does not depend on the depth, mostly the GEMMs, from attention, which grows with it:

| | This engine `ac7333c`, DSpine | NInfer `ebdc67e` | vLLM v0.34.0 | SGLang v0.5.23 |
| --- | ---: | ---: | ---: | ---: |
| a: per token at any depth (µs) | **77.5** | 97.5 | 88.7 | 97.7 |
| b: added per 1K tokens of position (µs) | **0.90** | 1.42 | 3.00 | 3.10 |
| 73K → 152K against 0 → 19.5K | **48%** | 43% | 28% | 29% |

So this engine is 1.3–1.5x faster than the others over the first 19.5K tokens, where the a term weighs most, and
1.4–2.5x between 73K and 152K, where attention (the b term) dominates.

The settings are those in the table below, except NInfer, which ran with one request and a 196,608-token context
for these runs (the 152K prompt does not fit its 131,072-token setting; with that setting 19.5K and 73K took 2.11–2.12
and 10.87–10.90 s). The time to the first token includes HTTP, tokenization, the draft model's pass over the prompt
and the first decode step.

| Engine | Version | Weights | KV cache | Speculative decoding | Settings |
| --- | --- | --- | --- | --- | --- |
| This engine | [`ac7333c`](https://github.com/mkyt/qjet/commit/ac7333c) (2026-12-28, after v0.15.1) | `gdnfp4` | NVFP4 | DSpine, 16-token blocks (adaptive verify rows) / DFlash2, 8-token blocks | defaults (`MAX_SEQS=8`) |
| [NInfer](https://github.com/Neroued/ninfer) | [`ebdc67e`](https://github.com/Neroued/ninfer/commit/ebdc67e5) (2026-11-16), built on this repository's `dev` image (CUDA 13.3) | `neroued/Qwen3.8-27B-nvfp4-NInfer` | FP8 | DFlash2, 7 draft tokens, `--proposal-head optimized` | `--max-context 131072 --max-concurrency 8` (prefill: `--max-context 196608 --max-concurrency 1`) |
| [SGLang](https://github.com/sgl-project/sglang) | [v0.5.23](https://github.com/sgl-project/sglang/releases/tag/v0.5.23) with two unmerged patches: embedding in host memory ([#37826](https://github.com/sgl-project/sglang/pull/37826), backported) and MTP weight sharing ([#37155](https://github.com/sgl-project/sglang/pull/37155)) | `nvidia/Qwen3.8-27B-NVFP4` | FP8 | fast: DFlash2 (one request at a time); agent / parallel: the checkpoint's MTP head, 5 steps | fast: 90K, 1 request (decode, C=1, one agent session); agent: 196K, 4 requests (C=4, agent, documents, prefill); parallel: 160K, 8 requests (C=8) |
| [vLLM](https://github.com/vllm-project/vllm) | [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) | `nvidia/Qwen3.8-27B-NVFP4` | FP8 | MTP, 3 tokens | 160K, 8 requests, a fixed 6.5 GiB KV cache |

The JSON files are in [results/](results/): this engine `20261228-*-{dspine,dflash2}-ac7333c-*.json`, NInfer
`20261123-*-ninfer-ebdc67e-*.json`, SGLang `20261123-*-sglang-0523-*.json`, vLLM `20261123-*-vllm-0340-*.json`. Notes:

- NInfer prints its KV cache as an estimate at startup (KV and recurrent state share one pool). It sizes its memory
  from what `cudaMemGetInfo` reports free; under WSL2 that left 7.7 GiB for KV and state with this setting, and it keeps a
  further 9.5 GiB of pinned host memory for its context cache.
- SGLang's DFlash2 mode spends about 5 GB on the draft model and per-request verification states, so it serves one
  request at a time with a 90K context.
- `gdnfp4` also runs on vLLM (`scripts/export_gdnfp4.py` writes a checkpoint it reads); the measurements above use
  NVIDIA's checkpoint, which is what vLLM and SGLang serve by default.
