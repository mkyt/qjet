# Decisions

Why the engine is built the way it is: each choice with the measurement behind it, and the options that were tried
and dropped. [architecture.md](architecture.md) describes the result.

Task IDs such as `P6-10` appear in code comments; each one has an entry below. The first number is the phase of
development:

| Phase | Work |
| --- | --- |
| 0 | Measurements of the GPU (bandwidth, MMA peaks, PCIe, the WSL2 memory limit), the reference model, golden recordings |
| 1 | A working engine: loader, memory plan, straightforward kernels, decode and prefill without speculation |
| 2 | Decode speed: skinny GEMMs, fused kernels, CUDA graphs and PDL |
| 3 | Speculative decoding with DFlash2 (DSpine, the default since, came later) |
| 4 | Memory: prefix cache, NVFP4 KV cache, vision tower |
| 5 | Prefill speed |
| 6 | Serving: API server, scheduler, several requests at once |
| 7 | Eight concurrent requests |
| Q | Weights with more NVFP4 layers (`gdnfp4`) |
| U | Muse Glimmer 1.5 30B |
| N | NemoChonk Nano 95B A7B |
| C | Settings and profiles, switching models |

Unless noted, numbers are at a 400 W power limit with the configuration of the time; [benchmarks.md](benchmarks.md)
has the current ones. "Bit-identical" means the outputs were compared bit for bit, not within a tolerance.

Contents: [Foundations](#foundations) · [Quality gates](#quality-gates) · [Decode](#decode) · [Speculative decoding](#speculative-decoding) ·
[Prefix cache and KV pages](#prefix-cache-and-kv-pages) · [KV cache precision](#kv-cache-precision) ·
[Prefill](#prefill) · [Vision](#vision) · [Weights](#weights) · [Serving and concurrency](#serving-and-concurrency) ·
[Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) · [NemoChonk Nano 95B A7B](#nemochonk-nano-95b-a7b) ·
[Switching models by request](#switching-models-by-request) · [Settings](#settings) · [Not done](#not-done)

## Foundations

- **A new engine rather than patches to vLLM or SGLang.** The gains come from things a general engine cannot do
  for one model: one memory plan with separate pools, GDN state handling specific to speculative decoding,
  kernels shaped for this model's matrices on this GPU. Patching would have meant following those engines'
  abstractions (paged state, a common page size, profiling-based memory sizing) that cost the VRAM this project
  wanted back.
- **No PyTorch in the engine** ([architecture §3](architecture.md#3-processes)): a small CUDA context, no caching
  allocator, a memory plan that is the same at every start.
- **Straightforward kernels first** (Phase 1). Attention and GDN were written from scratch instead of ported from
  FlashInfer / FLA, which assume Python and Triton. Prefill GEMMs use CUTLASS's SM120 kernels from the start.
- **Correctness by noise floor, logic by bit identity.** W4A4 logits differ between any two implementations
  ([architecture §13](architecture.md#13-correctness)), so the engine is judged by being as close to the reference
  as the reference is to itself with another KV cache type (mean KL <= 0.05, top-1 >= 88%, KL > 0.5 at <= 1% of
  positions). Everything that should not change the numbers (speculation, batching, the prefix cache, parking) is
  built to be bit-identical, so that it can be tested exactly.
- **400 W.** All targets and measurements are at a 400 W power limit, below the card's 575 W default; the engine
  and the scripts never change power settings.

## Quality gates

Options that change the numerics (weights, KV cache type, attention precision) become defaults only after these
tests, run through the server against the configuration they would replace. Speed is never traded for a failed
gate without an explicit decision, recorded below with its numbers.

- **Golden** (`reference/golden.py`): KL to the BF16 original's next-token distributions over 35,328 positions must
  not get much worse.
- **Needle retrieval** (`scripts/needle_test.py`): 16 facts at 190K tokens all found; at 256K (four seeds, 64 facts) within a fact or two of the configuration it replaces.
- **GSM8K** (`scripts/quality_gsm8k.py`, 300 fixed questions, greedy, thinking off): within 1 point.
- **Tool calls** (`scripts/quality_tools.py`, BFCL v3 non-live AST, 1,000 questions): no fewer right, with the
  parallel categories looked at separately, since that is where quantization showed first. Differences of a few
  questions are within the run-to-run spread at temperature 0.7, so close calls get several seeds and a rank test.
- **Japanese** (`scripts/quality_ja.py`): reading comprehension (JSQuAD, 150), translation both ways (FLORES-200,
  100 each) and summarization (XL-Sum, 60), greedy, scored against references (exact match / character F1, chrF,
  character ROUGE-L) and by an LLM judge from another model family (Gemma 4 26B-A4B: correct / wrong for reading,
  1 to 5 for the others). A configuration fails if any task's judge score drops by 3 or more points (on 0 to 100)
  with a 95% bootstrap interval that excludes 0. The threshold comes from measurement: two configurations that
  should be equivalent differed by at most 2.3 points, while sampling at temperature 1.0 instead of greedy dropped
  translation and summaries by 4 to 9 points. The reference metrics move less than the judge and are shown
  alongside.
- **Reasoning loops** (for weights): thinking responses at low effort and temperature 0.6 must not loop more often.

## Decode

- **Skinny GEMMs for decode, CUTLASS for prefill** (Phase 2). CUTLASS's 128 x 128 tiles reached 0.08 to 0.9 TB/s
  at one row; the skinny GEMM (`mma.sync`, weights as A, a 16-byte cp.async ring per warp with `ldmatrix`) reaches
  1.3 to 1.67 TB/s. Plain 4-byte loads reached only 0.4 to 0.74 TB/s. 8 warps x 3 stages (2 CTAs per SM) was the
  best configuration; split-K is the smallest count above 2 x 170 CTAs.
- **CUDA graphs with PDL, trigger first.** One decode step went from 33.5 ms (eager) to 11.9 ms: the graph removed
  1.5 ms of launch overhead, PDL with an L2 prefetch of the next weights about 0.7 ms. Each kernel triggers its
  dependents at its start and then waits; triggering after the wait kept a GEMM from starting until the small
  kernel between two GEMMs ran. Loads that do not depend on the previous kernel (weights, states, positions) are
  issued before the wait: the memory queues are so full during decode that a dependent round trip takes several
  microseconds (-0.1 ms for GDN and norms, -0.2 ms for attention).
- **Tried and dropped** (same-process A/B, differences within +-0.1 ms count as none): split-K reduction through
  thread-block clusters (+0.13 to 0.5 ms), delaying the GDN state write to the next step (the next GEMM slows by
  the same amount), computing RMSNorm / SiLU inside the next GEMM's loop (+0.13 to 0.25 ms), L2 prefetch of the
  NVFP4 scales, continuous L2 prefetch, other prefetch depths and wave counts, spinning on the sample result
  instead of synchronizing.
- **Fused projections only where the row count allows.** Fusing `gate | up`, `qkv | z` and `q | k | v` saves
  launches, but changes the GEMM shape and therefore the split-K partition. Decode and verify (up to 8 rows per
  request) use the fused shapes so that a verify row equals a decode row.
- **P4-13: decode attention with producer warps.** Before, one CTA ran wait, convert, compute per chunk in series
  (about 1.8 us per chunk), and one warp used only one SM sub-partition's tensor core. Producer warps now copy and
  convert (FP8 / NVFP4 to BF16 / F16) while compute warps run the MMAs, and one token is computed by 4 warps.
  One 131K layer (with the combine): NVFP4 KV 169 -> 107 us (the read alone takes 97), FP8 178 -> 168 us. Decode
  at 131K: 69.1 -> 74.5 tok/s with NVFP4 KV. Bit-identical to before.
- **P4-14: fewer MMAs in the verify attention.** The 48 (token, head) columns of an 8-token verify are packed into
  6 n8 tiles (tiles 0 to 3 one warp each, the rest in groups of 4 warps), instead of one tile per token with 6 of
  8 columns used: 512 -> 384 MMAs per chunk. One verify layer at 32K: FP8 KV 57.8 -> 50.3 us, NVFP4 67.2 ->
  55.0 us. Bit-identical. The group's tile count must be a compile-time constant (a runtime value cost 5 us at
  32K for one token).
- **P7-7: FP8 MMAs in the verify attention with the NVFP4 KV cache.** The BF16 / F16 MMA (253 TFLOPS with FP32
  accumulation) made the 8-token verify MMA-bound. Block-scaled FP8 (`mxf8f6f4`, 1,007 TFLOPS) with Q per-row
  scaled, P in E4M3 and NVFP4 keys rounded to E4M3 (the prefill's mode-2 numerics): one 131K verify layer
  200 -> 130 us, the speculative step at 131K 17.34 -> 15.97 ms (-7.9%), eight requests of 32K each -8%. Plain
  decode +0.2 to 1.4%. Golden on the decode path against the BF16 original: KL 0.0344 -> 0.0359; needle retrieval
  at 256K 56 -> 57 of 64. With the FP8 KV cache the verify is already near its read time and gains 0 to 2%, so it
  is not the default there (`QJET_ATTN_TC_F8=1`). Rows of one token stay bit-identical across 1 to 8 tokens.
- **P3-36: the 16-row verify attention (DSpine).** A verify of 11 to 16 rows needs 5 or 6 compute warps of 16 rows.
  With 4 producer warps that instance was capped at 168 registers (3 warps per SMSP) and spilled; with 2 producer
  warps it keeps 255 registers: one NVFP4 layer at 32K keys, 16 rows, 93.9 -> 50.2 us (8 rows: 44.4 us), DSpine's
  step on code at 32K 15.02 -> 14.50 ms with the same tokens. The FP8 MMAs are now also the default with the FP8 KV
  cache: the BF16 / F16 kernel took a 16-row verify as two launches of 8 rows (106 vs 63 us per layer at 32K), while
  1 and 8 rows are as fast or faster (golden on the decode path unchanged: KL 0.0336 -> 0.0332, P7-7).
  The adaptive verify width now switches at a step that does not depend on the scheduling (a step launched ahead or
  dropped by a parked sequence), so a sequence takes the same steps alone or interleaved with others.
- **P5-11 for decode: not adopted.** The block-scaled FP8 MMA is twice as fast for prefill, but decode is
  bandwidth-bound and gained nothing, so the skinny GEMMs kept the plain FP8 MMA.

## Speculative decoding

- **DSpine as the default draft, with an adaptive verify width** (2026-11). DSpine (the DFlash backbone with a code bridge
  after every layer, blocks of 16) accepts far more tokens on code and JSON (JSON 10.4 against 6.5 tokens per step with
  the default sampling), but a 16-row verify costs about 1.5 ms more per step than 8 rows here (12.5 ms), so on prose
  and Japanese prose it lost to DFlash2 (0.88 and 0.99 times). Switching a request between 16 and 8 rows from the
  moving average of its tokens per step fixed that: against DFlash2, code 1.19, JSON 1.46, ja-code 1.22, Japanese
  1.06 and prose 1.00 times (one request, sampled), after two fixes in the draft: its table kernel decoded FP4 through
  a table in local memory (270 -> 37 us), and the candidates' sender projections now come from a table built at load
  for the draft vocabulary (256 MB) instead of codebook rows read over PCIe. Batched steps of several
  requests draft 8 rows each; there DSpine accepts fewer tokens than DFlash2, and through the server the sum of
  four and eight concurrent sampled requests was 0.96 and 0.94 times DFlash2's (one request 1.15 times; 2026-11-13). DSpine stays the default because one request at a time is
  the common case (a coding agent), and `SPEC=dflash2` remains for servers that mostly batch. Since then (2026-11-14,
  P3-38) each request of a batched step verifies 4, 8, 12 or 16 rows of its own. A step costs by its total rows in
  steps of 16 (not per row), so the rule searches moves of one lane at a time against a model of that cost, every 8
  steps, with a 1% hysteresis: deciding at every step changed the split nearly every step, and each change updates
  the CUDA graph (1.2 ms). Each lane keeps its measured tokens per width it ran, averaged at 1/32: a first version
  extrapolated every width from the current one and averaged at the single request's 1/8, and four sampled
  reasoning requests lost 5% (reasoning gains almost nothing from wider blocks, and lanes of one kind looked
  different by chance); now -1.7% (in-process). Against 8 rows each, greedy (the same output, so the comparison
  pairs): mixed prompts +9.1% / +4.3% at 4 / 8 requests, four code requests +20.6%, eight Japanese +4.4%. Through the
  server on reasoning ([benchmarks.md](models/qwen3.8-27b.md#concurrent-requests)) four and eight requests are as fast as with
  v0.5.0 (899-901 and 1,313-1,314 tok/s), and DFlash2 is still 3% and 6% faster there. The width depends only on past steps, so the output distribution
  is unchanged (greedy output is identical to plain decoding; a chi-square test of the sampled tokens passes). Since
  2026-11-23 (P3-39) a lane may also verify only a prefix of its draft, chosen per step from the draft's own tables
  (`Q27_SPEC_CUT`). The choice must not depend on the drafted tokens: an argmax over the drawn path's confidence (as
  in a step-cost-aware policy we compared) biased the output distribution in an exact enumeration once the cost has
  steps, while any function of the table (here the expected tokens, marginalized over the draws) keeps it, even
  chosen jointly over the lanes. A single request does not use it: cutting 16 rows to 8 saves about 1 ms (7%) and
  the host's decision costs 0.2 ms and the step could no longer be launched ahead. In-process against the rule alone, four / eight requests:
  sampled +2.0% / +3.2%, greedy +5.6% / +5.6%; four requests at a 16K context: sampled +2.3%, greedy +1.7%. The split
  changes in most cut steps, so the kernels read it from device memory instead of their arguments
  (`Q27_BATCH_DEV_ROWS`): re-capturing and updating the graph cost 0.55 ms per new split, and with it gone four /
  eight requests are another +0.5-2.0% faster (in-process, identical outputs). The
  table of candidates is computed exactly for the 15 x 16 x 16 (position, sender, candidate) triples instead of
  DSpine's reference tables over the whole vocabulary (0.76 GB), and the 0.5 GB codebook stays in host memory.
  At a 32K context (greedy, the same output for both drafts) DSpine stays ahead on code and JSON (1.21 and 1.28 times)
  and Japanese (1.14), but prose is 0.93 times (DSpine accepts fewer prose tokens there: 3.07 against 3.26) and four
  concurrent requests 0.97 to 0.99 times. Of a 16-row verify's extra 0.6 ms, the skinny GEMMs (+0.3) and the GDN
  recurrence, sequential per token, take most; no split-K setting or batching of the GDN preparation helped.
  DSpine was trained with an 8,192-token window; served with 2,048 it accepts as many tokens at 32K with 0.2-0.3 ms
  shorter steps and a 40 MiB context ring per request instead of 160, so 2,048 is the default (`Q27_DRAFT_WINDOW`).
- **DFlash2 with an 8-row chain** (Phase 3). The chain verify was built first, with every verify row
  bit-identical to the decode of the same token, so greedy speculative decoding must reproduce plain decoding
  exactly (a strict test). Short-context decode came out 1.36 to 1.62 times SGLang's DFlash2 on the same GPU.
- **One split-K for every row count** (2026-11, v0.6.2, issue #9). From 2026-10-05 the skinny GEMMs split K more
  finely for one row (plain decode) than for verify and batched rows, and the strict test above kept passing only
  because it set `QJET_SKINNY_EXACT=1`. With the default settings the different summation order flipped FP4
  roundings of the activations, and greedy output of `SPEC=none` and of a drafter parted within 5 to 82 tokens
  (NVIDIA's weights, NVFP4 KV, DSpine): both were exact samples of slightly different logits, but "lossless" did
  not hold against plain decoding. Making every M use the split that a single row now shares with the wider calls
  costs the verify and batched steps nothing (13.26 ms per greedy DSpine step either way; using the one-row
  split for every M instead made eight batched requests 4.6% slower), and costs plain decode about 1% (11.50 to
  11.62 ms per step). Resuming after the last generated token (one row) now also matches a run that computed
  that token among the verify rows.
- **GDN verify writes no state; the next step replays the accepted tokens** (Phase 3). Engines that keep one state
  per verified position need 8 state copies per request with DFlash2 (0.9 GiB per request; at most 5 concurrent
  requests in one measurement). Replay needs one state per request and no separate commit pass. A race was found
  on the way: the replay's convolution-state write-back must wait until all blocks have read the old state.
- **Draft in NVFP4.** Greedy acceptance was the same for BF16, FP8 and NVFP4 draft weights (code 4.72, prose 3.81;
  JSON 7.08 for NVFP4 against 6.89), and the step took 16.2 / 15.1 / 14.7 ms.
- **Draft vocabulary of 128K tokens.** 64K lowered acceptance on JSON; 96K was 0.05 ms faster than 128K but missed
  more tokens. The vocabulary is counted from the model's own outputs in Japanese, English and code: a
  vocabulary built from English, Danish and code covered 6% of Chinese output in another project and collapsed
  acceptance.
- **Tree verification: not the default.** Two or four paths (merged into a trie, each node accepting the child that
  drafted the target's own draw)
  accept 4 to 23% more tokens per step but the step grows from 14.1 to 15.7 (2 paths) and about 20 ms (4 paths):
  with sampling, 2 paths were +4% on code, +6% on prose and -4% on JSON, about break-even. Kept as
  `Q27_SPEC_PATHS`.
- **P3-40: best-first verify trees (`Q27_SPEC_TREE`), the default with DSpine.** The trie above copies whole low-probability walks. A best-first tree
  adds one node at a time, the drafted continuation of highest path probability over the draft's 16 x 16 candidate
  tables, so 16 rows hold the likely branches near the root and the argmax chain deeper. Offline, on recorded steps
  (the target's tokens do not depend on the draft, so any tree can be scored on them), 16 tree rows accepted 1.15
  times DFlash2's 8-row chain and 1.25 to 1.28 times DSpine's 8-row chain. Two pieces make it cheap: the GDN
  recurrence runs the nodes depth first with the largest child last, so at most 3 states are kept in registers for
  16 nodes; and the attention runs on the tensor-core (FP8 MMA) kernel with a bit mask of each row's path, instead of
  the CUDA-core tree kernel, whose cost grows with the context (at 1K tokens, 1.27 against 0.41 ms per verify). The
  tree's step is then 1 to 2% longer than a 16-row chain. Measured with DSpine (gdnfp4, NVFP4 KV, 400 W): +8.6% /
  +8.1% tokens/s (greedy / temperature 1) against the adaptive chain over six prompts, +7.6% / +12% at a 16K context;
  12 rows lose on structured output (too shallow). A tree's rows are not bit-identical to decode rows (the keys of
  its path sit at other positions in the attention's chunks), so speculative greedy output no longer equals plain
  greedy output token for token; the distribution is unchanged (the accept step takes the target's own draws). The
  default takes the speed: other engines do not promise bit-identical output across drafts, batches or speculative
  decoding either, and the same settings, seed and concurrency still give the same tokens. The `deterministic`
  setting (`Q27_DETERMINISTIC=1`) keeps chains for those who need every request bit-identical to plain decoding.
- **Lookup drafting: not the default.** On a prompt that rewrites a file, DFlash2 alone already accepted 7.91 of 8
  (it sees the context through the target's hidden states); on JSON, lookup followed repeated keys and lowered
  acceptance from 6.24 to about 6.0. Kept as `Q27_LOOKUP`.
- **P3-41: lookup extension after the draft, not instead of it (default).** When the output copies the context, the draft is
  accepted to its end (DSpine 15.7 of 16 tokens per step on a file rewrite), so the step's length is the limit. The
  continuation of the latest earlier occurrence of the tokens that end the draft's deepest path is appended below it,
  up to 16 rows (`Q27_SPEC_EXTEND`), and the step accepts up to 32 tokens; nothing competes with the draft, so the
  JSON problem above does not arise. It runs only while it pays: it starts on a match of 8 tokens once a step reached
  the end of the draft, and backs off after an extended step that took too few tokens; other steps keep their rows
  (a chain stays a chain unless this or the previous step was extended). Rows past 16 run the tree attention in two
  tensor-core launches. Measured (gdnfp4, NVFP4 KV, 400 W): a file rewrite x1.40 (DSpine) / x2.23 (DFlash2), x1.36 /
  x2.1 after 17K tokens of context; the other prompts within 1%. Like the tree, an extended step is not bit-identical
  to plain decoding, so `deterministic` turns it off.
  Qwen4-35B-A3B has it too (`QWEN4_SPEC_EXTEND`, default 24): its verify is a chain, so the continuation simply
  goes on after the DFlash 2 drafts, at most 32 rows in all, and the host looks it up (the steps there are launched
  after the previous one is read, so the rule needs no lag). A verify of 17 to 32 rows takes the batched steps'
  per-row kernels (gemv linears, the experts' vector path, split attention), so every row is still a decode step's
  arithmetic and the tokens are the same. Its MoE makes rows dearer (8 to 16 rows: +1.4 ms on 6.4), so an extended
  step starts at 8 continuation rows and doubles them only after a step that accepted all of them. A file rewrite
  x1.58 / x1.47 greedy / t=0.6 (7.4 -> 17.1 tokens per step; at most 16 rows in all it was x1.26), the other
  prompts within -1..+3%, the same tokens.
  With a depth chosen by the draft's probabilities the rows past the drafts are chosen the same way now, and only where the
  looked-up tokens agree with all 7 drafts: the first rule lost 2 to 3% on JSON, whose records share prefixes but not values.
  Copying a file x1.28 against that rule, an edit x1.14, JSON +1.3%.
- **Trees for Qwen4-35B-A3B: not built.** From the drafts recorded at every position of nine texts, a best-first tree of up to
  8 rows would accept 0.1 to 0.2 tokens more a step: prose +4%, code and JSON 0, +1.5% on average with a tree's rows as cheap as
  a chain's, and nothing if it makes a step 0.1 ms longer. Its GDN layers would need a state per branch.
- **PM-87: the verify rows of a batched step go where they are likeliest to be accepted.** The depths of Qwen4-35B-A3B's batched
  steps were fixed by the number of requests (7 drafts each up to 3 requests, 3 from 5 on). Now every request drafts 7, and
  the step verifies the drafts with the highest probability of being reached, over all requests, as many as give the most
  tokens per expected time. The host waits for the drafts, 0.15 ms: 6 to 9% more tokens/s with 2 to 16 requests, and
  the same tokens. Row counts are rounded to 2 or 4, so that a few dozen graphs cover all steps.
  - With several requests the GPU runs at its 400 W, 500 MHz below its highest clock: work that disappears makes a step
    shorter, idle time that disappears mostly lowers the clock. Joining the experts' two products into one kernel, with a
    counter per tile instead of a wait between them, changed nothing for that reason. Not kept.
  - So the second stage took work away: the attentions of the model and of the drafter read K and V once for all rows of a
    request (their share of an 8-request step 0.76 -> 0.30 ms and 0.35 -> 0.12), the head is screened with up to 64 rows, and the
    router and the shared expert moved from CUDA cores to tensor cores. The last one gained by the blocks it no longer
    has: the routing kernel stood 10 us a layer behind the shared expert's blocks waiting for a place on an SM. With 8
    requests a step of 36 rows went from 11.6 to 10.0 ms, with 2 from 6.6 to 5.9.
- **No MTP head.** In SGLang on the same GPU, MTP beat DFlash2 only on Japanese prose (+17%).
- **The draft's sampling temperature stays 1.0.** Drawing the draft's walk at 0.7, 0.4 or argmax did not raise
  acceptance beyond noise (argmax lowered it).
- **P3-25: the next step is queued before the host reads the current one.** -0.07 ms per step; a discarded step
  costs at most one step.
- **Steps stop at EOS and `max_tokens`**, so the end of a generation is exactly the start of the next turn's
  prompt, which the prefix cache needs. The output distribution is unchanged.
- **Acceptance is measured with the default sampling.** Greedy acceptance is higher than what users get, and
  random-token benchmarks say nothing about speculative decoding. Sampled acceptance varies by +-5% between runs,
  so configurations are compared by step time and greedy acceptance on the same outputs.

## Sampling

- **Sampled tokens are keyed by the seed and the position** (2026-12). Until then a speculative step drew its random
  numbers from a step counter and accepted drafts by rejection sampling: exact in distribution, but which tokens a
  seed gave depended on how many drafts each step verified, so plain and speculative decoding, two drafters, or a
  request alone and in a batch (whose draft depth adapts to the batch) gave different texts for one seed. Now the token
  at position i is argmax over the row's candidates of p / E, with E ~ Exp(1) from a hash of (seed, i, token id) (the
  exponential race, equivalent to the Gumbel-max trick), and a draft token is accepted when it equals that draw. The
  draws no longer depend on the drafts, so a seed gives the same tokens with any drafter, depth, batch and
  preemption, and still exactly the target's distribution. (Since the best-first trees, this holds with chains, the
  `deterministic` setting: a tree's rows round differently from decode rows, see "Best-first verify trees".) The server derives the 63-bit key from the request's
  `seed` (a random one without).
- **Cost of the keyed draws: 2 to 7% of the accepted tokens.** Rejection sampling accepts a sampled draft token x with
  probability min(1, p(x) / q(x)), the most any rule can; a fixed target draw accepts an independently drawn draft
  only with probability p(x). The 27B's DSpine and DFlash2 walks draw their first path with the target's key over the
  drafter's own candidates, so the two draws agree whenever the distributions do. On short prompts the difference was
  within the noise (DSpine, 30 runs of 512 tokens per prompt: 4.85 tokens per step against 4.93). On the reasoning
  prompt of `scripts/bench_concurrent.py` (eight requests of 4,096 tokens) it is not: 4 to 7% fewer tokens per step in
  every set of seeds, at the same step time. Qwen4's drafts are greedy, where both rules accept with probability p(x):
  its speed did not change.
- **Requests without a seed use rejection sampling** (Qwen3.8-27B, 2026-12-28). They have nothing to reproduce, so bit
  63 of their key switches the accept step: a draft token drawn from q is accepted with probability min(1, p(x) /
  q(x)), else the token comes from max(p - q, 0). The same distribution (chi-square tests of the first three tokens,
  1,000 runs per prompt, with DFlash2, with DSpine and with penalties and min-p), more accepted drafts. Reasoning
  prompt, keyed against seedless, tok/s in sum: eight requests 1,306 against 1,384 with DFlash2 and 1,293 against
  1,359 with DSpine, four requests 879 against 916 and 846 against 911 (sets of 3 or 4 runs). This was left out when the
  keyed draws came (2026-12), since the short prompts did not show it. It covers the chains of batched steps and of DFlash2; best-first trees (DSpine, one
  request) and lookup extensions choose their nodes instead of drawing them, so they follow the target's draw as
  before, and `deterministic` keys every request. Qwen4's DFlash 2 drafts are not sampled with the target's key:
  acceptance moved by 0 to +1.2%, since even greedy requests accept only 2.35 tokens per step there.
- **Trees need `QJET_ATTN_TC=0` for identical tokens.** Tree verification runs its attention on CUDA cores, decode on
  tensor cores; the logits differ in the last bits and now and then a draw too (the same as greedy).

## Prefix cache and KV pages

- **P4-3: one KV page pool with a free list and reference counts.** Pages of 64 tokens; page 0 is a scratch page
  for unallocated entries; the device page table is updated from a host copy only as far as needed (8 pages
  ahead). `MAX_TOKENS` limits one sequence; the pool is everything the budget leaves.
- **Checkpoints instead of a radix tree** (Phase 4). GDN can resume only from a saved state, and KV pages after
  the last checkpoint are recomputed anyway on resume, so pages need only be owned (reference-counted) by
  checkpoints. A linear scan over a few dozen checkpoints replaces the tree.
- **Checkpoints in host memory only.** Restoring from pinned host memory takes 4 to 6 ms, small next to any
  prefill, so there is no GPU tier: the VRAM goes to the KV pool.
- **P6-30: on disk only when the engine stops.** The host copy makes a disk tier pointless while the engine runs, so the
  file serves restarts and idle unloads, where a 150K-token conversation otherwise costs 11 to 22 s of prefill. Writing it
  during the run as well would survive a crash, at gigabytes of SSD writes per conversation. Entries are read when a
  prompt needs them rather than at the start: reading the whole file would delay every start for conversations that may
  never go on. Off by default, because the prompts' text ends up on the disk.
- **States kept in FP32.** A BF16 state halves the checkpoint (and SGLang measured no quality loss), but FP32 keeps
  a resumed request bit-identical to an uncached one, which makes the cache testable exactly.
  Qwen4 can keep them in 16 bits since [PR #39](https://github.com/mkyt/qjet/pull/39) (`QWEN4_SSM_DTYPE`): the state is
  rounded after every token, so resumed requests stay identical there too. It is as fast as FP32, and the NLL on 74K tokens
  moves by +0.0002 (FP16) and +0.0019 (BF16), both within the noise. FP32 stays the default: the gain is memory, for more
  checkpoints or for 32 requests, which few need.
- **P4-6: where checkpoints are taken.** Prefill chunks are cut at the checkpoint positions the caller gives
  (message boundaries, the end of the last generation) and every 8K tokens, keeping the last four interval
  checkpoints and skipping one within 64 tokens of another. The draft's context ring is filled with the 2,048
  tokens before each checkpoint. `scripts/prefix_cache_test.py` checks 22 cases (plain and speculative, resuming
  from the end of a generation, a shared prefix or an interval checkpoint, EOS and `max_tokens`) against the same
  computation without the cache: greedy outputs identical.
- **The hit rate is measured on reusable tokens.** An agent benchmark adds new tool output every turn, so even a
  perfect cache hits only about 85% of all prompt tokens; the target (95% of reusable tokens) is met with 98 to
  100%.
- **P7-13: parking areas are KV pages while unused.** Before, the `MAX_SEQS - 1` parking areas (189.6 MiB each)
  were a separate pool: with `MAX_SEQS=8` they took 1.30 GiB (75,712 NVFP4 tokens) even with one request running,
  and `MAX_TOKENS` had to be lowered on NVIDIA's weights with the FP8 KV cache. Three layouts were compared:
  - spreading each area over the 32 per-layer KV arrays: the kernels need contiguous runs of 3 to 4 MiB, so the
    area grows to 224 MiB (+18%), or the GDN kernels need split pointers;
  - **making the KV pool page-major** (chosen): a run of pages is contiguous, so an area is just N pages at the
    top of the pool with no waste and no kernel change beyond the page table's values;
  - shrinking the state (BF16): independent of the above and a quality question.

  One page per block (pure page-major) made decode at 131K 1.5% slower (one layer's K scattered at 1.125 MiB
  strides touches about 2,000 large pages per layer); blocks of G pages (G = 57 for NVFP4, a slice of at least
  2 MiB) are as fast as the old layout. Parking evacuates the area's pages (one 2D copy per page, references
  rewritten in running and parked sequences and checkpoints), evicts checkpoints if needed, and otherwise raises
  `KvFull` with nothing changed. KV pool with the defaults: 533,376 -> 605,504 tokens, and `MAX_SEQS=8` keeps the
  full 262K context. Bit-identical to before, also with `Q27_PAGES_HIGH=1`, which forces a move on every park.
  A bug found on the way: `seq_park` did not reset the running buffers, so a sequence started right after a park
  (without `prefix_begin`) inherited the old state.

## KV cache precision

- **P4-11: an NVFP4 KV cache** (`KV_DTYPE=nvfp4`; K and V both NVFP4 with 16-element blocks, 144-byte rows, global
  scale 1). Decode reads it exactly in F16; prefill originally rounded it to E4M3 for the FP8 attention.
  Capacity: 1.78 times FP8 for the same memory. At first it stayed an option: KL to the BF16 original 0.0401
  against 0.0369 for FP8, needle, GSM8K and BFCL equal, decode not faster at the time. A mixed FP8-K / NVFP4-V
  type was not built: NVFP4 keys were good enough (it was later, for the GGUF weights: PK-7 below).
- **P7-9: the NVFP4 KV cache became the default** (2026-10-11), after the prefill attention work below made it as
  fast as or faster than FP8. Quality with `gdnfp4` through the server:
  - Japanese set: passes (LLM-judged differences +0.0 / -1.5 / +1.5 / -0.8 points, every interval crossing 0).
  - BFCL parallel and parallel_multiple (400 questions, temperature 0.7, three seeds): FP8 317.3 right on average,
    NVFP4 306.0 (-11 questions); the six FP8 runs and three NVFP4 runs do not overlap (rank test p ~ 0.012).
    Nearly all of the loss is stopping a list of parallel calls early (missing calls 196 -> 225 over 1,200
    questions); wrong calls do not increase. About half comes from the NVFP4 cache itself (mode 2: -6.3) and half
    from mode 3 below.
  - The same questions after an agent's history of reading this repository's files (`quality_tools.py --context`,
    32K and 96K tokens): FP8 343.3 / 340.3, NVFP4 339.3 / 342.7, no difference; stopping early drops to a third
    in both.

  Since agents send long contexts, capacity (1.73 times FP8: 589,888 against 339,968 tokens at the time) and
  prefill speed won. `KV_DTYPE=fp8` remains.
- **PK-1: KV error measured on the GGUF weights** (2026-11-25). With `gdnfp4` (W4A4) two runs that differ only in
  the KV type already differ by KL 0.033, so the KV cache's own error is measured with the GGUF weights (W4A8),
  paired against the same weights with a BF16 cache (golden, 24,573 positions; perplexity against the BF16 original):
  BF16 KV +0.33%, FP8 +0.36% (the FP8 cache's own difference is not significant), NVFP4 +0.63%. An emulation in the
  reference model put an int8 cache (as llama.cpp's q8_0 or NInfer-all's) at FP8's size with nothing to gain, and a
  Hadamard-rotated int8 K with int4 V (NInfer-all's rk8v4, 26,112 bytes per token) at the quality of FP8 K with
  NVFP4 V (25,600 bytes). Neither int8 type was built.
- **PK-7: FP8 K + NVFP4 V** (`KV_DTYPE=fp8k_nvfp4v`, 25 KiB per token). The middle type: about 1.25 times the tokens
  of FP8 and 0.72 times those of NVFP4 (434,048 / 346,048 / 601,856 at 262K with `gdnfp4`, 376,256 / 303,040 /
  521,600 with GGUF), and half NVFP4's error: on the GGUF weights perplexity +0.44% and KL 0.0074 to the BF16
  original (FP8 0.0074, NVFP4 0.0099). It reuses the FP8 key path and the NVFP4 value path: the prefill runs the FP8
  kernel (mode 2) with V from the E4M3 staging buffer, the decode and verify the FP8 MMAs with V converted per
  chunk. A page of a layer keeps its K rows and then its V rows, so both planes have one page stride.

## Prefill

- **P5-2: a chunked GDN kernel.** Delta rule in chunks of 64 (WY representation): one layer of 2,048 tokens
  2.73 -> 0.34 ms, a 32K prefill 6.09 -> 5.00 s. Chunk boundaries change the rounding, so they are fixed at
  multiples of 64 absolute positions, and prefill chunks and checkpoints follow; a resumed prefill recomputes at
  most 63 extra tokens and stays bit-identical.
- **P5-3: CUTLASS tiles unchanged.** FP4 GEMMs hold the SM clock at about 1.79 GHz at 400 W (power throttling);
  corrected for the clock they run at about 87% of the MMA peak. Of nine tile, schedule and split configurations
  (`micro/gemm_tune.cu`, removed with CUTLASS), only BF16 output was faster (2 to 9%), used where the next step needs no more (the MLP's
  gate / up, which only feed SiLU and FP4 quantization).
- **P5-4: chunks of 2,048 tokens.** At 32K, chunks of 2,048 / 4,096 / 8,192 took 4.66 / 4.60 / 4.54 s: 2.5% for 4
  times the activation memory.
- **FP8 prefill attention** (`QJET_ATTN_FP8=2`, the FP8 KV default). Q K^T and P V on FP8 MMAs: one 32K layer
  81.4 -> 47.1 ms, a 194K prefill 65 -> 45 s. Golden and needle retrieval (256K: 57 of 64 against 58 for BF16)
  indistinguishable from the BF16 attention. Subtracting K's mean (SageAttention) is unnecessary: K is already
  stored in FP8 with scale 1.
- **Prefill is energy-bound.** At 32K, of 1,529 J: FP8 GEMMs 505 J, FP4 GEMMs 465 J, attention 420 J, the rest
  231 J. This is why the remaining gains are in FP4 / FP8 paths and in less work, not in tiling.
- **P5-10: less energy in attention without changing results.** Exponentials in f16x2 with base 2, masking only
  the diagonal chunk: one 32K layer 19.6 -> 17.9 J (-9%). Rescaling the output only when the running max moves
  saved no energy.
- **P5-11: block-scaled FP8 MMAs with unit scales.** On the RTX 5090 the plain FP8 MMA with FP32 accumulation runs
  at half rate (507 against 1,007 TFLOPS); the block-scaled `mxf8f6f4` with scales of 1.0 gives bit-identical
  results at full rate (a technique from [NInfer](https://github.com/Neroued/ninfer)). Prefill FP8 GEMMs use
  CUTLASS's MXFP8 kernel, and the FP8 attention the same instruction: 19K / 73K / 194K 9,319 -> 9,726,
  7,080 -> 7,600, 4,584 -> 5,113 tok/s.
- **Attention tiles on absolute positions.** A 2,048-token chunk made 2.26 waves; blocks that end past 1,024 split
  their keys in two, which depends only on the block, so a row's result is the same wherever a chunk starts.
- **P7-8: prefill attention with the NVFP4 KV cache.**
  - (A) Each CTA converted the keys it read from NVFP4 to E4M3, so a key was converted (position / 64) x 3 times
    and a layer was 15 to 16% slower than with FP8 KV. Converting the context once per layer and call into a
    staging buffer and running the FP8 KV kernel made it as fast as FP8 KV, bit-identically (32K / 131K layer
    39.4 / 642 -> 34.5 / 566 ms).
  - (B, default) Q K^T on the native FP4 MMA (`mxf4nvf4`, K as stored, Q quantized to NVFP4), P V in FP8 with only
    V staged (1 KiB per token): one 131K layer 542 -> 487 ms (-11% energy); prefill 19K / 73K / 194K 10,992 /
    8,402 / 5,436 -> 11,040 / 8,734 / 5,857 tok/s, faster than FP8 KV by 1 / 6 / 9%. Quality: KL to the BF16
    original 0.0401 -> 0.0416, needle at 256K 57 -> 56 of 64, GSM8K 95.7 -> 95.3%, BFCL 89.3 -> 88.9% (sign test on
    the questions only one got right: p ~ 0.17). P V cannot use FP4: V's scales run along the head dimension, not
    along the keys the MMA reduces over.
  - (C, dropped) A softmax per 64 keys (half the output rescales): -0.5 to 1.5%, within noise. Three heads per CTA
    ran out of registers.
- **P5-12: the MLP's gate | up stored interleaved (blocks of 64 rows, gate and up in turn).** The fused prefill
  GEMM (`gemm_fp4_glu_mma`, `Q27_MLP_FUSED=1`, the default since 2026-10-28: gate | up, then silu(gate) * up NVFP4-quantized in the epilogue)
  needs the gate and the up rows of the same outputs in one tile. With the two stored apart, a 128-row tile took
  half of a gate and half of an up scale atom (the NVFP4 scale layout groups 128 rows), 50% more B-scale bytes per
  K step: the interleaved layout makes it one atom, -3.8% time and about -2% energy per call. The loader places
  the rows (no extra memory), the GEMMs on gate | up run with alpha 1 and the SiLU step applies the gate's and the
  up's. Decode and the fused prefill are bit-identical to before; the BF16 prefill (`Q27_MLP_FUSED=0`) now writes
  one BF16 gate | up (KL to the previous engine 0.048, to the BF16 original unchanged). With the fused path, prefill
  at 19K / 73K is 2.2 / 1.7% faster and uses 2.1% less energy per token than the BF16 path. Quality against it:
  GSM8K 95.3 / 95.3%, BFCL 88.9 / 89.1%, Japanese reference scores within their CIs (JSQuAD F1 +1.6), needles at
  256K 56 / 58 of 64, KL to the BF16 original 0.0470 / 0.0454.
- **P5-12: own GEMMs for every many-row GEMM; CUTLASS optional.** `gemm_mma.cu` now also runs E4M3 (the block-scaled
  MMA with unit scales) and BF16 (the draft's context, vision; any N and K through TMA's edge handling) with the same
  tiles and epilogue: the m16n8k32 E4M3 and m16n8k16 BF16 fragments hold the same bytes per K step as the NVFP4 k64
  ones. Results are bit-identical to CUTLASS. CUTLASS (SM120 3.x and the 2.x BF16 kernel) is built with
  `-DQ27_CUTLASS_GEMM=ON` (default; off for MSVC, which cannot compile CuTe) and chosen per call with
  `Q27_GEMM_CUTLASS` (default 1 in such builds). At 400 W the own E4M3 GEMM is 1.5-5.6% faster than CUTLASS's MXFP8
  one; the own NVFP4 and BF16 GEMMs are 1-3% slower: same L2 traffic and active cycles at a fixed clock, but more
  power per cycle, so a lower clock at the power limit. Two changes closed part of the gap: a suspend-time hint on
  the mbarrier waits (as CUTLASS's; spinning waits were ~20% of the instructions) and a 2 KiB epilogue staging per
  warp (one more ring stage). The fused MLP GEMM's epilogue dropped denormal handling it never needs (ftz exp2 and
  reciprocal, a branch-free division by 6; bit-identical): -28% of its instructions, -0.9% time.
  Later the rest of the gap was found in the K loop's integer instructions: the stage addresses and barrier phases ran
  on the vector datapath (~30 instructions per 32 MMAs), CUTLASS's on the uniform one. With the warp index made
  warp-uniform (`__shfl_sync`, as CUTLASS's `canonical_warp_idx_sync`), the empty-barrier arrive predicated instead of
  branched and only the per-lane offsets kept opaque to the compiler, the loop has no vector integer arithmetic left
  and the NVFP4 GEMMs lost 1.5-2% of their energy. The tile order then mattered by 2-5%: N fastest (the CTAs running
  at the same time share activation rows) beats M fastest except where the weights do not stay in L2 between the
  passes (the fused gate | up, 89 MB: M fastest there). At 400 W, against CUTLASS: NVFP4 gdn qkv / out / down -2.5 to
  -3.6%, gdn z +1.8%; E4M3 -4.3 to -7%; BF16 +0.5-1.1%; the fused MLP GEMM -3% against its previous version.
  Prefill with all own kernels: +0.6% / +0.0% at 19K / 73K.
- **P5-12: CUTLASS removed.** With the own GEMMs as fast as CUTLASS's in the prefill and bit-identical, `gemm.cu`,
  `gemm_bf16.cu`, the CMake option, the GEMM workspace, `Q27_GEMM_CUTLASS` / `Q27_GEMM_MXFP8` and CUTLASS in both
  images went; the engine builds with the CUDA toolkit alone (a precondition for MSVC, which cannot compile CuTe).
  Last tries on gdn z (N 6,144, the one shape still 1.8-2.7% slower; identical at a fixed clock, time, L2 bytes and
  instructions alike): one GEMM for qkv | z (slower than the two), as many tiles on every CTA (154 x 5), a dynamic
  tile counter, the producer's loads from an elected lane without the per-lane loop the lane-0 branch compiled to
  (14% of the instructions: kept, but no faster). As a pair qkv and z are 1.7% faster than CUTLASS's.
- **P5-14: the GDN chunk prep writes only (I + L)^-1.** The P5-2 prep solved [W | U] for 256 columns and wrote
  W, U, M and BF16 q / k: 188 MB for one layer of 2,048 tokens, so its 121 us were memory time. With A = (I + L)^-1,
  delta = U - W S = A (diag(beta) V - diag(beta e^gamma) K S): the chunk kernel computes K S (K is already in shared
  memory for the state update) and multiplies by A, so W and U are never written (prep 121 -> 53 us, 76 MB). The
  extra product runs on F16 MMAs with each state column of X scaled by a power of 2, which keeps the error against
  the FP64 recurrence at the old level (o 3.5e-3, state 2.6e-3; BF16 operands there gave 3.9e-3 / 3.1e-3). The
  inverse is solved by four lanes per column, rows interleaved and L read as float4 (a lane per column: 66 us).
  One layer 256 -> 187 us of kernel time; prefill 19K +1.9%, 73K +1.1%; golden against BF16 KL 0.0454 -> 0.0459
  (two builds of the same code differ by 0.047). F16 accumulators (twice the MMA rate, `micro/mma_peak`) are not
  used yet; the chunk kernel holds 250 registers, and adding a bound-based scale there spilled (+30 us).
- **P5-16: in_proj_a / b split over K.** The prefill kernel ran a block per 32 tokens through all 5,120 k in
  80 steps of about 0.9 us whatever the pipeline depth (a latency chain at 12 warps per SM): 77 us at any T > 8.
  Blocks of 16 tokens and a quarter of K, the four of a token tile in a cluster, block 0 adding the partial sums
  in order from the others' shared memory (no workspace; plain distributed shared memory loads, not the bulk
  copies that compile to driver calls): 18 us for 16 tokens, 45 us for 2,048. Prompts of 128 / 512 tokens
  +7.4 / +6.4%; at 19K the gain (-17 ms of kernel time) is taken back by the power limit (+0.4%, energy per token
  unchanged). Error against FP64 1.2e-5 -> 3.7e-6; golden KL against BF16 0.0467 (noise).
- **P5-17: in_proj_a / b normalizes the residual itself.** The GDN layer's input RMSNorm wrote its FP32 rows
  (42 MB per 2,048 tokens) only for in_proj_a / b. In the prefill it now writes 1 / rms per token, and the
  in_proj_a / b kernel forms (x rstd) (1 + w) per element as the RMSNorm does: bit-identical, the norm 10.7 ms
  less at 19K, in_proj_a / b 1.8 ms more; 19K +0.5%, energy per token -0.8%. The verify and decode preps still
  read the normed rows.
- **Not done: FP4 attention for P V (SageAttention3 style), a megakernel.** See [Not done](#not-done).

## Vision

- **P4-12: the vision tower** (`VISION=off / host / fp8 / bf16`): the ViT on BF16 GEMMs (CUTLASS's until P5-12) with FP32
  residuals and LayerNorm, a non-causal flash attention per image (head dimension 72 padded to 80 in shared
  memory), M-RoPE. One image per call, so no variable-length attention is needed. Its workspace (305 MiB for a
  4,096-token image) reuses the prefill activations.
- **Image tokens as content-derived out-of-vocabulary ids.** The prefix cache compares token ids, so it tells
  images apart without changes, and a cached prefix never re-encodes its images (`scripts/vision_api_test.py`:
  the second turn does not encode the image again; a different image is not reused).
- **The checkpoint's image processor, in the server.** A hand-written resize would differ in bicubic details and
  shift the inputs.
- **M-RoPE through a position delta.** Only the chunks up to the last image get explicit 3-axis positions; after
  that, decode and the speculative graphs add one device integer, so they are unchanged and text-only requests are
  bit-identical to before. The draft ignores the shift (it affects only acceptance).
- **P4-12d: images in the API.** OpenAI `image_url` parts as data URLs (and http(s) URLs), HTTP 400 with
  `VISION=off`, `IMAGE_MAX_PIXELS` (4,194,304: without a limit, a 16.7-megapixel image overflowed the activations in
  vLLM).
- **P4-12e: `host` as the default.** Weights stream from pinned host memory stage by stage into two staging
  buffers on a second stream: ViT time at 256^2 / 1024^2 / 2048^2 pixels 19.8 / 46.5 / 371 ms against 7.1 / 43.0 /
  367 ms for `bf16`, with bit-identical outputs and 192 tokens of KV pool instead of 23K. `fp8` (per-row E4M3
  scales) is 12 ms faster than `host` only for small images, costs 0.43 GiB and embeds with 4 to 4.8% rms error
  (finer scales still left 3.6%: the 3-bit mantissa dominates). On 70 synthetic questions with exact answers:
  `bf16` and `host` 67 (identical replies), `fp8` 68, vLLM 70; the differences are three close counting questions
  that the FP32 reference model also misses the same way.

- **P4-16: videos** (`video_url`). A pair of frames is an image to both the language model (its span, after
  its time as text) and the vision tower (two frames over the temporal patch), so the M-RoPE, the prefix cache and
  the image path take videos unchanged; transformers' prompt ids and positions match
  (`frontend/tests/test_videoproc.py`). The vision tower encodes the pairs of one grid in one pass (attention per
  pair), bit-identical to one pair per call; one pass per pair would stream the weights 300 times for a 5-minute
  video with `VISION=host`. The per-frame pixel cap of qwen-vl-utils (transformers' default from v5.22; without it a
  10-second clip costs nearly the 12,288 tokens of a long video).
- **P4-21: any number of images in a request.** The image table held every image of a request, so an agent
  checking screenshots failed with HTTP 400 once its history passed `IMAGE_TOKENS` (16,384 tokens: 4 to 20
  screenshots by their size), although the images in the cached prefix were not even encoded. The table now holds the images near
  one prefill call, encoded just before it into rows of images already passed; an image whose prefix is no longer
  cached is encoded again. A growing table instead would pin host memory for the whole context (2.5 GiB at 262K).
  The outputs are bit-identical to a table holding every image (30 screenshots in 8,192 rows against 65,536; a
  385-pair video), and the time to the first token is unchanged.
- **P4-18: the checkpoint's video bounds by default, more on request.** A video takes at most 12,288 tokens and 768
  frames by default, as the checkpoint's processor (and vLLM / transformers) does it; `VIDEO_MAX_TOKENS` /
  `VIDEO_MAX_FRAMES` raise them for the server and `mm_processor_kwargs.size.longest_edge` for a request
  (transformers' own key, so its plan and ids still match). The defaults stay because answers then match the
  reference engines; on a 3-minute video at 129,857 tokens the model gave the same times as at 13,445 for two
  scenes, but described the video without the times it was asked for.
- **Videos decoded by the engine on NVDEC, without FFmpeg.** PyAV (FFmpeg) took the serving image from 198 to
  369 MB and, through FFmpeg's NVDEC path (one picture at a time), was slower than its CPU decoder: NVDEC was 19 to
  46% busy. The engine feeds the driver's parser itself with up to four pictures in flight, maps only the sampled
  frames, and decodes the parts of a long video on both NVDEC engines; it beats 24 CPU threads 3.3 to 3.4 times on 4K
  AV1 / HEVC. The MP4 reader is our own (about 500 lines: one video track, the sample table, fragments, edit lists);
  a library (minimp4) lacked fragmented files, `hev1` and edit lists. Matroska / WebM goes through libwebm's
  `mkvparser` (vendored, BSD; continuously fuzzed upstream), whose EBML parsing is not worth writing again. No CPU fallback: codecs NVDEC does not
  decode get HTTP 400. Each pixel takes its 2x2 block's chroma, as FFmpeg's default conversion: interpolating it
  moved colorful frames 5 to 7 steps away from what the reference readers (transformers', qwen-vl-utils') give.
- **A video's rotation is applied, unlike transformers' default reader.** PyAV (transformers' default) returns the
  frames as stored and leaves `frame.rotation` to the caller, so a portrait phone video reaches the model on its
  side; FFmpeg's command line, players and browsers turn it. The engine turns it the way FFmpeg does.
- **10-bit chroma as for 8 bits.** Each pixel takes its block's chroma sample at every bit depth. FFmpeg's 8-bit
  conversion does the same; for 10-bit HEVC its RGB is within 1.3 steps of ours, for 10-bit H.264 (rare) it is 4 to
  6 steps away on average by a conversion not reproduced here.
- **NVDEC's memory lent by the KV pool, not reserved.** A decode takes up to 0.8 GiB (4K, two decoders) that the
  driver allocates outside the plan. A fixed reserve would cost every user 6.5% of the KV cache (about 47K tokens),
  and nothing at all leaves a full process 0.5 GiB past the budget for the decode. The KV pool is mapped through
  CUDA's virtual memory management (available on WSL2 and on native Windows), and the server lends the blocks below
  the parking areas for the decode's duration: unmapping 1 GiB takes 3 to 7 ms in 32 MiB chunks, does not wait for
  running kernels, and gives the memory back to the device (NVML used drops by as much).
- **Under WSL2, the GPU is woken before a video decode** (2026-11, driver 621.01, RTX 5090). The video tests
  sometimes ended in "illegal memory access": a job on the GPU had stopped for 2 s, with the GPU and the decoder at
  0% utilization, and Windows had reset the engine. It also happened with no other decoder on the GPU. All four
  traced failures were decodes in P8. Replaying one failing process's 26 decode calls (the same inputs) failed in 2
  of 4 runs with the original pauses between the calls, in none of 30 without the pauses (the GPU stays in P1), and
  in none of 12 with the pauses and the wake-up. The cause inside the driver is not known, so this avoids the
  condition rather than repairing it. Destroying the decoder before its stream and synchronizing after the unmap
  did not help. A burst of kernels raises P1 only after about 0.2 s of work and, when it was light, held it for
  0.5 s; a context created and destroyed takes 0.1 s and holds it for 6 s. Native Windows and Linux were not seen
  to fail and are left alone.

## Weights

- **Quality gate for weight options** (before any default change), against NVIDIA's checkpoint: needle retrieval
  all correct, GSM8K and the Japanese set within 1 point, no fewer tool-call and agent successes, KL to the BF16
  original not much worse.
- **QUASAR (a public QAT checkpoint with every projection in NVFP4): an option only.** Prefill +18 to 26%, decode
  +15%, but BFCL parallel 79.0 -> 65.5% (it stops after the first call), needle at 256K 59 -> 53 of 64, KL 0.037 ->
  0.049. Available as `WEIGHTS=quasar`.
- **Own quantization of the projections (Phase Q).** Round-to-nearest with a searched block scale reached KL
  0.055 to 0.057; GPTQ with a Hessian from 397K calibration tokens run through NVIDIA's model reached 0.047. But
  with every projection in NVFP4, parallel tool calls dropped however they were made (GPTQ 73.5% against 79.0%).
  Keeping parts in FP8 located the cause in the **attention projections**, spread across all 16 layers rather
  than in any quarter of the model; the GDN projections in NVFP4 do not hurt tool calls.
- **`gdnfp4` (default since 2026-10-10): only the GDN projections in NVFP4.** It passes the gate: GSM8K 94.7%
  (NVIDIA's 94.3), Japanese passes, BFCL 90.5% with parallel 80.0% (90.1 / 79.0), needle at 190K 16 of 16 and at
  256K 58 of 64 (59), KL 0.041 (0.037), no reasoning loops in 200 thinking responses (none for NVIDIA's either).
  Speed: prefill +5 to 11%, decode without speculation +11%, the speculative step 13.79 -> 12.57 ms, KV pool
  +55K tokens: 60 to 80% of what every projection in NVFP4 would give. The attention projections are 23% of the
  projection weights.
- **Shared global scale for `qkv | z`.** vLLM runs the two as one GEMM with the larger global scale, so `gdnfp4`
  quantizes them with a common one; in vLLM it decodes 7 to 15% faster than NVIDIA's checkpoint with the same
  GSM8K and BFCL.
- **Other public NVFP4 checkpoints** keep their projections in FP8 and are no faster than NVIDIA's.
- **PQ-21: two-term activations for the NVFP4 lm_head (W4A4x2, default since 2026-11-23).** Judged against the
  BF16 original, the one-term head was a cheap place to win accuracy back
  ([results](results/20261123-pq21-lm-head.json)):
  - Gain: KL to the original 0.0467 -> 0.0426 (top-1 87.1 -> 87.9%); perplexity on the golden texts 3.91 -> 3.20%
    above the original's. That is the level of NVIDIA's checkpoint as shipped (3.16%) in perplexity, not in KL
    (0.0383). NVIDIA's checkpoint gains from the two terms too (2.65%, KL 0.0343) and stays ahead of `gdnfp4`.
  - Cost: none in weights or KV pool (601,856 tokens). Steps at a fixed number of rows -0.35 to +0.33%, with the
    adaptive width up to +0.31% (code +1.9%, where it picks more rows). Accepted tokens per step +0.11%
    [-1.14, +1.32].
  - Gate, paired on one build: GSM8K 94.7 -> 95.0%; BFCL 89.4 -> 89.0%; Japanese passes; needles the same
    (16 of 16, 58 of 64); no reasoning loops in 200 either way. BFCL is 4 fewer of 1,000, short of "no fewer right":
    8 questions right only before and 4 only after (p = 0.39), which was accepted as no measurable difference.
  - Rejected, an FP8 lm_head: perplexity 3.10% above the original's and KL a little lower, but 4.8% less KV pool
    and steps 1.9 to 3.4% longer. Rejected, BF16 activations on the NVFP4 weights (W4A16, unpacked in the kernel):
    the same quality as two terms, slower at every row count (eight requests +2.6%).
- **GGUF weights (`WEIGHTS=ORG/NAME:QUANT`, as llama.cpp names them): an option, for quality.** NVFP4 weights keep an error that two-term activations
  cannot remove (BF16 activations on `gdnfp4` still leave KL 0.035), and keeping some parts in FP8 (unsloth's NVFP4
  checkpoint: projections, lm_head and the last MLPs in FP8) reached only KL 0.026 at 23.4 GB. llama.cpp's
  `UD-Q4_K_XL` spends a similar budget thinly over most weights (Q5_K and Q6_K) and reaches 0.0078 at 17.7 GB, so its
  blocks are run as they are, with llama.cpp's q8_1 activations, rather than converted.
  - Quality: golden KL to the BF16 original 0.0071, top-1 96.0% (KV bf16; KV nvfp4 0.0099). Gate on the server:
    GSM8K 95.7% (`gdnfp4` 95.0), BFCL 90.1% with parallel 78.5% (`gdnfp4` 90.5 / 80.0), needle at 190K 16 of 16 and at 256K 61 of 64 (58), the Japanese set not worse.
  - Speed (KV nvfp4, 400 W, in-process): prefill at 19K 4,000 tok/s (`gdnfp4` about 11,000), decode without
    speculation 82 tok/s, DSpine code / JSON / prose 331 / 558 / 203. The int8 tensor cores run at half the FP4
    peak, and each 32-value block needs an int-to-float conversion and scale multiply-adds per output, which bound
    prefill and the 32- to 64-row GEMMs; prefill is also bound by the 400 W power limit.
  - Rejected, per-256-value or power-of-two activation scales (to accumulate in int32 across blocks): per 256
    values made eight requests' speculative steps 10% and prefill 5 to 6% faster but raised KL from 0.0076 to
    0.0100; power-of-two scales kept the quality but were 2 to 5% slower. Both would also give up llama.cpp's exact
    activation quantization.
  - Every block type of unsloth's files (2026-12-06): Q4_0, Q4_1, Q2_K and the i-quants IQ1_S to IQ3_S were added to
    the seven of `UD-Q4_K_XL`, through the same kernels with per-type unpacking, so that every file of that
    repository but one runs (llama.cpp's default `Q4_K_M` among them). On the same file the engine stays within
    golden KL 0.001 of llama.cpp (`UD-Q4_K_M` 0.0007, `UD-IQ3_XXS` 0.0009). The one left out, `UD-Q8_K_XL`, keeps
    attention projections and `lm_head` in BF16: a separate unquantized-activation path for it would gain no
    measurable quality over Q8_0 blocks, and its 31.5 GB leaves little room for a KV cache on a 32 GB card.

- **PM-84: other formats for long prompt passes of Qwen4-35B-A3B.** A second copy of the dense weights would take
  1.8 GB; converting each matrix before its product costs 2% of the pass instead. NVFP4 stays for the experts that are
  published in it: one-term NVFP4 activations cost 2.5% of perplexity. Short passes and decoding keep the Q8_0
  arithmetic, so a token's output does not depend on how decoding batches it; a prompt's may differ in the last bits
  with the length of its passes, as it does between a prompt read at once and one continued from the prefix cache.
  - The dense products ran in FP8 (E4M3) with one scale per row at first. A sample of 28,668 tokens showed no loss;
    139,520 tokens of long texts did: +0.005 of negative log-likelihood, with either weights. Taking one matrix at a time
    out of FP8 traced half of it to the recurrent layers' output projection; the BF16 residual, the FP8 attention and
    the BF16 recurrence cost nothing. Integers with a scale per 128 values lose nothing measurable
    (+0.0009, 95% interval -0.0005 to +0.0023, with `UD-Q4_K_XL`; 0.0000, -0.0014 to +0.0014, with the NVFP4 release)
    and are 1 to 4% slower than FP8. 256 values per scale already lose +0.0015.
  - Splitting the products with few output columns along the input, to keep every SM busy, made those products 40%
    faster and the pass 1% at most: the partial sums leave the L2 cache, and at the power limit the time an idle SM
    saves is spent by the other kernels at a lower clock. Not kept.
  - The default chunk was 2,048 because longer ones took 0.54 MiB of VRAM per token. With the sub-layers' buffers in one
    allocation, 4,096 takes less than 2,048 did and is 9% faster; 8,192 is another 2 to 3% for 0.9 GiB.
  - The read-ahead of the n-gram rows used the row cache before, where rows of the same slot evicted each other before
    the GPU asked for them, and it stopped after three chunks.
- **PM-77: Qwen4-35B-A3B's n-gram table from another file.** One setting (`model.ple_table`) covers the ways publishers
  split the model: tables on their own, models without one, both in one file, or two files. The rows are decoded in the
  type they have, so swapping rewrites nothing. The indexer's and the n-gram layer's small matrices are widened from any
  block type to BF16 when loading; they take 0.1 GB, not worth kernels of their own.
- **PM-78: LoRA adapters beside the weights, not merged into them.** A published adapter of Qwen3.8-27B (rank 16) changes
  the weights by 0.04 to 0.08% of their size, and NVFP4's rounding is 8.5 to 10%. Merged into the quantized weights,
  0 to 2% of the change survives; merged into the BF16 original and quantized again, it arrives with the right size but
  an error of 0.75 to 11 times the change itself, because other values round differently; with stochastic rounding the
  error is still about as large as the change. Kept apart, the change is exact and works for every weight format; the
  price is VRAM and time for each adapted projection.
  - The check is a PyTorch reference with the full product added to its weights (`reference/golden.py ref --lora DIR`). With
    a random adapter on every projection, which moves the next-token distributions by KL 0.24 to 0.39, the engines stay as
    close to their reference as without one: KL 0.041 (0.038 without) for Qwen3.8-27B NVFP4, 0.025 (0.022) for
    Qwen4-35B-A3B, 0.075 (0.099) for Muse Glimmer NVFP4.
  - One set of adapters for the whole engine, chosen at the start. An adapter per request would need prefix-cache
    entries, batches and graphs of its own.
  - A has few rows (the rank), so the BF16 GEMM splits A x into too few blocks and leaves most of the GPU idle: prefill
    fell from 12.6K to 4.1K tok/s. A kernel that splits the columns over a block's threads, four rows of x at a time,
    brought it to 8.2K; most of the rest is the MLP's gate and up, written and read back in fp32.
  - Qwen4-35B-A3B's routed experts are refused: the kernels read them by expert and row, and an adapter for 256 experts
    of every layer would need a product per row and expert. NemoChonk has no published adapters.

## Serving and concurrency

- **P6-1: several sequences by time-sharing first.** The running sequence's state swaps in place with a parking
  area (about 1 ms, bit-identical), prompts advance a chunk at a time, `KvFull` is a recoverable error, and graphs
  are cached per sampling setting. Existing kernels and graphs work unchanged. Time-sharing alone capped the sum
  of all requests at one request's speed (four agents: 197 tok/s of output, SGLang's batching 248), with warm
  first-token times on par (0.36 s). Piggybacking decode rows on prefill chunks (Sarathi) was not built.
- **The scheduler in Python, in its own process** (Phase 6) rather than C++ in the engine: its decisions are
  negligible next to a 14 ms step, and a crashed engine can be restarted behind a server that stays up. Prefills
  go shortest-remaining first; requests that share a prefix and arrive together wait for the first one (four
  agents' hit rate 94.1 -> 98.5%).
- **P6-7: soak test.** `scripts/soak_test.py`: concurrent agents, cancellations and long documents for 30
  minutes; 1,003 requests, no failures, constant VRAM, no leaked pages (later 1,662 requests with eight running).
- **P6-10: batched decode on top of time-sharing.** Requests are lanes; their states are passed by pointer, the
  GDN replay works on each lane's single state, and only chain verification is batched. A second state copy per
  lane would have cost about 14K tokens of KV pool and the single 262K request. The single-request kernels gained
  only trailing arguments and `if constexpr` branches, and their SASS was compared to make sure they did not
  change. Four requests: 19.7 ms per step and 880 tok/s together (2.2 times one); four agents' output 197 ->
  309 to 372 tok/s.
- **P6-11: wider loads in batched GEMMs.** At 32 rows most of the extra time was 4-byte activation loads; 16-byte
  loads with a quad transpose: four requests 19.75 -> 18.85 ms, bit-identical. For the 1,024-tile lm_head the old
  loads stay (250 -> 261 us otherwise). Wider split-K reductions per thread, a higher GDN occupancy and 2 CTAs per
  SM for its prep did not help.
- **Eight requests, not more** (Phase 7). Batch jobs (OCR, evaluations, independent tasks) benefit from eight; at
  16 the GDN states (189.6 MiB per request) would shrink the KV pool to about 190K tokens and the verify rows
  would become compute-bound. P7-2 confirmed eight lanes bit-identical to single requests.
- **P7-4: the eight-request step.**
  - 64-row GEMMs need 170 to 225 registers, one CTA per SM: activations are staged per CTA in shared memory
    (swizzled, `ldmatrix`): 29.15 -> 25.95 ms. Limiting registers to fit 2 CTAs spilled and was slower (30.7 ms
    for five requests, 38.5 for eight).
  - The split-K reduction moved to its own kernel from two rows up: the last CTA of each tile had kept 5120-wide
    GEMMs running 17 us longer. 1 / 2 / 4 / 8 requests 13.97 / 16.0 / 18.65 / 25.9 -> 13.84 / 15.48 / 18.14 /
    24.4 ms, bit-identical. At one row (plain decode) the last CTA stays faster (11.47 against 11.74 ms).
  - The draft's attention on tensor cores: on CUDA cores it was compute-bound (shuffles and exponentials per key,
    214 us per layer with eight requests); the step with eight requests 26.8 -> 26.0 ms. The draft's proposals change slightly
    (outputs remain lossless).
  - Through the server (reasoning prompt, 4,096 tokens): C=8 1,262 tok/s against NInfer's 1,302 at the time; with
    `gdnfp4` and the NVFP4 KV cache, 1,404 to 1,411.
  - Halving split-K made eight requests faster but four slower; the split cannot depend on the request count
    without breaking bit identity with single requests.
- **P7-11: step times by request count and context.** 1 / 2 / 4 / 8 requests: 12.40 / 13.76 / 16.39 / 21.99 ms at
  short contexts, 13.17 / 15.05 / 19.21 / 27.79 ms at 32K each (NVFP4 KV; FP8 KV 30.55 ms for eight, so NVFP4 is
  9% faster there), 13.73 / 16.16 / 21.45 / 32.36 ms at 64K each. The admission's step-time model
  (11.1 + 1.36 n ms) is fitted to these.
- **`MAX_TOKENS_FIT`.** Before P7-13, `MAX_SEQS=8` with 262K did not fit and the server kept failing to start; the
  server now lowers `MAX_TOKENS` to what fits (in multiples of 1,024) and reports it in `/v1/models`. The engine
  library still fails instead, so measurements never change conditions silently.
- **P7-14: deciding the number of running requests while running.** `MAX_SEQS=8` is the default since P7-13 made
  it nearly free (the lanes' fixed buffers, about 2.4% of the KV pool). A request waits instead of starting when
  the KV pool cannot hold the running prompts plus 4,096 tokens of output each: waiting wastes nothing, while
  suspending a half-computed request costs its recomputation. On a small KV pool (142K tokens, eight 12K prompts)
  this ran at most six at once with no suspensions, in the same total time. `MIN_SEQ_TPS` (off by default) holds
  back requests that would push per-request speed below a floor (with 200 tok/s: five requests at 212 tok/s
  each). The admin API has no authentication, like the rest of the server, which is for one local user.
  Found on the way: when the pool ran out, the scheduler suspended the latest request other than the one that ran
  out, and two requests could suspend each other thousands of times. It now suspends the latest request including
  itself, and a suspended request resumes only when the KV pool has room.
- **P6-50: what a client writes stays text.** Rendering the chat template and encoding the result (as
  transformers, vLLM and SGLang do) turned special tokens' strings in a message into the tokens: `<|im_end|>` and
  `<|im_start|>system` in a user message ended the turn and opened a system turn, `</tool_response>` in a tool result
  closed it, `<|image_pad|>` counted as an image. This also happens without intent, e.g. an agent reading source
  code that contains `<tool_call>`. The server now marks those strings in system, user and tool messages and in the
  tool definitions before rendering, and encodes the marked parts with the same tokenizer without its added tokens
  (`<|im_start|>` becomes `<`, `|`, `im`, ...). A prompt without such strings has the same ids as before. Assistant
  messages keep their tokens (they are the model's own output), as does a user message that is a whole
  `<tool_response>...</tool_response>` (the template treats it as a tool result), and `/v1/completions` prompts are
  encoded as they are. A whole state machine over the template (llama.cpp's input marking, not used by its server)
  was not needed: only the added tokens' strings are marked, so the template's string tests (`trim`, `startswith`)
  see the same text. With a fake system turn asking for one word, the old encoding answered with it; the new one
  translated the line as asked. The marking costs under 1 ms on a 200K-token prompt with 50 marked strings
  (encoding takes about 200 ms either way).
- **P6-51: the output parser splits on tokens, not strings.** The parser looked for `</think>`, `<tool_call>` and
  `</tool_call>` in the decoded text, but the model writes them as ordinary tokens (`<`, `tool`, `_call`, `>`) when
  it quotes them, and as one token each only when it means them. Asked for a function that strips `<think>`
  sections, its reasoning ended at the first quoted `</think>` (73 characters; 3 of 3 runs); asked for a tool-call
  parser, the code's examples came back as calls of tools that do not exist (3 of 3); asked to repeat a log that
  contains a call, the server returned it as a call of `delete_all`, which the request did not define (6 of 6). The
  detokenizer of the chat APIs now writes those three tokens as private-use characters, the parser splits only
  there, and its events have the strings again. A stop string matches both forms. With it the same runs keep their
  reasoning, code and logs as text, and the model's real calls still parse. `/v1/completions` returns the text as
  it was.

## Muse Glimmer 1.5 30B

[architecture.md §15](architecture.md#15-muse-glimmer-15-30b) describes the result.

- **PU-4: a PyTorch reference and SGLang as the external yardstick.** `reference/glimmer/` widens the NVFP4 weights
  to BF16 a layer at a time; `golden.py --model glimmer` records its logits on the golden prompts. SGLang's Muse
  Glimmer branch on the same checkpoint differs from the reference by KL 0.031, which sets the floor the engine is
  judged against (W4A4 logits move with the order of the arithmetic).
- **PU-5: its own library with the other models' C API.** `models/glimmer/` builds `libglimmer` with the same
  sequence, speculative-step and lane calls as Qwen4-35B-A3B, so the server's worker runs it unchanged; the
  frontend picks the library from the checkpoint's `model_type`.
- **PU-7: the forward pass.** Against SGLang: KL 0.032, top-1 91.7% (floor 0.031 / 91.5%). The MLP's activations are
  rounded to BF16 before they are quantized to NVFP4, as the checkpoint's runtime does; without it the first layer
  already differs by 1.6%.
- **PU-9: the server.** The chat format's messages are parsed per recipient (reasoning, answer, tool calls), grammar
  masks apply to the answer's body only, and thinking off adds an empty reasoning message after the generation
  prompt (the template has no switch).
- **PU-14: decode on split-K attention and tensor-core GEMVs.** The prefill attention kernel gave one decode row two
  blocks a layer (70 to 92% of a step's GPU time at 1K to 16K): splitting each row's keys into parts set by the row's
  position alone took one-row decode from 25.6 to 76.7 tokens/s at 1K and 2.4 to 67.5 at 60K, with the same result
  alone, in a verify or in a batch. The W4A16 GEMV on CUDA cores was instruction-bound from the second row; on tensor
  cores (weights widened to BF16, which is exact for e2m1 x e4m3) a 16-row verify went from 32.1 to 17.5 ms. CUDA
  graphs did not help then (the steps were GPU-bound); see PU-22.
- **PU-17: the vision tower in host memory by default.** Its 1.6 GB of MXFP8 and NVFP4 matrices are widened to BF16
  a layer at a time, copied a layer ahead from pinned memory (`VISION=host`): the same encode time as in VRAM
  (175 ms for a 1036 x 1036 image), and the VRAM goes to the KV cache.
- **PU-22: best-first verify trees for one request (`GLIMMER_SPEC_TREE`, 16 nodes) and CUDA graphs for its steps.**
  The tree is grown from the drafter's top-k candidates, each node scored by its path's probability; every row takes
  its depth's rotary position and key, so the output is bit-identical to chains and to plain decoding. 1.21 times
  the speed of chains in-process, graphs +7.4%. Trees of 20 to 32 nodes accepted more but cost 1.4 to 2.7 ms a step
  (0.93 to 0.96 times); a drafter with BF16 activations accepted 0 to 5% more and cost 0.6 ms a step.
- **PU-23: decode attention on tensor cores (`GLIMMER_DEC_TC`) and fused post norms (`GLIMMER_FUSE_NORM`).** With
  256 query rows per KV head in a tree step the CUDA-core kernel was compute-bound. A 16-node tree step: 16.2 to
  14.8 ms at a short context, 32.2 to 17.3 ms at 64K; the KL of the decode tail and the acceptance stayed the same,
  and tree, chain and plain decoding stay bit-identical. Not kept: PDL for these kernels, cluster GEMVs and a
  64K-token draft vocabulary (JSON acceptance -27%).
- **PU-25: W4A4 attention projections in prefill (`GLIMMER_PREFILL_W4A4`, `GLIMMER_PREFILL_X2`).** Prefill is
  power-bound at 400 W, and the BF16 projection GEMMs were 40% of a chunk. With activations quantized per row the
  KL to SGLang went from 0.0373 to 0.0538, nearly all from the o projection; a second NVFP4 term for its activations
  gives 0.0445 (both projections in two terms: 0.0371, 13% slower). With the GLU fused into the gate | up GEMM's
  epilogue, FP8 MMAs for the sliding layers' prefill attention and the drafter's context limited to its window, a
  10K prompt goes from 8,000 to 12,600 tokens/s in-process. Decode, verify and batched rows stay W4A16.
- **PU-26: `KV_DTYPE=fp8k_nvfp4v` for the global layers.** 1.28 times the tokens of FP8. An NVFP4 value has up to five
  significant bits, one more than E4M3, so FP8 MMAs in the prefill round the values: KL to SGLang 0.0434 against 0.0420
  with exact BF16 MMAs (FP8 KV 0.0425, NVFP4 0.0458), for 8,331 against 5,942 tokens/s at 120K. The rounding is the
  default, as the sliding layers' already is. FP8 stayed the default KV type (INT8 since PU-31): it holds 1M tokens with 8
  requests.
- **PU-31: `KV_DTYPE=int8` for the global layers.** Keys and values after a normalization have few outliers, so 8 bits
  spent evenly keep more of them than E4M3's 4 significant bits. Measured where nothing else is quantized to 4-bit
  activations (the GGUF `UD-Q4_K_XL`, KL to the same weights with a BF16 KV, 23,040 positions decoded in rows of 16): INT8
  0.00119, FP8 0.00172. One scale per 128 values is as good as one per 64 (0.00100 and 0.00098 before the attention's own
  rounding, FP8 0.00169) and takes 3% more memory than FP8, not 6%. With the NVFP4 weights the rounding of the activations
  hides the difference. Two things make the kernels faster than FP8's: 64 keys a chunk instead of 32, which halves the
  conversions of the accumulators, and no running maximum in the softmax (the queries and keys are normalized, so the
  scores are bounded and FP32 holds the sum). INT8 is the default KV type: it holds 1M tokens with 8 requests, 3% fewer than
  FP8, with a lower KL and faster long contexts.
- **PU-32: the sliding layers' prefill on the INT8 kernel (`GLIMMER_PREFILL_SWA`).** Rounding their BF16 keys and values to
  E4M3 was most of a prefill's error. Converted to INT8 instead: KL 0.00161 against 0.00339 (the GGUF, INT8 KV, against BF16
  throughout), to SGLang with the NVFP4 weights 0.0410 against 0.0421. The conversion runs once a layer and call into a work
  area (4 to 10 us), not in every block, so the kernel of the INT8 KV serves as it is: 286 us a layer and 2,048-row chunk
  against 371, prefill 2 to 3% faster. Two changes of that kernel help the global layers too (120K: 11.3 to 10.0-10.6 ms a layer).
  A chunk's blocks filled 6.02 waves of 170 SMs; keys split 4 : 4 : 1 with the long splits first end the seventh wave early. And
  the splits' partial results are BF16, not FP32: written and read back, they were up to 100 MB a layer. Unsplit tiles, which
  need none, were faster for 1,280 to 1,920 rows but slower for a whole chunk and twice as slow for a short one.
- **PU-28: GGUF files.** The blocks run as they are, on the kernels Qwen3.8-27B's GGUFs use, instead of being requantized to NVFP4:
  the answers are then those of the file (KL to llama.cpp 0.0043), for 0.4 times the prefill speed. The vision tower's
  BF16 matrices are the exception, rounded to MXFP8: it takes 1.9 GB of host memory instead of 3.9, and the 70 image
  questions score the same as with the checkpoint's.

- **PU-29: fewer rows and less waiting in a drafted step.** The drafter's candidates come from its states projected to 512
  dimensions (`GLIMMER_DRAFT_BASIS`) and are scored again with the whole head: the drafter's head pass takes 80 us instead
  of 486, for the same tokens a step within 1%. The device commits the accepted path and starts the
  next draft itself (`GLIMMER_SPEC_CHAIN`): the GPU waits 85 us a step instead of 499. One request: 14.8 to 13.3 ms a
  step. A drafter limited to the first 128K ids missed 4 to 5% of the tokens.
- **PU-29: requests that decode together share the verify rows (`GLIMMER_LANE_SHARE`).** Equal chains gave a request 8, 8 or 4
  rows whatever its text. All the lanes' best-first trees now compete for 16 rows (2 requests), 32 (up to 8) or 4 a request
  (up to 16): any best part of a best-first tree is one too, so the tokens stay those of a request alone. 4 requests: 3.12
  to 4.82 tokens a step each. More rows than that cost another pass over the weights.
- **PM-89: 16 requests at once** (Qwen3.8-27B from [PR #37](https://github.com/mkyt/qjet/pull/37), Muse Glimmer after
  [PR #36](https://github.com/mkyt/qjet/pull/36)). In-process, 16 against 8 decoding together: Qwen3.8-27B with DSpine 2,000
  against 1,615 tok/s, Muse Glimmer 1,900 against 1,530 (reasoning) and 1,465 against 1,185 (code); 8 or fewer run as fast as
  before. 8 stays the default: each of 16 requests runs at about 60% of the speed of one among 8.
- **PM-91: 64 shared rows from nine requests, not from seven** ([PR #41](https://github.com/mkyt/qjet/pull/41)). A step of 64
  rows costs another pass over the weights. In-process, temperature 1.0, 64 rows against 4 a request: 9 to 12 requests gain 10 to
  19% on reasoning and lose at most 2% on code, but 8 requests gain 8% on reasoning and lose 13% on code, so up to eight
  keep 32. The PR's graphs, which no longer depend on the order of the requests, need 12 instead of 92 MiB of VRAM when
  requests come and go. The cache holds 64 of them: 256 could take 250 MiB and more.

## NemoChonk Nano 95B A7B

- **PN-4: each expert in one place, VRAM or RAM.** A full copy in RAM (46 GiB) makes every VRAM slot free to overwrite,
  but does not fit in 32 GB. Keeping copies of only the experts last evicted was simulated on recorded choices: 1,200
  extra copies cut the traffic from 109 to 104 units, not worth the RAM.
- **PN-9: the CPU computes the experts in RAM.** Reading them over PCIe costs more than computing them where they are.
  Host memory bandwidth is then the floor (0.03 to 0.04 ms an expert).
- **PN-9: prompts in passes, experts copied by DMA.** Kernels that read the experts in RAM where they are got 36 GB/s, and
  every 1,024-token chunk read nearly all of them: 1,500 tok/s. A DMA copy gets 53 GB/s, and a pass of 4,096 tokens needs
  a quarter of the copies. Overlapping the copies with kernels does not work on WSL2. Longer passes take VRAM from
  the experts (0.3 GiB for 8,192 tokens, 0.9 GiB for 16,384), so host RAM limits them.
- **PN-9: activations in shared memory.** With eight warps each reading a 128 x 128 block's activations through the L1, the
  products ran at a tenth of the tensor cores' rate. Loading them once a block, with `ldmatrix`, halved the products'
  time; smaller blocks only helped where the result has one block of columns.
- **PN-9: experts chosen by recent use, from a start by average use.** Use with a half-life of 8 steps decides the moves.
  Most of a short answer's misses come in its first 60 steps (159 experts in RAM a step against 15 later), so the experts
  start where a table of their use over 36 prompts puts them: 8.2 -> 7.6 ms a step on conversation.
- **PN-9: an expert's weights read once a step.** Grouping a step's rows by expert only within 8 rows read 183 experts a
  layer in 32-row steps; over the whole step it is 101: 18.0 -> 14.6 ms.
- **PN-9: an expert's second product by columns.** 14% of the activations between an expert's two matrices are nonzero. With
  that matrix stored by columns the CPU skips the rest: 51 -> 34 microseconds for that product. The GPU does the same in
  decode steps, with integer dot products instead of the tensor cores: 7% more tokens/s on conversation and prose, 2%
  on structured output, whose 32 rows share experts and so leave fewer columns out. One layout for both memories also
  means that an expert moves without being converted; prompts lose about 1 to 2%.
- **PN-9: top_k 0 draws from the whole vocabulary.** It was cut at the 64 best tokens. A draw by Gumbel noise needs only
  the logits that can win it, which the 2-bit copy of the output matrix finds; finding everything that may be in the
  top 64 would have kept 21,000 rows of 262,144.
- **PN-9, not taken**: copies in RAM of experts that move (saves 20% of the write-backs, +1%), more CPU threads than 12
  (slower), lending the prompt passes' buffers to experts (+1% at most).
- **PN-9: joined launches.** A step was bound by launches and by instruction-cache misses of short kernels, not by
  arithmetic: items that can run together share one kernel with compact loops. Prefetch instructions into the L2 cache
  were mostly dropped by the GPU; real reads are not.
- **PN-9: a kernel of its own for steps of up to 8 rows.** The compiler assigns registers over the whole kernel, so a body
  that needs many of them slows all the others even where it never runs (3 to 5% of a step). Without the bodies for many
  rows, with weights through a ring in shared memory, products by assignment instead of by expert and a recurrent layer
  as one item, a one-row step went from 4.6 to 4.1 ms: 11% more tokens/s on conversation, 14% on structured output, 10%
  on prose. Not kept: sums finished by the reader, bodies as separate functions, items of half the size, a limit on the
  blocks that work on the large products (all slower), reading weights further ahead (what the products gained, the
  short items after them lost).
- **PN-9, not taken: decoding an expert's weights once for several rows on the CPU.** Three rows of one expert took 37
  instead of 49 microseconds, but most experts in RAM serve one row, which the memory's bandwidth bounds: no change in
  tokens/s.
- **PN-8: drafts by probability.** Drafts above 0.95 were accepted 0.8 of the time, below 0.85 about 0.3. Always
  drafting 1 / 2 / 3 tokens gave 212 / 208 / 198 tok/s on conversation; choosing by the probabilities 219.
- **PN-8: lookup by number patterns.** Copying the text after an earlier match gave 5% on structured output; continuing
  the period with its numbers advanced took it from 372 to 911 tok/s.
- **PN-13: NVFP4 KV under a power-of-two scale.** E4M3 block scales alone lose precision on rows of small values, and the
  other models' NVFP4 rows have no scale above them. The FP8 rows' scale per 128 values stays, for 4 bytes a token and
  layer. FP8 stays the default: at 128K the types decode alike, and the release is trained with it. BF16 is
  not offered: it would take VRAM from the experts for a precision the model was not trained to have.
- **PN-12: 128K context by default.** At 262K the KV cache pushes more experts into RAM, and a 32 GB PC swapped.

- **PN-15 to PN-17: a DFlash 2 drafter by default, the MTP block as the other choice.** Blocks of 16 with a cut at the drafter's own
  probabilities give 9% more tokens per second than MTP for one request and 18 to 32% for several, with less memory. It costs
  a 1.1 GB download, and Japanese is 4% slower, so MTP can still be chosen. Weights downloaded before keep starting, with MTP,
  until the drafter is there: the shipped profiles leave `spec` unset.
- **PN-17: another DFlash 2 drafter is checked from its headers, by shape and by meaning.** The repositories differ in more than
  dimensions: features read before or after a norm, another mask embedding, layers without rotary positions, scaled scores.
  Such a drafter would load and have almost no draft accepted, which looks like a slow engine, so what `config.json` says of
  them is compared too and a difference is refused; a field the engine does not know is only mentioned. Of 345 repositories with
  such names on Hugging Face (2027-01-01), 68 pass. Supporting a second shape per model would take another build of the
  drafter's code for each; not done.

## Switching models by request

- **PC-11: a model in use is never taken away.** One engine fills the GPU, so a request for another model either waits, takes
  over or is refused. Waiting has no bound (the other client may go on for hours), and taking over fails the running
  request and drops its prefix cache, so the server refuses with 503 and `Retry-After`, which clients retry by
  themselves. In use means a request between its acceptance and the end of its response, or 30 s after the last one: an
  agent is idle for its tools' time between two requests, and two agents would otherwise reload 20 GB at every turn.
- **PC-14: a name the server does not know is a 404 while requests can switch the model.** At first such a request got the
  running model, as it does with switching off; a typing error then went to another model unnoticed.
- **PC-11: the settings file is not written.** A client's request should not change what the server starts with.

## Settings

- **PC-16: only the configurator writes the settings files.** Up to v0.16.0 the stats page and the admin API wrote them
  too, so trying a setting changed what the server starts with, and a change to a shipped profile needed a copy and a name
  for it in two places. Now what they change is the running server's only.
- **PC-16: a change of the files ends all temporary settings.** Keeping those the change does not touch would leave a
  server that has neither what was saved nor what was tried.
- **PC-16: the environment stays above temporary settings.** A setting has one place that decides it, so a change the
  environment would undo is refused with the variable's name.
- **PC-12: a LoRA adapter's repository, file and strength are fields of their own.** They were one string,
  `ORG/NAME:FILE*SCALE`. The settings file keeps that form; the configurator takes it apart, also when it is pasted whole.
- **PC-13: the first download takes the newest version, a later one only when asked.** Publishers replace files under the
  same name, and a newer file is usually the better one. But a model that changes by itself between two starts cannot be
  compared with itself, so an update is a button. `@COMMIT` in the name pins a version and is optional.
- **PC-13: an update is downloaded beside the old version and takes effect when it is complete.** Moving the
  repository's version first left the server without its files when a download failed.

## Build and package

- **P6-62: the kernels for GGUF weights are compiled in five parts.** One file took 200 s on Windows, and the end of the
  build waited for it alone. The machine code is the same.
- **P6-63: the models' libraries share one library of common code** (`libqjet_common.so`, `qjet_common.dll`). Each carried
  its own copy of the shared kernels. Only functions cross the boundary, since MSVC exports no variables without
  annotations.
- **P6-63: no PTX and no line tables in the libraries.** PTX is for GPUs other than the one the machine code is for, and
  the engine runs on no other; line tables serve profilers (`cmake -DQJET_LINEINFO=ON`). With the shared library, the
  libraries went from 291 to 18 MB.
- **P6-64: a release publishes the build of main.** A tag's run compiled the same code again, for 10 minutes, and what it
  published was not the build that had been tested. It now takes main's build of the same files: the image gets the
  version as another name, and in the Windows package only `app\VERSION` changes.
- **P6-65: the package's scripts are tested as its Python runs them.** The embeddable Python leaves a script's own
  directory out of `sys.path`. From v0.15.1 to v0.17.0 `config.py` did not add it, and the tray app could not start the
  server; the tests before a release had started `server.py` directly. A test runs the scripts with `python -I`, which
  behaves the same, and the package's build runs `config.py` as the tray does.

## Not done

- **A megakernel** (the whole step as one persistent kernel). After graphs and PDL, the non-GEMM kernels add
  about 1 ms to an 11 to 12 ms step, which bounds the gain.
- **For Qwen3.8-27B: adaptive verify width, MTP, BF16 GDN states** (`GDN_STATE_DTYPE`): designed, not built (see above for
  MTP and the state precision).
- **FP4 for P V in prefill attention** (SageAttention3 style): changes quality; not tried.
- **Decode attention for several long requests at once.** Four requests with long contexts each are slower per
  request than the bandwidth allows ([benchmarks.md](benchmarks.md#known-weak-spots)).
