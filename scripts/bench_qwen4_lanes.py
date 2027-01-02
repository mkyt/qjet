"""Steady-state Qwen4 decode on the tested GGUF. Set HF_HOME and optionally QJET_LIB.

Repeat a worker count to measure a warm prompt cache. Compare full token digests
between builds, or the first --steps tokens per worker across draft settings.
Prompt processing and eight warmup steps are excluded from throughput.
"""

import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in (".", "frontend", "engine/python")]
from q27lib import Engine
from qjet.model_dirs import gguf_model_dir, qwen4_model_dir
from qjet.paths import qwen4_drafts, qwen4_model
from tokenizer import Tokenizer


def run(engine, prompts, steps, temperature, churn=False, blend=False, profile=False, lane_stats=False):
    if profile:
        import ctypes
        cuda = ctypes.WinDLL("nvcuda") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    lanes = []
    tokens = []
    engine.reset()
    for i, ids in enumerate(prompts):
        temp = 0.1 if blend and i % 2 else temperature
        first = engine.spec_begin(ids, temperature=temp, seed=100 + i, ignore_eos=True)
        tokens.append([first])
        lanes.append(engine.seq_park() if i + 1 < len(prompts) else None)
    count = 0
    widths = Counter()
    layouts = Counter()
    anchors = Counter()
    rng = random.Random(42)
    normal = list(range(len(lanes)))
    durations = []
    for step in range(-8, steps):
        order = normal
        if churn and step >= 0 and step % 2:
            order = rng.sample(normal, len(normal))
        if step == 0:
            if profile and cuda.cuProfilerStart():
                raise RuntimeError("cuProfilerStart failed")
            start = time.perf_counter()
        t = time.perf_counter()
        blocks = engine.spec_step_lanes([lanes[i] for i in order] if churn else lanes)
        if step >= 0:
            durations.append((time.perf_counter() - t) * 1000)
            widths[engine.last_lane_block(0)] += 1
            if blend or lane_stats:
                layout = [engine.last_lane_block(z) for z in normal]
                layouts[(min(layout), max(layout))] += 1
                if lane_stats:
                    anchors[layout.count(1)] += 1
        for i, block in zip(order, blocks, strict=True):
            tokens[i].extend(block)
            if step >= 0:
                count += len(block)
    elapsed = time.perf_counter() - start
    if profile and cuda.cuProfilerStop():
        raise RuntimeError("cuProfilerStop failed")
    if blend:
        print(f"steps by min/max block={dict(layouts)}", end="  ")
    if lane_stats:
        print(f"steps by anchor-only workers={dict(sorted(anchors.items()))}", end="  ")
    durations.sort()
    rows = sum(engine.last_lane_block(z) for z in range(len(lanes)))
    for area in lanes[:-1]:
        engine.seq_drop(area)
    digest = hashlib.sha256(repr(tokens).encode()).hexdigest()[:16]
    prefix = hashlib.sha256(repr([seq[:steps] for seq in tokens]).encode()).hexdigest()[:16]
    print(f"{len(lanes):2} workers  {rows:3} rows (last step)  {count / elapsed:7.1f} tok/s  "
          f"{1000 * elapsed / steps:6.2f} ms/step  {count} tokens  full={digest} prefix={prefix} "
          f"steps by first lane block={dict(sorted(widths.items()))} "
          f"p50={durations[steps // 2]:.2f} p95={durations[int(steps * .95)]:.2f} "
          f"max={durations[-1]:.2f} ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local Qwen4 GGUF")
    parser.add_argument("--workers", nargs="+", type=int, default=[4, 8, 16, 24, 32])
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--context-budget", type=int,
                        help="Split this many prompt tokens evenly across workers using independent synthetic filler")
    parser.add_argument("--max-tokens", type=int, default=65536, help="Shared KV capacity")
    parser.add_argument("--prefill-chunk", type=int, default=768)
    parser.add_argument("--lane-stats", action="store_true", help="Count anchor-only workers on each measured step")
    parser.add_argument("--profile", action="store_true", help="Mark measured steps for Nsight cudaProfilerApi capture")
    parser.add_argument("--churn", action="store_true",
                        help="Alternate the usual layout with seeded lane permutations to stress graph eviction")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--workload", choices=["mixed", "json", "switch", "blend"], default="mixed",
                        help="blend interleaves mixed prompts and JSON at T=0.1. switch runs mixed, greedy JSON, then mixed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-draft", action="store_true")
    mode.add_argument("--mtp", metavar="GGUF", help="Standalone MTP file or 'builtin' for the target GGUF")
    parser.add_argument("--depth", type=int, help="Maximum MTP or DFlash draft depth")
    parser.add_argument("--batch-rows", help="Qwen4 verification budget (64..128 or auto)")
    args = parser.parse_args()
    if args.steps < 1 or not all(1 <= n <= 32 for n in args.workers):
        parser.error("Use positive steps and 1 to 32 workers")
    if args.context_budget is not None and not 0 < args.context_budget < args.max_tokens:
        parser.error("--context-budget must be positive and leave space in --max-tokens for generated tokens")
    os.environ["MAX_SEQS"] = str(max(args.workers))
    if args.batch_rows is not None:
        if args.batch_rows != "auto" and args.batch_rows not in {str(i) for i in range(64, 129)}:
            parser.error("Use --batch-rows 64..128 or auto")
        os.environ["QWEN4_BATCH_ROWS"] = args.batch_rows
    model = args.model or qwen4_model()
    if args.depth is not None and (args.no_draft or not 1 <= args.depth <= 7):
        parser.error("Use --depth 1..7 with a drafter")
    if args.mtp:
        draft = str(model) if args.mtp == "builtin" else args.mtp
    else:
        draft = None if args.no_draft else qwen4_drafts(model, kind="dflash")
    if not draft and not args.no_draft:
        parser.error("DFlash 2 checkpoint missing")
    kind = "none" if args.no_draft else "mtp" if args.mtp else "dflash"
    depth = args.depth or (3 if args.mtp else 7)
    os.environ["QWEN4_SPEC"] = "none" if args.no_draft else f"{kind}:{depth}"
    print(f"Drafter {os.environ['QWEN4_SPEC']}  {draft or ''}", flush=True)
    tok = Tokenizer(qwen4_model_dir(model) if Path(model).is_dir() else gguf_model_dir(model))
    tasks = ["Write Python code for", "Explain the history of", "Write a short story about",
             "List practical applications of"]
    topics = ["a weather station", "a chess engine", "space travel", "a train network",
              "ocean exploration", "a library catalog", "a telescope", "a music synthesizer"]
    texts = [f"{task} {topic}." for topic in topics for task in tasks]
    json_texts = [f'Output only a JSON array with 200 objects. Start with {{"id":{i},"active":true}} '
                  'and increase the id by one each time. Keep active true.' for i in range(32)]
    workloads = ["mixed", "json", "mixed"] if args.workload == "switch" else [args.workload]
    sources = {"mixed": texts, "json": json_texts,
               "blend": [json_texts[i] if i % 2 else texts[i // 2] for i in range(32)]}
    prompts = {w: [tok.prompt_ids([{"role": "user", "content": text}])
                   for text in sources[w]] for w in set(workloads)}
    engine = Engine(model, max_tokens=args.max_tokens, prefill_chunk=args.prefill_chunk, kv_dtype="nvfp4", draft=draft)
    try:
        for n in args.workers:
            for w in workloads:
                batch = prompts[w][:n]
                if args.context_budget:
                    length = args.context_budget // n
                    if length < max(map(len, batch)):
                        parser.error("--context-budget is too small for the prompts")
                    batch = [random.Random(42 + i).choices(range(100, 30000), k=length - len(ids)) + ids
                             for i, ids in enumerate(batch)]
                    print(f"prompt tokens per lane={length}", flush=True)
                temperature = 0 if args.workload == "switch" and w == "json" else args.temperature
                print(f"{w} T={temperature}", end="  ")
                run(engine, batch, args.steps, temperature, args.churn, w == "blend", args.profile,
                    args.lane_stats)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
