"""Engine tests of NemoChonk Nano 95B A7B (libnemochonk) that need the weights. Every check compares the engine with
itself run another way, token for token, greedy and sampled (each token is drawn with its position's key).

Suites (--suites, comma-separated; default all):
  spec    spec_step with the MTP block's drafts == plain decode (forward_sample); tokens per step, tokens/s
  park    a sequence parked mid-answer while another runs, then resumed == uninterrupted
  ckpt    a request resuming from a checkpoint (prefix_begin) == the same request continuing the held sequence;
          and from checkpoints inside a prompt's pass == the prompt from its start
  lanes   batched steps (spec_step_lanes) of 2 .. MAX_SEQS sequences == each alone

    docker compose --profile dev run --rm dev python scripts/nemochonk_test.py --model <directory or GGUF> [--suites ...]

Weights load once; --graph-check also compares the captured steps with uncaptured ones (NEMOCHONK_GRAPH=0).
"""

import argparse
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine/python"), str(ROOT / "reference")]
os.environ.setdefault("MAX_SEQS", "8")
os.environ.setdefault("STATE_HOST_CACHE", "0.2")
EOS = 2
# "Write a CSV table with the columns n, name, group and n*7 for n = 1 to 60: the name is row_n, the group cycles through
# red, green and blue. Only the table." (reasoning_effort none): the steps continue its rows (NEMOCHONK_LOOKUP)
TABLE = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 19011, 23665, 37, 3, 19089, 1263, 62756, 5687, 1724, 1327,
         18733, 1309, 1044, 2715, 1044, 5160, 1413, 1309, 1042, 1055, 1476, 1309, 1354, 1032, 1049, 1376, 1032, 2385, 1058,
         1327, 2715, 1460, 7117, 3213, 1044, 1327, 5160, 30524, 4700, 6309, 1044, 16080, 1413, 18677, 1046, 21434, 1327,
         5687, 1046, 4]
SUITES = ("spec", "park", "ckpt", "lanes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--n", type=int, default=96, help="tokens per sequence")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--kv-dtype", default="fp8", choices=["fp8", "fp8k_nvfp4v", "nvfp4"])
    ap.add_argument("--graph-check", action="store_true")
    args = ap.parse_args()
    suites = args.suites.split(",")
    if set(suites) - set(SUITES):
        sys.exit(f"suites: {', '.join(SUITES)}")

    from q27lib import Engine

    t0 = time.time()
    eng = Engine(args.model, max_tokens=args.max_tokens, prefill_chunk=args.prefill_chunk, kv_dtype=args.kv_dtype)
    mem = eng.device_memory()
    print(f"loaded in {time.time() - t0:.0f} s, {mem['free'] / 2**30:.2f} GiB of VRAM free", flush=True)
    prompts = {}
    for line in open(ROOT / "bench/golden/prompts-nemochonk.jsonl"):
        r = json.loads(line)
        prompts[r["name"]] = r["ids"]
    N, failed = args.n, []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            failed.append(what)

    def same(a, b):
        k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return "" if a == b else f" (first difference at token {k})"

    def plain(ids, n, **s):
        eng.reset()
        out = [eng.forward_sample(ids, **s)]
        t = time.time()
        while len(out) < n and out[-1] != EOS:
            out.append(eng.forward_sample([out[-1]], **s))
        return out, (len(out) - 1) / max(time.time() - t, 1e-9)

    def run(n, out):
        steps, t, n0 = 0, time.time(), len(out)
        while len(out) < n and out[-1] != EOS:
            out += eng.spec_step(ahead=False)
            steps += 1
        return out, steps, (len(out) - n0) / max(time.time() - t, 1e-9)

    def spec(ids, n, **s):
        eng.reset()
        return run(n, [eng.spec_begin(ids, max_new=n, **s)])

    samplings = (("greedy", {}), ("T1", {"temperature": 1.0, "seed": 7}))
    names = ("ja-prose-512", "code-python-512", "en-prose-512", "code-cpp-512")

    if "spec" in suites:
        for name, ids, n in [(k, prompts[k], N) for k in names[:3]] + [("table", TABLE, 8 * N)]:
            for tag, s in samplings:
                a, ra = plain(ids, n, **s)
                b, steps, rb = spec(ids, n, **s)
                check(b == a, f"spec {name} {tag}: == plain{same(b, a)}; {len(a)} tokens, {(len(b) - 1) / max(steps, 1):.2f} "
                              f"a step, {ra:.0f} -> {rb:.0f} tok/s")
        if args.graph_check:
            a, *_ = spec(prompts[names[0]], N)
            eng.configure(NEMOCHONK_GRAPH="0")
            b, *_ = spec(prompts[names[0]], N)
            eng.configure(NEMOCHONK_GRAPH="1")
            check(a == b, f"graphs == uncaptured steps{same(a, b)}")

    if "park" in suites:
        A, B = prompts[names[0]], prompts[names[1]]
        ref = spec(A, N)[0]
        eng.reset()
        a = run(N // 2, [eng.spec_begin(A, max_new=N)])[0]
        area = eng.seq_park()
        run(N // 2, [eng.spec_begin(B, max_new=N)])
        eng.seq_swap(area)
        a = run(N, a)[0]
        eng.seq_drop(area)
        check(a == ref, f"park: resumed == uninterrupted{same(a, ref)}")

    if "ckpt" in suites:
        A, B = prompts[names[0]], prompts[names[1]]
        ref = spec(A, N)[0]
        full = A + ref[:N // 2 + 8]
        outs = []
        for displace in (False, True):
            eng.reset()
            n0 = eng.prefix_begin(A)
            got = run(N // 2, [eng.spec_begin(A[n0:], max_new=N)])[0]
            held = len(A) + len(got) - 1
            if displace:
                eng.checkpoint()
                eng.spec_begin(B[eng.prefix_begin(B):], max_new=1)
                held = eng.prefix_begin(full)
            outs.append((held, run(N // 2, [eng.spec_begin(full[held:], max_new=N // 2)])[0]))
        check(outs[0] == outs[1], f"ckpt: resumed from the checkpoint ({outs[1][0]} of {len(full)} tokens) == the held "
                                  f"sequence ({outs[0][0]}){same(outs[1][1], outs[0][1])}")

        # Checkpoints inside a pass: its layers' states after the chunks that end there
        long = [t for n in names[:4] for t in prompts[n]] * 2
        cuts = [704, 1984, 2048 + 640]
        tails = [prompts[names[1]][:n] for n in (40, 300, 700)]
        fresh = []
        for at, tail in zip(cuts, tails):
            eng.reset()
            fresh.append(run(48, [eng.spec_begin(long[:at] + tail, max_new=48)])[0])
        whole = spec(long, 48)[0]
        n0 = eng.prefix_begin(long, cuts)
        check(run(48, [eng.spec_begin(long[n0:], max_new=48)])[0] == whole, f"ckpt: {len(long)} tokens with checkpoints inside == without")
        for at, tail, want in zip(cuts, tails, fresh):
            n0 = eng.prefix_begin(long[:at] + tail)
            got = run(48, [eng.spec_begin((long[:at] + tail)[n0:], max_new=48)])[0]
            check(n0 == at and got == want, f"ckpt: resumed inside the pass (at {n0} of {at}) == from the start{same(got, want)}")

        # A prompt parked part-way keeps its plan: the checkpoint past the point where another request took over is saved.
        L = prompts[names[2]] * 3
        at = len(L) // 64 * 64 - 64
        eng.reset()
        n0 = eng.prefix_begin(L, at=[at])
        eng.forward_sample(L[n0:n0 + 128])
        area = eng.seq_park()
        eng.forward_sample(B[:64])
        eng.seq_swap(area)
        eng.forward_sample(L[n0 + 128:])
        eng.seq_drop(area)
        eng.reset()
        got = eng.prefix_begin(L)
        check(n0 + 128 < at and got == at, f"ckpt: a prompt parked at {n0 + 128} saves its planned checkpoint ({got} of {at})")

    if "lanes" in suites:
        for lanes_n, samp in ((2, False), (eng.max_lanes, False), (eng.max_lanes, True)):
            opts = [dict(temperature=1.0, seed=11 + i) if samp else {} for i in range(lanes_n)]
            if samp:
                opts[1]["logprobs"] = 2  # (one row a step)
            ids = [prompts[names[i % 4]][:200 + 40 * i] for i in range(lanes_n)]
            ref = [spec(p, N, **o)[0] for p, o in zip(ids, opts)]
            eng.reset()
            outs, areas = [], []
            for i, p in enumerate(ids):
                if i:
                    areas.append(eng.seq_park())
                outs.append([eng.spec_begin(p, max_new=N, **opts[i])])
            lanes, live, steps, t = areas + [None], list(range(lanes_n)), 0, time.time()
            while live:
                for z, toks in zip(live, eng.spec_step_lanes([lanes[z] for z in live])):
                    outs[z] += toks
                steps += 1
                live = [z for z in live if len(outs[z]) < N and outs[z][-1] != EOS]
            dt = time.time() - t
            for a in areas:
                eng.seq_drop(a)
            bad = [f"lane {z}{same(o, r)}" for z, (o, r) in enumerate(zip(outs, ref)) if o != r]
            check(not bad, f"lanes {lanes_n} {'T1' if samp else 'greedy'}: == alone {bad or ''} ({steps} steps, "
                           f"{sum(map(len, outs)) / dt:.0f} tok/s)")

    print("all passed" if not failed else f"{len(failed)} failed", flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
