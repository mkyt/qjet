"""Engine tests of Muse Glimmer 1.5 30B (libglimmer) that need the weights: the speculative steps against plain
decoding, the lookup extension, parked sequences, the prefix cache and batched steps. Every check compares the engine
with itself run another way (plain decode, uninterrupted, uncached, one sequence alone), so a pass means the paths
agree token for token, greedy and sampled (each row's token is drawn with its position's key).

Suites (--suites, comma-separated; default all):
  spec    spec_step with the DFlash 2 drafter == plain decode (forward_sample), greedy and temperature 1.0, on three
          prompts of bench/golden/glimmer-spec-prompts.json
  extend  the lookup extension (GLIMMER_SPEC_EXTEND, verify rows past the drafter's 16 on repeated text) == plain
          decode on a file rewrite (scripts/bench_spec.py's "edit"), greedy and sampled; the same tokens after other
          sequences ran
  park    a speculative sequence parked mid-answer while another runs, then resumed == uninterrupted
  ckpt    a request resuming from a checkpoint (prefix_begin) == the same request continuing the held sequence;
          checkpoint plans with nearby positions (rounded down to 64) give the same tokens
  lanes   batched steps (spec_step_lanes) over MAX_SEQS sequences == each alone: greedy, sampled, a lane with
          logprobs (verified one token at a time), settings per lane with steps of some lanes or one between them

    docker compose --profile dev run --rm dev python scripts/glimmer_test.py [--suites spec,lanes] [--n 128]

The weights are the tested checkpoint and its drafter (scripts/download_weights.py --weights glimmer).
"""

import argparse
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "engine/python"), str(ROOT)]
os.environ.setdefault("MAX_SEQS", "8")
os.environ.setdefault("STATE_HOST_CACHE", "2")

EOS = (200001, 200008)  # <|end_of_text|>, <|eot|>
SUITES = ("spec", "extend", "park", "ckpt", "lanes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--n", type=int, default=128, help="tokens per sequence (extend: 600)")
    ap.add_argument("--kv-dtype", default="int8")
    ap.add_argument("--weights", default="glimmer", help="the checkpoint, or a GGUF (ORG/NAME:QUANT)")
    args = ap.parse_args()
    suites = args.suites.split(",")
    for s in suites:
        if s not in SUITES:
            sys.exit(f"unknown suite {s} ({', '.join(SUITES)})")

    from q27lib import Engine
    from qjet.checkpoints import GLIMMER_DFLASH2
    from qjet.paths import engine_target, snapshot

    mdir = engine_target(args.weights)
    eng = Engine(mdir, max_tokens=16384, prefill_chunk=4096, kv_dtype=args.kv_dtype, draft=snapshot(*GLIMMER_DFLASH2))
    prompts = json.loads((ROOT / "bench/golden/glimmer-spec-prompts.json").read_text())
    N = args.n
    failed = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            failed.append(what)

    def plain(ids, n, **s):
        eng.reset()
        t = eng.forward_sample(ids, **s)
        out = [t]
        while len(out) < n and t not in EOS:
            t = eng.forward_sample([t], **s)
            out.append(t)
        return out

    def run(n, out, steps=0):
        while len(out) < n and out[-1] not in EOS:
            out += eng.spec_step(ahead=False)
            steps += 1
        return out, steps

    def spec(ids, n, **s):
        eng.reset()
        return run(n, [eng.spec_begin(ids, max_new=n, **s)])

    samplings = (("greedy", {}), ("T1", {"temperature": 1.0, "seed": 7}))

    if "spec" in suites:
        for name in ("ja-essay", "code-py", "math"):
            for tag, s in samplings:
                a = plain(prompts[name], N, **s)
                b, steps = spec(prompts[name], N, **s)
                check(b[:N] == a, f"spec {name} {tag}: == plain decode ({len(a)} tokens, {steps} steps)")

    if "extend" in suites:
        from bench_spec import PROMPTS
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(mdir)
        ids = tok.apply_chat_template([{"role": "user", "content": PROMPTS["edit"]}], add_generation_prompt=True,
                                      reasoning_effort="low")
        ids = list(ids["input_ids"]) if not isinstance(ids, list) else list(ids)
        # (straight into the reasoning, the answer rewrites the file: the extension's case)
        ids += tok.encode(" to=self", add_special_tokens=False) + [tok.convert_tokens_to_ids("<|message|>")]
        n = max(N, 600)
        for tag, s in samplings:
            a = plain(ids, n, **s)
            b, steps = spec(ids, n, **s)
            check(b[:n] == a, f"extend edit {tag}: == plain decode ({len(a)} tokens, {steps} steps, "
                              f"{(len(b) - 1) / max(steps, 1):.1f} tokens a step)")
        # The extension's rows depend on the running sequence's ids alone, not on the sequences before it (its index
        # is shared): the same request gives the same tokens after other ones ran.
        h1, _ = spec(ids, n)
        for name in ("code-py", "math"):
            spec(prompts[name] * 2, N)
        h2, _ = spec(ids, n)
        check(h1 == h2, f"extend edit: the same tokens after other sequences ran ({len(h1)} tokens)")

    if "park" in suites:
        A, B = prompts["math"], prompts["code-py"]
        ref, s_ref = spec(A, 2 * N)
        eng.reset()
        a, s1 = run(N // 2, [eng.spec_begin(A, max_new=2 * N)])
        area = eng.seq_park()
        run(N, [eng.spec_begin(B, max_new=N)])
        eng.seq_swap(area)
        a, s2 = run(2 * N, a, s1)
        eng.seq_drop(area)  # (B's state)
        check(a[:2 * N] == ref[:2 * N], f"park: resumed == uninterrupted ({s2} steps, uninterrupted {s_ref})")

    if "ckpt" in suites:
        A, B = prompts["math"], prompts["code-py"]
        ref, _ = spec(A, N + 80)
        head, full = A + ref[:N - 20], A + ref[:N]

        def through(displace):
            """head's prompt, then the rest of full's: on the held sequence (the reference), or after another prompt
            ran, resumed from head's checkpoint (prefix_begin resets the engine: it resumes only from checkpoints)."""
            eng.reset()
            n0 = eng.prefix_begin(head)
            eng.spec_begin(head[n0:], max_new=1)
            if displace:
                eng.checkpoint()
                n1 = eng.prefix_begin(B)
                eng.spec_begin(B[n1:], max_new=1)
                cached = eng.prefix_begin(full, spec=True)
            else:
                cached = len(head)
            return cached, run(80, [eng.spec_begin(full[cached:], max_new=80)])[0][:80]

        held_at, d = through(False)
        cached, c = through(True)
        check(cached == held_at == len(head) and c == d,
              f"ckpt: resumed from the checkpoint ({cached} of {len(full)} tokens) == the held sequence ({held_at})")
        # Checkpoint positions are rounded down to 64 (they cut the prompt's chunks): two plans with nearby positions,
        # the second resumed from the first's checkpoint, give the same tokens (the server's plans vary with history).
        C = prompts["ja-essay"]
        b = (len(C) - 4) // 64 * 64
        outs = []
        for at in ([b + 1, len(C) - 2], [b + 3]):
            eng.reset()
            got = eng.prefix_begin(C, at=at)
            outs.append((got, run(N, [eng.spec_begin(C[got:], max_new=N)])[0][:N]))
        check(outs[0][0] == 0 and outs[1][0] == b and outs[0][1] == outs[1][1],
              f"ckpt: a plan at {b + 1} and one at {b + 3} (resumed from {outs[1][0]}) give the same tokens")

        # A prompt parked part-way keeps its plan: the checkpoint past the point where another request took over is saved.
        L = prompts["code-py"] * 3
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
        names = [list(prompts)[i % len(prompts)] for i in range(eng.max_lanes)]

        def opts(i, samp, lp):
            o = dict(temperature=1.0, seed=11 + i) if samp else {}
            if samp == 2:  # (settings of their own)
                o.update((dict(top_k=5), dict(temperature=0.0), dict(temperature=0.7, top_p=0.8), dict(top_k=64, min_p=0.02))[i % 4])
            if lp and i == 1:
                o["logprobs"] = 2
            return o

        for samp, lp in ((0, False), (1, False), (2, False), (1, True)):
            ids = [prompts[nm][:300 + 40 * i] for i, nm in enumerate(names)]
            ref = [spec(p, N, **opts(i, samp, lp))[0][:N] for i, p in enumerate(ids)]
            eng.reset()
            outs, areas = [], []
            for i, p in enumerate(ids):
                if i:
                    areas.append(eng.seq_park())
                outs.append([eng.spec_begin(p, max_new=N, **opts(i, samp, lp))])
            lanes = areas + [None]
            live, steps, t0 = list(range(len(lanes))), 0, time.time()
            while live:
                now = live
                if samp == 2 and steps % 5 == 3:  # (some of them, or the running one alone, between steps of all)
                    now = live[1:] or live
                elif samp == 2 and steps % 5 == 4 and lanes[live[-1]] is None:
                    now = live[-1:]
                elif samp == 2 and steps % 5 == 2 and len(live) > 1:
                    # Replay the same graph shape with different draft rings in each slot.
                    now = live[1:] + live[:1]
                new = [eng.spec_step()] if now == live[-1:] and lanes[now[0]] is None else \
                    eng.spec_step_lanes([lanes[z] for z in now])
                steps += 1
                for z, toks in zip(now, new):
                    outs[z] += toks
                live = [z for z in live if len(outs[z]) < N and outs[z][-1] not in EOS]
            for a in areas:
                eng.seq_drop(a)
            same = [o[:N] == r for o, r in zip(outs, ref)]
            tokens = sum(min(len(o), N) for o in outs)
            check(all(same), f"lanes {len(ids)} {('greedy', 'T1', 'mixed')[samp]}{' +logprobs lane' if lp else ''}: == alone "
                             f"{same} ({steps} batched steps, {tokens / (time.time() - t0):.0f} tok/s)")

    print("all passed" if not failed else f"{len(failed)} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
