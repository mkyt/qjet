"""KV pages in host memory (QJET_KV_RAM_GIB), for any of the models: more conversations than the KV pool holds, as an agent
and its subagents make them. Each resumes without a prefill, and with the tokens it had when it was continued at once;
also while another sequence is parked, and after every page went out and came back. Every page is back at the end.

    docker compose --profile dev run --rm dev python scripts/kv_offload_test.py --weights WEIGHTS

WEIGHTS as the server's (gdnfp4, glimmer, nemochonk, unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL ...). The pool is made small:
KV_POOL_TOKENS (40960), or MAX_TOKENS for a model whose pool it is (Qwen4-35B-A3B: 32768).
"""

import argparse
import os
import sys
import time

from cache_disk_test import opener, texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="gdnfp4")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--each", type=int, default=8000, help="tokens of a conversation")
    ap.add_argument("--n", type=int, default=32, help="tokens generated to compare")
    ap.add_argument("--kv-dtype")
    args = ap.parse_args()
    for k, v in (("KV_POOL_TOKENS", "40960"), ("QJET_KV_RAM_GIB", "4"), ("STATE_HOST_CACHE", "4"), ("MAX_SEQS", "2"),
                 ("Q27_DETERMINISTIC", "1")):  # (Qwen3.8-27B: a resumed request's tokens do not depend on its cuts)
        os.environ.setdefault(k, v)
    m, engine = opener(args.weights, args.kv_dtype, args.max_tokens)
    e = engine()
    failed = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            failed.append(what)

    def prefill(ids):
        """`ids` after the sequence, as the server runs them (the drafter's context stays valid); the next token."""
        return e.spec_begin(ids, max_new=1, ignore_eos=True) if e.has_draft else e.forward_sample(ids)

    def go_on(ids):
        """The next tokens of the sequence after `ids`."""
        if not e.has_draft:
            out = [e.forward_sample(ids)]
            while len(out) < args.n:
                out.append(e.forward_sample([out[-1]]))
            return out
        out = [e.spec_begin(ids, max_new=args.n, ignore_eos=True)]
        while len(out) < args.n and (step := e.spec_step()):
            out += step
        return out[:args.n]

    words = [t for ids in texts(m.family) for t in ids]
    words *= 3 * args.each // len(words) + 2
    st = e.cache_stats()
    room, root = st["pool_pages"] * 64, words[:2000 // 64 * 64 + 17]  # (the beginning they share)
    n = -(-room * 7 // 4 // (args.each - len(root)))
    talks = [(root + words[500 + i:])[:args.each - 37 * i] for i in range(n)]
    asks = [words[300 * i:][:130 + i] for i in range(n)]
    want = []
    for p, ask in zip(talks, asks):
        n0 = e.prefix_begin(p, at=[len(root)], spec=e.has_draft)
        prefill(p[n0:])
        e.checkpoint()
        want.append(go_on(ask))

    def again(turn):
        bad, t = [], time.time()
        for i, (p, ask) in enumerate(zip(talks, asks)):
            n0 = e.prefix_begin(p + ask, spec=e.has_draft)
            got = go_on((p + ask)[n0:])
            if n0 != len(p) or got != want[i]:
                bad.append(f"{i}: from {n0} of {len(p)}, {sum(a == b for a, b in zip(got, want[i]))} of {args.n} tokens the same")
        check(not bad, f"{turn}: {n} conversations of {sum(map(len, talks))} tokens in a pool of {room}, resumed == continued at "
                       f"once {'; '.join(bad)} ({(time.time() - t) / n * 1e3:.0f} ms each)")

    st = e.cache_stats()
    check(st["moved_to_ram"] > 0 and st["evicted"] == 0, f"{st['moved_to_ram']} pages moved to host memory, no checkpoint dropped")
    again("once")
    again("twice")
    # A sequence parked in the middle of its reply keeps its pages while the others' come and go.
    e.prefix_begin(talks[0] + asks[0], spec=e.has_draft)
    first = prefill(asks[0])
    area = e.seq_park()
    again("beside a parked sequence")
    e.reset()
    e.seq_unpark(area)
    held = go_on([first])
    e.prefix_begin(talks[0] + asks[0], spec=e.has_draft)
    alone = go_on([prefill(asks[0])])
    check(held == alone, "the parked sequence goes on as one that never stopped")
    e.reset()
    st = e.cache_stats()
    check(st["back_from_ram"] > 0 and st["free_pages"] + st["checkpoint_only_pages"] == st["pool_pages"],
          f"{st['moved_to_ram']} pages went, {st['back_from_ram']} came back, {st['ram_pages']} are there; every page of the pool is "
          f"free or a checkpoint's ({st['free_pages']} + {st['checkpoint_only_pages']} of {st['pool_pages']})")
    e.close()
    print(f"{len(failed)} failed" if failed else "ALL OK")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
