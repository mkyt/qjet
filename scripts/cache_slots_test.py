"""Prefix cache slots when host memory runs short (any model): q27_cache_grow returns 0 and the cache does with the
slots it has, none included; no request fails.

    docker compose --profile dev run --rm -e STATE_HOST_CACHE=2 dev python scripts/cache_slots_test.py \
        --model <directory or GGUF> [--slots 0]

--slots: how many slots are allocated before memory "runs out" (QJET_RAM_RESERVE_GIB raised above what the host has).
"""

import argparse
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine/python"), str(ROOT / "reference")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv-dtype", default="fp8")
    ap.add_argument("--slots", type=int, default=0)
    args = ap.parse_args()
    os.environ.setdefault("STATE_HOST_CACHE", "2")
    os.environ.setdefault("CHECKPOINT_INTERVAL", "1024")
    os.environ.setdefault("MAX_SEQS", "2")

    from q27lib import Engine

    eng = Engine(args.model, max_tokens=4096, prefill_chunk=1024, kv_dtype=args.kv_dtype)
    failed = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            failed.append(what)

    if args.slots:
        check(eng.cache_grow(args.slots) == args.slots, f"{args.slots} slots allocated")
    os.environ["QJET_RAM_RESERVE_GIB"] = "100000"
    check(eng.cache_grow(1) == 0, "no memory: cache_grow returns 0")
    ids = [1000 + i % 997 for i in range(700)]

    def answer(prompt):
        cached = eng.prefix_begin(prompt, at=[320, 640], spec=False)
        out = [eng.forward_sample(prompt[cached:], 0.0, 1, 1.0)]
        while len(out) < 8:
            out.append(eng.forward_sample([out[-1]], 0.0, 1, 1.0))
        return cached, out

    _, first = answer(ids)
    eng.checkpoint()
    area = eng.seq_park()
    eng.seq_suspend(area)  # (saves a checkpoint of the parked sequence)
    # The next turn resumes the last checkpoint (the prompt and the answer but its last token), if a slot held it.
    cached, _ = answer(ids + first + ids[:100])
    check(cached == (len(ids) + len(first) - 1 if args.slots else 0), f"next turn: {cached} tokens cached")
    _, again = answer(ids)
    st = eng.cache_stats()
    check(again == first, "the same request again: the same tokens")
    check(st["slots_allocated"] == args.slots and st["checkpoints"] <= args.slots,
          f"{st['slots_allocated']} slots, {st['checkpoints']} checkpoints, {st['evicted']} evicted")
    eng.close()
    print("ALL OK" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
