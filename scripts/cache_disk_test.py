"""The prefix cache on disk (q27_cache_disk), for any of the models: a second engine continues a conversation from the
file the first one wrote, with the tokens of the first one's own checkpoint and of a run without any cache; the size
limit, the time limit, files that cannot be used, and what a second save writes.

    docker compose --profile dev run --rm -e STATE_HOST_CACHE=1 dev python scripts/cache_disk_test.py --weights WEIGHTS

WEIGHTS as the server's (gdnfp4, glimmer, nemochonk, unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL ...). Loads the weights twice.
With KV_POOL_TOKENS=32768 QJET_KV_RAM_GIB=2 --tokens 32400 --other 6000 (gdnfp4) the pool holds one conversation: the
other's checkpoints are in host RAM when they are saved and when they are continued.
"""

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("engine/python", ".", "frontend")]
PROMPTS = {"qwen3_5": "prompts.jsonl", "qwen4_moe": "prompts.jsonl", "muse_glimmer": "glimmer-spec-prompts.json",
           "nemochonk": "prompts-nemochonk.jsonl"}


def texts(family):
    raw = (ROOT / "bench/golden" / PROMPTS[family]).read_text(encoding="utf-8")
    if family == "muse_glimmer":
        return list(json.loads(raw).values())
    return [json.loads(line)["ids"] for line in raw.splitlines()]


def opener(weights, kv_dtype=None, max_tokens=32768):
    """(the model's registry entry, a function that opens its engine with the drafter the server would take)."""
    import launch
    import models
    from qjet.paths import gguf_path

    m = launch.model_of(weights)
    env = {}
    model, draft = m.engine_files(weights, launch.model_dir(weights), gguf_path(weights), m.default_spec(launch.downloaded), env)
    for k, v in env.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    from q27lib import Engine

    def engine():
        t0 = time.time()
        e = Engine(model, max_tokens=max_tokens, prefill_chunk=m.prefill_chunk(model),
                   kv_dtype=kv_dtype or models.of(m.family).defaults["engine.kv_dtype"], draft=draft)
        print(f"loaded in {time.time() - t0:.1f} s", flush=True)
        return e

    return m, engine


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="gdnfp4")
    ap.add_argument("--tokens", type=int, default=12000, help="length of the long conversation")
    ap.add_argument("--other", type=int, default=3000, help="length of the other conversation")
    ap.add_argument("--n", type=int, default=64, help="tokens generated to compare")
    ap.add_argument("--kv-dtype")
    ap.add_argument("--dir", help="where the files go (default: a temporary folder)")
    args = ap.parse_args()
    os.environ.setdefault("STATE_HOST_CACHE", "1")
    os.environ.setdefault("Q27_DETERMINISTIC", "1")  # (Qwen3.8-27B: a resumed request's tokens do not depend on its cuts)

    m, engine = opener(args.weights, args.kv_dtype)
    failed = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            failed.append(what)

    all_ids = texts(m.family)
    pool = [t for ids in all_ids for t in ids]
    pool = pool * (2 * args.tokens // len(pool) + 1)
    A = pool[:args.tokens]                           # the long conversation
    B = pool[args.tokens // 2:][:args.other]         # another
    tail = pool[args.tokens // 3:][:200]             # the next message
    tmp = tempfile.TemporaryDirectory(dir=args.dir)
    path = pathlib.Path(tmp.name) / "cache" / "a.qjc"
    MIB = 1 << 20

    def run(eng, ids, cut=None, cache=True):
        """(cached tokens, n greedy tokens, seconds to the first) of ids; cache=False: without the prefix cache."""
        t0 = time.time()
        if cache:
            cached = eng.prefix_begin(ids, at=[cut] if cut else [], spec=eng.has_draft)
        else:
            cached = eng.reset() or 0
        if eng.has_draft:
            out = [eng.spec_begin(ids[cached:], max_new=args.n, ignore_eos=True)]
            t = time.time() - t0
            while len(out) < args.n and (step := eng.spec_step()):
                out += step
        else:
            out = [eng.forward_sample(ids[cached:])]
            t = time.time() - t0
            while len(out) < args.n:
                out.append(eng.forward_sample([out[-1]]))
        return cached, out[:args.n], t

    e = engine()
    check(e.cache_disk(path, 8) == 0, "no file yet: no checkpoints")
    check(e.cache_disk_save() == 0 and not path.exists(), "nothing to save: no file")
    first = run(e, A)
    e.checkpoint()
    held = e.pos
    A2 = A + first[1][:held - len(A)] + tail
    run(e, B, cut=2048)
    e.checkpoint()
    t0 = time.time()
    n = e.cache_disk_save()
    t_save = time.time() - t0
    size = path.stat().st_size
    check(n >= 2 and n == e.cache_stats()["checkpoints"], f"saved {n} checkpoints, {size / MIB:.0f} MiB in {t_save:.2f} s "
                                                         f"({size / MIB / 1024 / t_save:.2f} GiB/s)")
    if os.name != "nt":
        check(path.stat().st_mode & 0o077 == 0, "the file is the owner's only")
    stamp = path.stat().st_mtime_ns
    check(e.cache_disk_save() == n and path.stat().st_mtime_ns == stamp, "nothing new: not written again")
    ram = run(e, A2)
    check(ram[0] == held, f"continued from memory at {ram[0]} of {len(A2)} tokens")

    cold = run(e, A2, cache=False)

    small = path.with_name("small.qjc")
    e.cache_disk(small, size / 2 / (1 << 30))
    k = e.cache_disk_save()
    check(0 < k and small.stat().st_size <= size / 2 + MIB, f"half the size: {k} checkpoints, {small.stat().st_size / MIB:.0f} MiB")
    none = path.with_name("none.qjc")
    e.cache_disk(none, 0.0001)
    check(e.cache_disk_save() == 0 and not none.exists(), "no room for one: no file")
    e.cache_disk(none, 8)
    t0 = time.time()
    k = e.cache_disk_save(0.0)
    check(time.time() - t0 < 2, f"no time: {k} checkpoints, {time.time() - t0:.2f} s")
    check(not list(path.parent.glob("*.tmp")), "no temporary files left")
    e.close()

    e = engine()
    data = path.read_bytes()
    for name, bad in (("cut off", data[:-100]), ("another format", b"x" * 5000), ("empty", b""),
                      ("a damaged index", data[:-9] + bytes([data[-9] ^ 1]) + data[-8:])):
        p = path.with_name("bad.qjc")
        p.write_bytes(bad)
        check(e.cache_disk(p, 8) == 0, f"{name}: not used")
    del data
    check(e.cache_disk(path, 8) == n, f"opened: {n} checkpoints")
    check(e.cache_stats()["checkpoints"] == 0, "none in memory yet")
    disk = run(e, A2)
    check(disk[0] == held, f"continued from the disk at {disk[0]} of {len(A2)} tokens: first token after {disk[2]:.2f} s "
                           f"(memory {ram[2]:.2f} s, no cache {cold[2]:.2f} s)")
    check(disk[1] == ram[1], "the tokens as from memory")
    same = next((i for i, (x, y) in enumerate(zip(disk[1], cold[1])) if x != y), args.n)
    print(f"     (without a cache: the same for {same} of {args.n} tokens)")
    st = e.cache_stats()
    check(st["hits"] == 1 and st["cached_tokens"] == held, "counted as a hit")
    e.checkpoint()
    k = e.cache_disk_save()
    grown = path.stat().st_size - size
    slot = e.memory_report()["checkpoint_bytes"]
    check(k == n + 1, f"saved again: {k} checkpoints, {grown / MIB:+.0f} MiB (the first ones' pages once)")
    check(slot < grown < slot + 0.25 * (size - n * slot), "no page twice (a state, and a few pages)")
    again = run(e, A2)
    check(again[1] == ram[1], "continued once more from memory")
    e.close()
    tmp.cleanup()
    print(f"{len(failed)} failed" + "".join(f"\n  {f}" for f in failed) if failed else "ALL OK")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
