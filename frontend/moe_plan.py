"""What a model whose experts are split between VRAM and host RAM takes on this PC, before it loads (NemoChonk Nano:
its library has no planner). The engine gives the experts the VRAM that everything else leaves (experts.cc
split_experts) and pins the others in host RAM, so a longer context costs host RAM and speed instead of failing. The
sizes come from the model's file ([split] and the checkpoints' dense_gib and experts_gib), or for a GGUF the file does
not list, from its header. Standard library only: the configurator imports it.
"""

import bisect
import json
import math
import os
import pathlib

GIB = 1 << 30
WSL_HINT = 'By default WSL2 gets half of the PC\'s RAM: raise "memory" under [wsl2] in %UserProfile%\\.wslconfig, then run "wsl --shutdown"'
# Windows lets the GPU use at most half of the RAM (Task Manager's "Shared GPU memory"), pinned host memory included.
WINDOWS_PINNED = 0.5
# (bytes of a block, values in it) of the ggml types
BLOCKS = {0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32), 6: (22, 32), 7: (24, 32), 8: (34, 32), 10: (84, 256),
          11: (110, 256), 12: (144, 256), 13: (176, 256), 14: (210, 256), 15: (292, 256), 16: (66, 256), 17: (74, 256), 18: (104, 256),
          19: (50, 256), 20: (18, 32), 21: (110, 256), 22: (82, 256), 23: (136, 256), 29: (56, 256), 30: (2, 1), 39: (17, 32), 40: (36, 64), 43: (1, 1)}
MXFP4 = 39
# ggml's types by number: those of experts that the CPU computes (cpu_gguf.h; IQ2, IQ3, IQ4_XS), and of the other matrices
# beside which it does (step_gg.cuh; also F32, F16, Q8_0, Q4_K, BF16)
CPU_TYPES = {16, 17, 18, 21, 22, 23}
STEP_TYPES = CPU_TYPES | {0, 1, 8, 12, 30}


def host_memory():
    """(total, available) bytes of host RAM, None where unknown."""
    try:
        info = dict(line.split(":", 1) for line in pathlib.Path("/proc/meminfo").read_text(encoding="ascii").splitlines() if ":" in line)
        return int(info["MemTotal"].split()[0]) * 1024, int(info["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        pass
    if os.name != "nt":
        return None, None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "pf_total", "pf_avail", "v_total", "v_avail", "ext")]
    st = Status()
    st.length = ctypes.sizeof(Status)
    return (st.total, st.avail) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) else (None, None)


def platform():
    """Where the RAM this process sees is: "windows", "wsl" (WSL2's share of the PC's RAM, also in Docker Desktop's
    containers) or "linux"."""
    if os.name == "nt":
        return "windows"
    try:
        kernel = pathlib.Path("/proc/version").read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        kernel = ""
    return "wsl" if "microsoft" in kernel else "linux"


def ram_hint():
    """What gives more RAM where the server runs besides closing programs, or None."""
    return WSL_HINT if platform() == "wsl" else None


def too_little_ram(need, total, pinned):
    """Why a PC with total GiB of RAM cannot give need GiB of it, pinned of them for the GPU; None: it can. (An idle
    Windows keeps about 5 GiB for itself, Linux 2.)"""
    where = platform()
    if need > total - SYSTEM_RAM[where]:
        has = f"WSL2 has {total:.0f} GiB in all" if where == "wsl" else f"this PC has {total:.0f} GiB"
        return f"needs about {math.ceil(need)} GiB of free host RAM; {has}"
    if where == "windows" and pinned > total * WINDOWS_PINNED:
        return (f"needs about {math.ceil(pinned)} GiB of host RAM that the GPU reads; Windows allows half of the RAM for "
                f"that, {total * WINDOWS_PINNED:.0f} GiB on this PC")
    return None


SYSTEM_RAM = {"windows": 5, "wsl": 2, "linux": 2}


def gguf_sizes(model, path):
    """{dense_gib, experts_gib, cpu_experts, format} of a GGUF from its header(s). The token embedding is in neither (the engine
    keeps it in host RAM); the MTP block's experts are in a file of their own."""
    from qwen27b import ggufmeta

    dense, experts, types, others = 0, 0, set(), set()
    first = pathlib.Path(path)
    for name in ggufmeta.parts(first.name):
        for tensor, (t, shape) in ggufmeta.header(first.with_name(name))[1].items():
            size, values = BLOCKS[t]
            n = math.prod(shape) // values * size
            if "_exps." in tensor:
                experts, types = experts + n, types | {t}
            elif not tensor.startswith("token_embd."):
                dense, others = dense + n, others | ({t} if len(shape) > 1 else set())
    return {"dense_gib": dense / GIB, "experts_gib": experts / GIB + model["split"]["mtp_experts_gib"],
            "cpu_experts": types == {MXFP4} or (types <= CPU_TYPES and others <= STEP_TYPES), "format": "gguf"}


def sizes_of(model, weights, path=None):
    """The checkpoint of the model's file with its sizes; for weights it does not list, the GGUF's header (path), else
    the default checkpoint's sizes (a fine-tune in the release's format)."""
    listed = model["checkpoints"]
    known = next((c for c in listed if c["weights"] == weights and c.get("experts_gib")), None)
    if known:
        return known
    if path:
        return gguf_sizes(model, path)
    default = next(c for c in listed if c.get("default"))
    return {k: default[k] for k in ("dense_gib", "experts_gib", "mtp_experts_gib", "cpu_experts", "format")}


def with_dflash2(split, c, kv_bytes, own=False):
    """(split, checkpoint, KV bytes a token) with a DFlash 2 drafter: the engine leaves the MTP block out (a layer of
    experts and one of KV). own: another drafter than the tested one (model.draft_model), whose speed is not known."""
    factor, mtp = None if own else c.get("dflash2_speed"), c.get("mtp_experts_gib", split["mtp_experts_gib"])
    less = mtp - split["dflash2_dense_gib"]  # (host RAM it saves with the same settings)
    c = dict(c, dense_gib=c["dense_gib"] + split["dflash2_dense_gib"], experts_gib=c["experts_gib"] - mtp,
             speeds=[[ram - less, tok_s * factor] for ram, tok_s in c.get("speeds", ())] if factor else [])
    layers = split["kv_layers"]
    return dict(split, layers=split["layers"] - 1, state_gib=split["dflash2_state_gib"]), c, kv_bytes * (layers - 1) / layers


def buffers_gib(split, chunk, gguf):
    """VRAM of a prompt pass's buffers, linear between the lengths of the model's file, and of a step's."""
    rows = sorted((int(k), v) for k, v in split["gguf_buffers_gib" if gguf else "pass_buffers_gib"].items())
    other = split["gguf_other_gib" if gguf else "other_gib"]
    if chunk <= rows[0][0]:
        return rows[0][1] + other
    i = min(bisect.bisect_left([r[0] for r in rows], chunk), len(rows) - 1)
    (a, x), (b, y) = rows[i - 1], rows[i]
    return x + (y - x) * (min(chunk, b) - a) / (b - a) + other


def speed(checkpoint, ram_gib):
    """Decode tok/s with ram_gib of the experts in host RAM, between the measured points of the model's file (not past
    them); None where nothing was measured."""
    rows = sorted(checkpoint.get("speeds") or [])
    if len(rows) < 2 or not rows[0][0] - 1 <= ram_gib <= rows[-1][0] + 1:
        return None
    ram_gib = min(max(ram_gib, rows[0][0]), rows[-1][0])
    i = min(max(bisect.bisect_left([r[0] for r in rows], ram_gib), 1), len(rows) - 1)
    (a, x), (b, y) = rows[i - 1], rows[i]
    return x + (y - x) * (ram_gib - a) / (b - a)


def plan(model, settings, free, ram=(None, None), path=None, env=None):
    """The plan of settings (launch.Launch's) with `free` bytes of VRAM after the CUDA context and `ram` = (total,
    available) bytes of host RAM: the keys of the other models' plans (launch.plan_many) and
      experts: {all, vram, ram} bytes, pass: tokens of a prompt pass, tok_s: the measured decode speed or None,
      ram: {need, total, available, short}: need is the host RAM the engine must find free to start; short is None,
      "now" (other programs hold it) or "total" (this PC, or its WSL2, has too little: fits is False) with why and hint.
    or {"error"} when the VRAM is too little."""
    env = os.environ if env is None else env
    split, c = model["split"], sizes_of(model, settings["weights"], path)
    kv_bytes = model["kv_bytes_per_token"][settings.get("kv_dtype") or model["kv_dtypes"][0]]
    if settings.get("spec") == "dflash2":
        split, c, kv_bytes = with_dflash2(split, c, kv_bytes, bool(env.get("QJET_DRAFT_MODEL")))
    cpu, gguf = c.get("cpu_experts", False), c["format"] == "gguf"
    seqs, ctx = settings["max_seqs"], settings["max_tokens"]
    cache = float(env.get("STATE_HOST_CACHE") or 0)
    pool = max(ctx, int(env.get("KV_POOL_TOKENS") or 0) or ctx + (split["pool_more_tokens"] if seqs > 1 or cache > 0 else 0))
    kv, states = pool * kv_bytes / GIB, seqs * split["state_gib"]
    widest = c["experts_gib"] / split["layers"] / split["experts"]  # (about: a layer's experts differ in a GGUF)
    spare = split["spare_experts"] * widest if cpu else 0
    staging = 32 * widest + 1 / 16
    reserve = float(env.get("QJET_RAM_RESERVE_GIB") or 2)
    fixed_ram = split["ram_gib"] + (split["vision_gib"] if settings["vision"] == "host" else 0)
    total, available = ram

    def place(chunk):
        """(VRAM left for the experts, those in VRAM, host RAM that must be free), GiB, with prompt passes of chunk."""
        used = c["dense_gib"] + kv + states + buffers_gib(split, chunk, gguf)
        room = free / GIB - used - staging - float(env.get("NEMOCHONK_VRAM_MARGIN_GIB") or split["margin_gib"])
        if settings.get("vram_budget_gib"):
            room = min(room, settings["vram_budget_gib"] - used - staging)
        if room < c["experts_gib"]:
            room -= spare
        share = math.floor(max(0.0, min(1.0, room / c["experts_gib"])) * split["experts"]) / split["experts"]
        vram = c["experts_gib"] * share
        rest = c["experts_gib"] - vram
        return room, vram, fixed_ram + reserve + (rest + spare if rest > 1e-6 else 0)

    chunk = int(env.get("PREFILL_CHUNK") or 0) or split["pass_tokens"]
    most = None if total is None else total / GIB - SYSTEM_RAM[platform()]  # (what an idle PC has free)
    # (as the engine: shorter passes leave the experts more VRAM when host RAM is short)
    while most is not None and chunk >= 8192 and place(chunk)[2] + split["server_ram_gib"] > most:
        chunk //= 2
    room, vram, need = place(chunk)
    if room < 0:
        return {"error": f"not enough VRAM: {-room:.1f} GiB short of what the model needs besides its experts"}
    rest = c["experts_gib"] - vram
    short = why = None
    # (what the GPU reads: the experts, the token embedding, the prefix cache, the vision tower)
    pinned = rest + spare + split["embedding_gib"] + cache + (split["vision_gib"] if settings["vision"] == "host" else 0)
    if total is not None and (why := too_little_ram(need, total / GIB, pinned)):
        short = "total"
    elif available is not None and need > available / GIB:
        short, why = "now", f"needs about {math.ceil(need)} GiB of free host RAM; {available / GIB:.0f} GiB are free now"
    pools = {"weights": c["dense_gib"] + vram, "kv": kv, "state": states, "activations": buffers_gib(split, chunk, gguf)}
    device = sum(pools.values())
    b = lambda gib: int(gib * GIB)  # noqa: E731
    return {"max_tokens": ctx, "kv_tokens": pool, "budget": b(settings.get("vram_budget_gib") or free / GIB - split["margin_gib"]),
            "device": b(device), "fits": short != "total", "pools": {k: b(v) for k, v in pools.items()},
            "host": b(need - reserve), "experts": {"all": b(c["experts_gib"]), "vram": b(vram), "ram": b(rest)}, "pass": chunk,
            "tok_s": None if settings.get("spec") == "none" else speed(c, rest), "ram": {"need": b(need), "total": total, "available": available, "short": short, "why": why,
                                             "hint": ram_hint() if short else None}}
