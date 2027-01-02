"""What a model whose experts are split between VRAM and host RAM takes on this PC, before it loads (NemoChonk Nano:
its library has no planner). The engine gives the experts the VRAM that everything else leaves (experts.cc
split_experts) and pins the others in host RAM, so a longer context costs host RAM and speed instead of failing. The
sizes come from the model's file ([split] and the checkpoints' dense_gib and experts_gib), or for a GGUF the file does
not list, from its header. Standard library only: the configurator imports it.
"""

import bisect
import math
import os
import pathlib

import pc_ram

GIB = 1 << 30
# ggml's types by number: those of experts that the CPU computes (cpu_gguf.h; Q2_K to Q6_K, IQ1 to IQ4_XS, MXFP4), and of the
# other matrices beside which it does (step_gg.cuh; also F32, F16, Q4_0, Q8_0, IQ4_NL, BF16)
CPU_TYPES = {10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29, 39}
COPIES_GIB = 4  # NEMOCHONK_CPU_COPIES_GIB's default, and a copy's share of its expert's size (model.cc, experts.cc)
COPY_SHARE = 0.8
STEP_TYPES = CPU_TYPES | {0, 1, 2, 8, 20, 30}


def gguf_sizes(model, path):
    """{dense_gib, experts_gib, cpu_experts, format} of a GGUF from its header(s). The token embedding is in neither (the engine
    keeps it in host RAM); the MTP block's experts are in a file of their own."""
    from qjet import ggml, gguf_names, ggufmeta

    dense, experts, types, others = 0, 0, set(), set()
    first = pathlib.Path(path)
    for name in gguf_names.parts(first.name):
        for tensor, (t, shape) in ggufmeta.header(first.with_name(name))[1].items():
            n = ggml.size(t, math.prod(shape))
            if "_exps." in tensor:  # (as the engine keeps them: padded)
                experts += ggml.tiled_size(t, math.prod(shape))
                types.add(t)
            elif not tensor.startswith("token_embd."):
                dense, others = dense + n, others | ({t} if len(shape) > 1 else set())
    return {"dense_gib": dense / GIB, "experts_gib": experts / GIB + model["split"]["mtp_experts_gib"],
            "cpu_experts": types <= CPU_TYPES and others <= STEP_TYPES, "format": "gguf"}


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
      vram: {what: bytes} of device,
      ram: {need, most, parts, total, available, short}: need is the host RAM the engine must find free to start; most
           what it takes at most once the prefix cache is full (parts: {what: bytes}; the optional ones stay smaller where
           the RAM does not hold them, and most counts that); short is None,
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
    kv_ram = float(env.get("QJET_KV_RAM_GIB") or 0)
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
    most = None if total is None else total / GIB - pc_ram.SYSTEM_RAM[pc_ram.platform()]  # (what an idle PC has free)
    # (as the engine: shorter passes leave the experts more VRAM when host RAM is short)
    while most is not None and chunk >= 8192 and place(chunk)[2] + split["server_ram_gib"] > most:
        chunk //= 2
    room, vram, need = place(chunk)
    if room < 0:
        return {"error": f"not enough VRAM: {-room:.1f} GiB short of what the model needs besides its experts"}
    rest = c["experts_gib"] - vram
    # (what the GPU reads: the experts, the token embedding, the prefix cache, the vision tower)
    pinned = rest + spare + split["embedding_gib"] + cache + (split["vision_gib"] if settings["vision"] == "host" else 0)
    short, why = pc_ram.shortage(need, pinned, ram)
    copies = env.get("NEMOCHONK_CPU_COPIES_GIB")
    parts = {"experts": rest + (spare if rest > 1e-6 else 0),
             "experts' copies for the CPU": min(float(copies or COPIES_GIB), COPY_SHARE * rest) if cpu and gguf else 0,
             "KV cache": kv_ram if cache > 0 else 0, "prefix cache states": cache,
             "vision tower": split["vision_gib"] if settings["vision"] == "host" else 0,
             "token embedding and engine": split["ram_gib"]}
    top = pc_ram.at_most(need - reserve, sum(parts.values()), reserve, total)
    pools = {"weights": c["dense_gib"] + vram, "kv": kv, "state": states, "activations": buffers_gib(split, chunk, gguf)}
    device = sum(pools.values())
    b = lambda gib: int(gib * GIB)  # noqa: E731
    return {"max_tokens": ctx, "kv_tokens": pool, "budget": b(settings.get("vram_budget_gib") or free / GIB - split["margin_gib"]),
            "device": b(device), "fits": short != "total", "pools": {k: b(v) for k, v in pools.items()},
            "host": b(need - reserve), "experts": {"all": b(c["experts_gib"]), "vram": b(vram), "ram": b(rest)}, "pass": chunk,
            "vram": {"experts": b(vram), "other weights": b(c["dense_gib"]), "KV cache": b(kv), "buffers": b(states + pools["activations"])},
            "tok_s": None if settings.get("spec") == "none" else speed(c, rest),
            "ram": {"need": b(need), "most": b(top), "parts": {k: b(v) for k, v in parts.items() if v}, "total": total, "available": available,
                    "short": short, "why": why, "hint": pc_ram.ram_hint() if short else None}}
