"""What Qwen4-35B-A3B takes on this PC, before it loads (its library has no planner): the engine gives the KV pool the VRAM
that everything else leaves (qwen4/memory.cc alloc_context), and lowers the context to it. The sizes come from the model's
file ([pool], measured from the engine's memory report, and the checkpoints' vram_gib), or for a GGUF the file does not
list, from its header. Standard library only, as moe_plan.py.
"""

import math
import os

import pc_ram

GIB, MIB = 1 << 30, 1 << 20


def weights_gib(model, weights, path=None):
    """(GiB of VRAM of the weights without a drafter, GiB of the n-gram table in host RAM) of a checkpoint the model's file
    lists, else from the GGUF's header (path), else the release's (a fine-tune in its format)."""
    pool, listed = model["pool"], model["checkpoints"]
    c = next((c for c in listed if c["weights"] == weights and c.get("vram_gib")), None)
    if c is None and path:
        from qjet import ggml, gguf_names, ggufmeta

        vram, table, first = pool["gguf_more_gib"] * GIB, 0, path
        for name in gguf_names.parts(first.name):
            kv, tensors = ggufmeta.header(first.with_name(name))
            arch = kv.get("general.architecture")
            if arch:  # (the MTP block is the last: a drafter, or left out)
                layers = kv[f"{arch}.block_count"] - kv.get(f"{arch}.nextn_predict_layers", 0)
            for tensor, (t, shape) in tensors.items():
                n = math.prod(shape)
                if tensor.startswith("per_layer_token_embd."):
                    table += ggml.size(t, n)
                elif not tensor.startswith("blk.") or int(tensor.split(".")[1]) < layers:
                    vram += ggml.tiled_size(t, n)
        return vram / GIB, table / GIB
    c = c or next(c for c in listed if c["format"] == "nvfp4")
    return c["vram_gib"], c.get("ngram_gib", pool["ngram_gib"])


def plan(model, settings, free, ram=(None, None), path=None, env=None):
    """The plan of settings (launch.Launch's) with `free` bytes of VRAM after the CUDA context and `ram` = (total,
    available) bytes of host RAM: the keys of the other models' plans (launch.plan_many) and ram as moe_plan.plan's; or
    {"error"} when the VRAM is too little."""
    env = os.environ if env is None else env
    gib = lambda k, default=0.0: float(env.get(k) or default)  # noqa: E731
    f, seqs, want = model["pool"], settings["max_seqs"], settings["max_tokens"] // 64 * 64
    chunk = int(env.get("PREFILL_CHUNK") or 0) or f["prefill_chunk"]
    vision = None if settings["vision"] in (None, "off") else settings["vision"]
    spec = "none" if settings.get("spec") == "none" else "mtp" if (env.get("QWEN4_SPEC") or "").startswith("mtp") else "dflash2"
    draft = f[spec]
    weights, table = weights_gib(model, settings["weights"], path)
    experts_ram = min(gib("QWEN4_EXPERTS_RAM_GIB"), weights - f["dense_gib"])
    kv_ram, lend = gib("QWEN4_KV_RAM_GIB"), gib("QWEN4_EXPERTS_LEND")

    # VRAM besides the KV. A parked request: its state, and its image positions (12 bytes a token of the context).
    parked = (draft["state_mib"] + (want * 12 / MIB if vision else 0)) / 1024
    used = {"weights": weights - experts_ram + draft["weights_gib"] + (f["vision"][vision]["weights_gib"] if vision else 0),
            "state": f["state_gib"][0 if seqs == 1 else 1] + (seqs - 1) * parked,
            "activations": f["work_gib"] + chunk * f["work_mib_per_row"] / 1024 + draft["buffers_gib"]
            + (f["vision"][vision]["buffers_gib"] if vision else 0)
            + (0 if env.get("QWEN4_EXPERTS_STAGE") == "0" else experts_ram * f["staging_share"])}
    margin = gib("WDDM_MARGIN_GIB", 0.6)
    room = free / GIB - sum(used.values()) - margin - f["margin_gib"] - (f["experts_ram_gib"] if experts_ram else 0)

    # The KV pool: a token's bytes; past the VRAM it goes on into lent experts' VRAM and host RAM (its pooled keys stay in VRAM).
    k = settings.get("kv_dtype") or model["kv_dtypes"][0]
    index = f["index_bytes"][env.get("QWEN4_IDX_DTYPE") or "fp8"]
    layers = draft["kv_layers"]
    per_token = (f["kv_bytes"][k] + sum(index)) * layers
    host_tokens = staging = 0
    if kv_ram:
        host_tokens = int(kv_ram * GIB / (per_token - index[1] * layers)) // f["host_unit"] * f["host_unit"]
        staging = min(host_tokens, want) * f["kv_bytes"][k] / GIB
    more = staging + host_tokens * index[1] * layers / GIB  # (VRAM that pages in host RAM take)
    slack = (4 * layers * 2 / 1024) * (bool(kv_ram or lend) + bool(kv_ram))  # (whole 2 MiB chunks)
    fit = int((room - more - slack) * GIB / per_token) // 64 * 64
    if kv_ram or lend:
        pool = max(0, fit) + int(lend * GIB / per_token) // 64 * 64 + host_tokens
        device = min(fit, want)
    else:
        pool = device = min(fit, want) if fit >= want else fit // 1024 * 1024
    ctx = want if pool >= want else pool // 1024 * 1024
    if device < 64 or ctx < max(1024, chunk):
        short = (max(1024, chunk) - min(ctx, device)) * per_token / GIB - min(0.0, room)
        return {"error": f"not enough VRAM: about {short:.1f} GiB short of what the model needs besides its KV cache"}
    kv = device * per_token / GIB + more

    # Host RAM. What the KV takes there comes as needed; the rest must be free at the start.
    cache = gib("STATE_HOST_CACHE")
    start = {"experts": experts_ram, "n-gram table": table if env.get("QWEN4_PLE_IO") == "ram" else f["ngram_rows_gib"],
             "vision tower": f["vision"][vision]["ram_gib"] if vision else 0}
    parts = dict(start, **{"KV cache": kv_ram + (gib("QJET_KV_RAM_GIB") if cache else 0), "prefix cache states": cache})
    reserve = gib("QJET_RAM_RESERVE_GIB", 2)
    need = sum(start.values()) + reserve
    short, why = pc_ram.shortage(need, sum(parts.values()), ram)
    pools = {"weights": used["weights"], "kv": kv, "state": used["state"], "activations": used["activations"]}
    total = sum(pools.values())
    b = lambda gib: int(gib * GIB)  # noqa: E731
    return {"max_tokens": ctx, "kv_tokens": pool, "budget": b(free / GIB - margin), "device": b(total), "fits": short != "total",
            "pools": {k: b(v) for k, v in pools.items()}, "host": b(need - reserve),
            "vram": {"weights": b(used["weights"]), "KV cache": b(kv), "buffers": b(used["state"] + used["activations"])},
            "ram": {"need": b(need), "most": b(pc_ram.at_most(need - reserve, sum(parts.values()), reserve, ram[0])),
                    "parts": {k: b(v) for k, v in parts.items() if v}, "total": ram[0], "available": ram[1],
                    "short": short, "why": why, "hint": pc_ram.ram_hint() if short else None}}
