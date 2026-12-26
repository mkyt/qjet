"""Plans of the settings without a server.

What you want, as settings (the configurator's first screen: context, requests at once, images, quality): want_of reads
it from a preset's settings, want_values and want_change write it back as a model's settings (frontend/models/*.toml:
for Qwen4-35B-A3B past the VRAM, the KV cache and some experts in host RAM, sized from the KV's bytes per token), and
want_options says which choices this PC and these weights take, with the reason for those they do not. These are
plain functions of the model's file, the settings and the hardware: the configurator imports them.

What POST /admin/engine/plan answers, run as a script: for a Hugging Face cache the running server does not use, or
with no server running (the configurator). HF_HOME says the cache, and the variables the settings as the
server would start with them. QJET_PLAN_REQUEST has the same JSON as the POST ({"settings": {...}}), and optionally
"device": [free, total] bytes (default: NVML, as the server with no engine). Prints the answer, with "draft" (whether the
draft of the requested spec, else SPEC (DSpine by default), is in the cache; for Qwen4-35B-A3B, a drafter of its own),
"drafts" (the same for each draft: dspine, dflash2) and "links" (paths.unreadable_repos), or {"error": ...}. Needs no GPU and allocates nothing.
"""

import json
import math
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "reference"), str(ROOT / "engine/python"), str(ROOT / "frontend")]

import config  # noqa: E402

if __name__ == "__main__":  # (the chosen profile's settings under the window's: HF_HOME and the variables win)
    try:
        config.apply_environ()
    except config.ConfigError as e:
        print(json.dumps({"error": f"settings: {e}"}))
        sys.exit(0)


# ------------------------------------------------------------ what you want → settings

GIB = 1 << 30
CONTEXTS = (32768, 131072, 262144, 1048576)
SEQS = (1, 2, 4, 8, 16, 32)
EXPERTS_RAM_GIB = 3     # experts moved to host RAM past the VRAM's context: the VRAM they free holds more of the KV
RAM_LEFT_GIB = 12       # host RAM the system and the server need besides what is pinned (a 32 GB PC takes 1M)


def is_gguf(weights):
    """A GGUF ("ORG/NAME:QUANT" or a .gguf file), as config.py tells them."""
    w = str(weights or "")
    return ":" in w or w.lower().endswith(".gguf")


def want_of(model, values):
    """What you want, from a preset's settings (values by key; None or missing: the default): {ctx, seqs, images,
    quality}. quality is False, True (engine.act_a4x2 = "all") or another mode as it is."""
    a4x2 = values.get("engine.act_a4x2")
    return {"ctx": values.get("engine.max_tokens") or model["max_tokens"],
            "seqs": values.get("engine.max_seqs") or model["max_seqs"][1],
            "images": (values.get("model.vision") or "host") != "off",
            "quality": False if a4x2 in (None, "off") else True if a4x2 == "all" else a4x2}


def checkpoint_of(model, weights):
    """The model file's checkpoint of these weights, else its default one (weights it does not list)."""
    cps = model.get("checkpoints") or []
    return next((c for c in cps if c["weights"] == weights), None) or next((c for c in cps if c.get("default")), {})


def vram_tokens(model, kv_dtype, weights=None):
    """The context the VRAM holds with these weights (model.vram_max_tokens is the default checkpoint's): the bytes
    their vram_gib leaves besides the default's, as KV at kv_dtype's bytes per token. Negative: the weights alone
    leave less than the default checkpoint's context."""
    base, per_token = model["vram_max_tokens"], (model.get("kv_bytes_per_token") or {}).get(kv_dtype or model["kv_dtypes"][0])
    mine, default = checkpoint_of(model, weights).get("vram_gib"), checkpoint_of(model, None).get("vram_gib")
    if not (per_token and mine and default):
        return base
    return base + int((default - mine) * GIB / per_token)


def host_ram(model, ctx, kv_dtype, weights=None):
    """(kv_ram_gib, experts_ram_gib) a context needs past what the VRAM holds (vram_tokens), else (None, None): the
    KV pool fills the VRAM first, so the host part is sized for the whole context. Weights larger than the default
    checkpoint's move as many more GiB of experts to host RAM."""
    if not (model.get("host_ram") and model.get("vram_max_tokens")) or ctx <= vram_tokens(model, kv_dtype, weights):
        return None, None
    per_token = (model.get("kv_bytes_per_token") or {}).get(kv_dtype or model["kv_dtypes"][0])
    if not per_token:
        raise ValueError(f"no KV size per token of {kv_dtype} for {model['name']}")
    mine, default = checkpoint_of(model, weights).get("vram_gib"), checkpoint_of(model, None).get("vram_gib")
    more = math.ceil(mine - default) if mine and default and mine > default else 0
    return math.ceil(ctx * per_token / GIB), EXPERTS_RAM_GIB + more


def want_values(model, want, kv_dtype=None, weights=None):
    """The settings of what you want (None: the default)."""
    out = {"engine.max_tokens": want["ctx"], "engine.max_seqs": want["seqs"],
           "model.vision": None if want["images"] else "off"}
    if model.get("quality_mode"):
        q = want["quality"]
        out["engine.act_a4x2"] = "all" if q is True else (q or None)
    if model.get("host_ram") and model.get("vram_max_tokens"):
        out["engine.kv_ram_gib"], out["engine.experts_ram_gib"] = host_ram(model, want["ctx"], kv_dtype, weights)
    return out


def want_change(model, values, name, value):
    """One choice of what you want changed: only the settings it changes ({key: value or None}), so values set by
    hand for the others stay."""
    w = want_of(model, values)
    kv, weights = values.get("engine.kv_dtype"), values.get("model.weights")
    before, after = want_values(model, w, kv, weights), want_values(model, {**w, name: value}, kv, weights)
    return {k: v for k, v in after.items() if before.get(k) != v}


def want_options(model, values, hardware=None):
    """The choices of what you want with the reason each cannot be taken (None: it can): {want, ctx: [{value,
    reason, note}], seqs: [{value, reason}], quality: reason or None, images: reason or None}. hardware: {ram_total}
    bytes (the configurator's), unknown: not a reason."""
    w = want_of(model, values)
    name, kv = model["name"], values.get("engine.kv_dtype")
    ram = (hardware or {}).get("ram_total")
    ctx = []
    for n in sorted({*CONTEXTS, w["ctx"]}):
        reason = note = None
        if n > model["max_tokens"]:
            reason = f"{name} reads at most {model['max_tokens']:,} tokens"
        else:
            kv_gib, experts = host_ram(model, n, kv, values.get("model.weights"))
            if kv_gib:
                need = kv_gib + experts
                note = f"keeps the KV cache in {kv_gib} GiB and {experts} GiB of experts in host RAM"
                if ram and ram / GIB < need + RAM_LEFT_GIB:
                    reason = f"needs about {need + RAM_LEFT_GIB} GiB of host RAM ({need} GiB pinned); this PC has " \
                             f"{ram / GIB:.0f} GiB"
        ctx.append({"value": n, "reason": reason, "note": note})
    lo, hi = model["max_seqs"]
    seqs = [{"value": n, "reason": None if lo <= n <= hi else f"{name} takes {lo} to {hi} requests at once"}
            for n in sorted({*SEQS, w["seqs"]})]
    quality = None
    if not model.get("quality_mode"):
        quality = f"{name} has no quality mode"
    elif is_gguf(values.get("model.weights")):
        quality = "the quality mode is for NVFP4 weights, not a GGUF"
    return {"want": w, "ctx": ctx, "seqs": seqs, "quality": quality, "images": None}


# ------------------------------------------------------------ the plan of the settings (the script)


def has_draft(spec, weights=None):
    """Whether the draft of spec is downloaded (for Qwen4-35B-A3B weights: a drafter of theirs, any spec)."""
    from launch import is_nemochonk, is_qwen4
    from qwen27b import paths

    if weights and is_nemochonk(weights):  # (the checkpoint's own MTP block)
        return True
    if weights and is_qwen4(weights):
        return paths.qwen4_drafts(paths.gguf_path(weights)) is not None
    try:
        return (paths.snapshot(*paths.DRAFTS.get(spec, paths.DSPINE)) / "config.json").is_file()
    except FileNotFoundError:
        return False


def start_settings(requested):
    """The settings the plans start from: the variables', or the requested ones when they are another model's weights
    (the tray app's window showing another profile than the one in qjet.toml: its weights count as downloaded, and as
    the model the plans are for, only when the model is the requested one's)."""
    from launch import Launch, env_settings, family

    start = env_settings()
    weights = requested.get("weights")
    if weights and family(weights) != family(start["weights"]):
        start.update((k, v) for k, v in requested.items() if k in Launch.KEYS)
    return start


def main():
    from launch import Launch, set_engine_env
    from q27lib import env
    from qwen27b import paths
    from stats import HUB, Nvml

    request = json.loads(env("QJET_PLAN_REQUEST") or "{}")
    set_engine_env(ROOT)
    if not request.get("device"):
        try:
            HUB.nvml = Nvml()
        except OSError:
            pass
    spec = (request.get("settings") or {}).get("spec") or os.environ.get("SPEC") or "dspine"
    weights = (request.get("settings") or {}).get("weights") or os.environ.get("WEIGHTS") or "gdnfp4"
    state = {"draft": spec == "none" or has_draft(spec, weights), "drafts": {s: has_draft(s, weights) for s in paths.DRAFTS},
             "links": paths.unreadable_repos()}
    device, source = (tuple(request["device"]), "server") if request.get("device") else HUB.plan_device()
    if device is None:
        return {**state, "error": "the device's memory is unknown (no NVML)"}
    launch = Launch({"prefill_chunk": int(os.environ.get("PREFILL_CHUNK", 2048)), "engine_python": str(ROOT / "engine/python")},
                    start_settings(request.get("settings") or {}))
    changes = dict(request.get("settings") or {})
    missing = changes.pop("weights") if changes.get("weights") not in (None, *launch.weights_list()) else None
    try:
        answer = {**state, **launch.plan_answer(changes, device, source)}
        if missing:  # (the other choices still have their estimates)
            answer["plan"] = {"error": f"{missing} is not in this folder"}
        return answer
    except ValueError as e:
        return {**state, "weights": launch.weights_choices(), "error": str(e)}


if __name__ == "__main__":
    print(json.dumps(main()))
