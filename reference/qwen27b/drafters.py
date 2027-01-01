"""DFlash 2 drafters by name (model.draft_model, QJET_DRAFT_MODEL): the files a repository has of one, and whether the
engines run it. The engine of a model is built for one shape of drafter ([drafter] of frontend/models/FAMILY.toml, the
engine's draft_dims.h), so a drafter trained with other dimensions, or on other features of the model, does not load.
A drafter that loads never changes what the model writes, only how many drafts are accepted. Standard library only."""

import json
import pathlib
import struct

CONFIG, WEIGHTS, INDEX = "config.json", "model.safetensors", "model.safetensors.index.json"
FORM = "ORG/NAME[@REVISION] or a folder with config.json and model.safetensors"
# dflash_config's fields that say where the context features are read (each publisher has its own name for it)
TAP_KEYS = ("tap_mode", "feature_tap_mode", "feature_source", "hc_tap_reduction", "qwen4_hc_tap", "target_hidden_reduction")
# (fields without a say in what the drafter computes, or checked through the tensors)
KNOWN = {"block_size", "mask_token_id", "mask_token", "target_layer_ids", "num_target_layers", "conv_kernel_size", "conv_group_size",
         "selector_rank", "selector_top_k", "attention_mode", "swa_window_size", "use_swa", "virtual_layer_capture", "arch"}


def files(names, shards_of=None):
    """The files of the drafter among a repository's: config.json and the weights (as the engine opens them: the index's
    shards, else model.safetensors). shards_of(): the index's text. ValueError when there is none."""
    gguf = any(n.endswith(".gguf") for n in names)
    if CONFIG not in names:
        raise ValueError("a GGUF drafter: the engine reads DFlash 2 drafters in safetensors" if gguf else
                         "no config.json at the top: not a drafter the engine reads")
    if INDEX in names:
        shards = [n for n in names if n.endswith(".safetensors") and "/" not in n]
        if shards_of:
            shards = sorted(set(json.loads(shards_of())["weight_map"].values()))
            if missing := [n for n in shards if n not in names]:
                raise ValueError(f"{', '.join(missing[:2])} of the index not in the repository")
        return [CONFIG, INDEX, *shards]
    if WEIGHTS not in names:
        raise ValueError("no model.safetensors: " + ("the engine does not read GGUF drafters" if gguf else
                                                     "not a drafter the engine reads"))
    return [CONFIG, WEIGHTS]


def header(read):
    """{tensor: (dtype, shape)} of a safetensors file; read(offset, n): its bytes."""
    n = struct.unpack("<Q", read(0, 8))[0]
    if n > 100_000_000:
        raise ValueError("not a safetensors file")
    return {k: (v["dtype"], v["shape"]) for k, v in json.loads(read(8, n)).items() if k != "__metadata__"}


def local(folder):
    """(config, tensors) of a drafter's folder; FileNotFoundError or ValueError when it is none."""
    folder = pathlib.Path(folder)
    text = lambda name: (folder / name).read_text(encoding="utf-8")  # noqa: E731
    tensors = {}
    for name in files([f.name for f in folder.iterdir()] if folder.is_dir() else [], lambda: text(INDEX)):
        if name.endswith(".safetensors"):
            with open(folder / name, "rb") as f:
                tensors.update(header(lambda at, n: (f.seek(at), f.read(n))[1]))
    return json.loads(text(CONFIG)), tensors


def shapes(d):
    """{tensor: shape} of a drafter of dimensions d ([drafter]), BF16."""
    h, inter, heads = d["hidden"], d["inter"], d["head_dim"]
    groups, rank = h // 16, 256
    out = {"fc.weight": [h, len(d["taps"]) * h], "hidden_norm.weight": [h], "norm.weight": [h],
           "candidate_selector.hidden_projection.weight": [rank, h],
           "candidate_selector.predecessor_codebook": [d["vocab"], rank], "candidate_selector.successor_codebook": [d["vocab"], rank]}
    for i in range(d["layers"]):
        out.update({f"layers.{i}.{k}": v for k, v in {
            "input_layernorm.weight": [h], "post_attention_layernorm.weight": [h],
            "self_attn.q_norm.weight": [heads], "self_attn.k_norm.weight": [heads],
            "attention_conv.base_kernel": [2, 2, h], "mlp_conv.base_kernel": [2, 2, h],
            "attention_conv.kernel_projection.weight": [4 * groups, h], "mlp_conv.kernel_projection.weight": [4 * groups, h],
            "self_attn.q_proj.weight": [d["heads"] * heads, h], "self_attn.k_proj.weight": [d["kv_heads"] * heads, h],
            "self_attn.v_proj.weight": [d["kv_heads"] * heads, h], "self_attn.o_proj.weight": [h, d["heads"] * heads],
            "mlp.gate_proj.weight": [inter, h], "mlp.up_proj.weight": [inter, h], "mlp.down_proj.weight": [h, inter]}.items()})
    return out


def config_problem(c, d):
    """Why the engine cannot run a drafter of config.json `c` with the dimensions d, or None."""
    arch, f = str((c.get("architectures") or ["?"])[0]), c.get("dflash_config")
    if "DSpine" in arch or isinstance(f, dict) and "selected_prefix_code_bridge" in f:
        return "a DSpine drafter: this setting takes DFlash 2 drafters"
    if "speculators_model_type" in c or "transformer_layer_config" in c:
        return "a drafter in the speculators format: the engine reads DFlash2DraftModel checkpoints"
    if arch != "DFlash2DraftModel" or not isinstance(f, dict):
        return f"not a DFlash 2 drafter (architecture {arch})"
    get = lambda k: f[k] if f.get(k) is not None else c.get(k)  # noqa: E731  (some publishers write these beside dflash_config)
    off = []  # (what the drafter has, what this model's have)

    def same(name, has, want):
        if has != want:
            off.append(f"{name} {'not given' if has is None else has} (needs {want})")

    for name, key, want in (("hidden size", "hidden_size", "hidden"), ("vocabulary", "vocab_size", "vocab"),
                            ("layers", "num_hidden_layers", "layers"), ("heads", "num_attention_heads", "heads"),
                            ("KV heads", "num_key_value_heads", "kv_heads"), ("head size", "head_dim", "head_dim"),
                            ("feed-forward size", "intermediate_size", "inter"), ("window", "sliding_window", "window")):
        same(name, c.get(key), d[want])
    if off and off[0].startswith("hidden size"):
        return "a drafter of another model: " + off[0]
    same("features of the layers", get("target_layer_ids"), d["taps"])
    same("mask token", get("mask_token_id"), d["mask"])
    same("convolution kernel", get("conv_kernel_size"), 2)
    same("convolution group", get("conv_group_size"), 16)
    same("selector rank", get("selector_rank"), 256)
    if (get("selector_top_k") or 0) < 16:
        off.append(f"selector top-k {get('selector_top_k')} (needs 16 or more)")
    causal, block = bool(c.get("is_causal")), get("block_size") or 0
    same("causal blocks", causal, d["causal"])
    if block != d["block"] and not (d["causal"] and causal and block > d["block"]):  # (a causal block's first rows do not see the rest)
        off.append(f"blocks of {block} (needs {d['block']}{' or more' if d['causal'] else ''})")
    rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
    theta = c.get("rope_theta", rope.get("rope_theta"))
    same("rope theta", theta, d["theta"])
    same("norm epsilon", c.get("rms_norm_eps"), d["eps"])
    if rope.get("rope_type", "default") != "default" or rope.get("partial_rotary_factor", 1) != 1:
        off.append(f"rope {rope.get('rope_type')} (needs the plain one)")
    if c.get("no_rope_layers"):
        off.append("layers without rotary positions")
    if c.get("hidden_act", "silu") != "silu":
        off.append(f"activation {c['hidden_act']} (needs silu)")
    if c.get("use_sliding_window") is False or set(c.get("layer_types") or ()) - {"sliding_attention"}:
        off.append("layers that see the whole context (needs a sliding window in each)")
    for k in TAP_KEYS:
        if f.get(k) and f[k] not in d.get("tap_modes", ()):
            off.append(f"features read another way ({k} {f[k]})")
    if get("output_multiplier") not in (None, 1, 1.0) or get("final_logit_softcapping"):
        off.append("scaled or capped output scores (a drafter of another model)")
    if f.get("attention_value_scale") not in (None, 1, 1.0) or f.get("attention_sink_bias") or c.get("attention_bias"):
        off.append("another attention (bias or scaled values)")
    for k in ("virtual_layer_capture", "capture_final_norm", "zero_draft_kv"):
        if f.get(k):
            off.append(k)
    return "a DFlash 2 drafter of another shape: " + "; ".join(off[:4]) + (f"; {len(off) - 4} more" if len(off) > 4 else "") if off else None


def tensors_problem(tensors, d):
    """Why the engine cannot read these tensors as a drafter of the dimensions d, or None."""
    want, used, packed = shapes(d), set(), 0
    for name, shape in want.items():
        if name not in tensors:
            return f"no tensor {name}"
        dtype, has = tensors[name]
        used.add(name)
        linear = name.startswith("fc.") or ".self_attn." in name and "_proj" in name or ".mlp." in name
        if dtype == "U8" and linear and list(has) == [shape[0], shape[1] // 2]:  # (ModelOpt's NVFP4)
            scales = {name + "_scale": ("F8_E4M3", [[shape[0], shape[1] // 16]]), name + "_scale_2": ("F32", [[], [1]])}
            if any(k not in tensors or tensors[k][0] != t or list(tensors[k][1]) not in s for k, (t, s) in scales.items()):
                return f"{name}: 4-bit weights in another layout than ModelOpt's NVFP4"
            used |= set(scales)
            packed += 1
            continue
        if dtype != "BF16":
            return f"{name} is {dtype}: a quantized or converted drafter (the engine reads BF16{' and NVFP4' if d['nvfp4'] else ''} ones)"
        if list(has) != shape:
            return f"{name} is {' x '.join(map(str, has))}, not {' x '.join(map(str, shape))}"
    if packed and not d["nvfp4"]:
        return "an NVFP4 drafter: for this model the engine reads BF16 ones"
    # (a layer's parts are quantized together)
    for i in range(d["layers"]):
        for group in (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("mlp.gate_proj", "mlp.up_proj")):
            if len({tensors[f"layers.{i}.{g}.weight"][0] for g in group}) > 1:
                return f"layers.{i}: {', '.join(group)} in different formats"
    # (a copy of the model's embedding or head and the scales of 4-bit activations are not read)
    rest = sorted(n for n in tensors if n not in used and not n.startswith(("embed_tokens.", "lm_head.")) and
                  not n.endswith(("_version", ".input_scale", ".output_scale")))
    return f"tensors the engine does not know ({', '.join(rest[:2])}{', ...' if len(rest) > 2 else ''})" if rest else None


def check(config, tensors, d):
    """(None or why the engine does not run the drafter with the dimensions d, notes)."""
    try:
        why = config_problem(config, d) or tensors_problem(tensors, d)
        method = (config.get("quantization_config") or {}).get("quant_method")
        if why and why.startswith("no tensor") and method:
            why = f"quantized with {method}: the engine reads BF16{' and ModelOpt NVFP4' if d['nvfp4'] else ''} drafters"
    except (TypeError, AttributeError, KeyError, IndexError) as e:
        return f"config.json not understood ({type(e).__name__}: {e})", []
    if why:
        return why, []
    f, notes = config["dflash_config"], []
    block = f.get("block_size") or config.get("block_size")
    if block > d["block"]:
        notes.append(f"trained with blocks of {block}: the first {d['block']} are used")
    if d.get("tap_modes") and not any(f.get(k) for k in TAP_KEYS) and d.get("tap_named"):
        notes.append("its config does not say how the features are read: it may have been trained on others, and then few drafts are accepted")
    neutral = (None, False, "gqa", 1, 1.0, *TAP_KEYS)
    if other := [k for k, v in f.items() if k not in KNOWN and k not in TAP_KEYS and not isinstance(v, (list, dict)) and v not in neutral]:
        notes.append(f"fields the engine does not know, ignored: {', '.join(other[:3])}")
    return None, notes


def problem(folder, d, name=None):
    """Why the engine does not run the drafter in `folder` with the dimensions d, or None."""
    try:
        why = check(*local(folder), d)[0]
    except (OSError, ValueError, KeyError, struct.error) as e:
        why = str(e)
    return why and f"model.draft_model: {name or folder}: {why}"
