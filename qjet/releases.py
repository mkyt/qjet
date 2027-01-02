"""What a directory of a safetensors release holds: which model it is, whether every file the engine reads is there
(NemoChonk Nano's in Mistral's layout, Qwen4-35B-A3B's, and the NVFP4 checkpoints of the others)."""

import json
import pathlib

from . import checkpoints


def nemochonk_release(path) -> bool:
    """Whether a directory is a NemoChonk Nano release (Mistral's files: params.json, tekken.json)."""
    try:
        p = json.loads((path / "params.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return "hybrid_layer_pattern" in p and "gdp" in p and (path / "tekken.json").is_file()


def nemochonk_complete(path) -> bool:
    """Whether every file of a NemoChonk Nano release is there (its index names the shards)."""
    try:
        index = json.loads((path / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return nemochonk_release(path) and all((path / f).is_file() for f in set(index["weight_map"].values()))


INDEX = "model.safetensors.index.json"
_weight_maps = {}


def weight_map_of(path) -> dict:
    """{tensor: shard} of a snapshot's index, {} without one (kept: Qwen4-35B-A3B's is 14 MB)."""
    f = pathlib.Path(path) / INDEX
    try:
        st = f.stat()
        key = (str(f), st.st_size, st.st_mtime_ns)
        if key not in _weight_maps:
            _weight_maps[key] = json.loads(f.read_text(encoding="utf-8"))["weight_map"]
        return _weight_maps[key]
    except (OSError, ValueError, KeyError):
        return {}


def qwen4_release(path) -> bool:
    """Whether a path is the directory of a safetensors checkpoint of Qwen4-35B-A3B (not one made for the server)."""
    try:
        cfg = json.loads((pathlib.Path(path) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return cfg.get("model_type") == "qwen4_moe" and "text_config" in cfg


def qwen4_shards(weight_map) -> list:
    """The shards the engine reads of a safetensors checkpoint of Qwen4-35B-A3B: all but those with rows of the BF16
    n-gram table alone."""
    return sorted({f for t, f in weight_map.items() if ".ngram_embedding." not in t})


def qwen4_problem(weight_map) -> str | None:
    """None if the experts of a safetensors checkpoint of Qwen4-35B-A3B are in the format the engine reads (NVFP4 as
    ModelOpt writes it), by its index; else why not."""
    if "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2" in weight_map:
        return None
    return f"its experts are not in ModelOpt's NVFP4: the server reads Qwen4-35B-A3B from GGUF files and from checkpoints like {checkpoints.QWEN4_NVFP4[0]}"


def qwen4_complete(path) -> bool:
    """Whether every shard the engine reads is there."""
    files = qwen4_shards(weight_map_of(path))
    return bool(files) and all((pathlib.Path(path) / f).is_file() for f in files)


def is_model(path: pathlib.Path) -> bool:
    """Whether config.json describes a quantized Muse Glimmer (its model_type), Qwen3.8-27B (the engine's dims.h) or
    Qwen4-35B-A3B (with NVFP4 experts)."""
    try:
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if cfg.get("model_type") == "qwen4_moe":
        return qwen4_problem(weight_map_of(path)) is None
    text = cfg.get("text_config", cfg)
    dims = (text.get("hidden_size"), text.get("num_hidden_layers"), text.get("vocab_size"), text.get("intermediate_size"))
    quantized = "quantization_config" in cfg or (path / "hf_quant_config.json").is_file()
    return quantized and (cfg.get("model_type") == "muse_glimmer" or dims == (5120, 64, 248320, 17408))
