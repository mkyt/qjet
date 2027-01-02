"""Single-file Basalt v2 packs (.basalt) of Qwen4-35B-A3B: the directory and the metadata, as a GGUF's header. The engine
reads the weights (common/basalt.cc, models/qwen4/basalt.cc)."""

import json
import struct

from . import gguf_tokenizer, ggufmeta
from .ggml import ENGINE_TYPES, TYPES, type_name


def read(read_at, size):
    """Read the v2 directory and metadata via read_at(offset, length), also usable with HTTP ranges."""
    raw = read_at(0, 65536)
    if len(raw) != 65536:
        raise ValueError("truncated Basalt directory")
    magic, version, count, length = struct.unpack_from("<8sIIQ", raw)
    if magic != b"BASALTMF":
        raise ValueError("not a Basalt pack")
    if version != 2:
        raise ValueError(f"unsupported Basalt container version {version} (this QJet reads version 2)")
    if length != size or count > 511:
        raise ValueError("expected complete single-file Basalt v2 model")
    sections = {}
    for i in range(count):
        name, start, n = struct.unpack_from("<64sQQ", raw, 64 + 128 * i)
        name = name.split(b"\0", 1)[0].decode()
        if not name or start < 65536 or start + n > size or name in sections:
            raise ValueError(f"invalid Basalt section {name}")
        sections[name] = start, n
    start, n = sections.get("meta", (0, 0))
    if not 0 < n <= 32 << 20:
        raise ValueError("missing or oversized Basalt metadata")
    raw = read_at(start, n)
    if len(raw) != n:
        raise ValueError("truncated Basalt metadata")
    return sections, json.loads(raw)


def header(sections, model):
    """Return the model's GGUF-style header or raise ValueError with the compatibility problem."""
    try:
        kv = dict(model["gguf_kv"])
        if ggufmeta.model_type(kv) != "qwen4_moe":
            raise ValueError(f"unsupported Basalt architecture: {kv.get('general.architecture')}")
        # (the packs with STQ experts keep "nvfp4" as the checkpoint's format, and have a table "stq")
        expert = "STQ" if "stq" in model else model.get("checkpoint", {}).get("experts", {}).get("format", "nvfp4").upper()
        if expert != "NVFP4":
            raise ValueError(f"unsupported Basalt expert type: {expert}")
        needed = {"dense", "dense.index", "experts", "experts.layout", "gguf"}
        needed.update(k for k in ("head_i8", "dense_i8", "hc_fp8") if k in model)
        for key in sorted(needed):
            if not sections.get(key, (0, 0))[1]:
                raise ValueError(f"missing Basalt section {key}")
        if sections["experts"][1] != 40 * 256 * 1769488 or kv.get("qwen4exp.block_count") != 40:
            raise ValueError("expected Qwen4-35B v6 NVFP4 experts")
        pool = {}
        for name, t in model["tensors"].items():
            typ, shape = t["type_id"], tuple(reversed(t["shape"]))
            if typ not in TYPES or typ == 43:
                raise ValueError(f"{name}: unsupported Basalt type {t.get('type', typ)}")
            if name.endswith((".attn_qkv.weight", ".attn_gate.weight")) and typ not in (8, 14):
                raise ValueError(f"{name}: unsupported GDN type {type_name(typ)}")
            if t["offset"] < 0 or t["bytes"] <= 0 or t["offset"] + t["bytes"] > sections["gguf"][1]:
                raise ValueError(f"invalid Basalt tensor range: {name}")
            pool[name] = typ, shape
        if "head_i8" not in model and "output.weight" not in pool:
            raise ValueError("missing Basalt output.weight or head_i8")
        if "dense_i8" not in model and "blk.0.attn_qkv.weight" not in pool:
            raise ValueError("missing Basalt GDN projections")
        if pool.get("token_embd.weight", (None, None))[1] != (248320, 2048):
            raise ValueError("expected Qwen4 token_embd.weight of shape 248320 x 2048")
        if "output.weight" in pool and "head_i8" not in model and pool["output.weight"][0] not in ENGINE_TYPES:
            raise ValueError(f"unsupported output.weight type {type_name(pool['output.weight'][0])}")
        if why := ggufmeta.check_table(pool):
            raise ValueError(why)
        # Expose the file-backed embeddings. Other weights are adapted by the model loader.
        tensors = {name: pool[name] for name in ("token_embd.weight", ggufmeta.QWEN4_TABLE)}
        if why := ggufmeta.check(kv, tensors):
            raise ValueError(why)
        kv.setdefault("general.name", model.get("name", "Qwen4-35B-A3B"))
        if not kv.get("tokenizer.chat_template"):
            if kv.get("tokenizer.chat_protocol", "qwen4") != "qwen4":
                raise ValueError("unsupported Basalt chat protocol")
            kv["tokenizer.chat_template"] = (gguf_tokenizer.TEMPLATES / "qwen4.jinja").read_text(encoding="utf-8")
        return kv, tensors
    except (AttributeError, KeyError, TypeError, IndexError) as e:
        raise ValueError(f"invalid Basalt metadata: {e}") from e


def problem(sections, model):
    """None or a reason for rejecting read_basalt's result, without reading any weight data."""
    try:
        kv, _ = header(sections, model)
        return gguf_tokenizer.vocabulary_problem(kv)
    except (ValueError, KeyError, IndexError, TypeError) as e:
        return str(e)
