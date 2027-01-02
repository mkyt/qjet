"""The header of a GGUF file, and whether the engine runs the model in it, with the Python standard library only (the API
server, the Windows package's downloader and the planner use it; reference/formats/gguf.py reads the tensors).

The model is the one of general.architecture: Qwen3.8-27B (qwen35), Qwen4-35B-A3B (qwen4exp), Muse Glimmer 1.5 30B
(muse-glimmer) or NemoChonk Nano 95B A7B (nemochonk). None needs anything else: the tokenizer, the chat template and the
end-of-turn tokens are made from the header (gguf_tokenizer, model_dirs.gguf_model_dir), and the vision tower is the
repository's mmproj GGUF (gguf_names.companions).
"""

import io
import pathlib
import re
import struct

from .ggml import ENGINE_TYPES, type_name

# general.architecture -> the model_type it stands for (engine/python/q27lib.py picks the library by it)
ARCHS = {"qwen35": "qwen3_5", "qwen4exp": "qwen4_moe", "muse-glimmer": "muse_glimmer",
         "nemochonk": "nemochonk"}
MODEL_NAMES = {"qwen3_5": "Qwen3.8-27B", "qwen4_moe": "Qwen4-35B-A3B",
               "muse_glimmer": "Muse Glimmer 1.5 30B", "nemochonk": "NemoChonk Nano 95B A7B"}

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    """A GGUF header from a stream of bytes: `read(n)` -> bytes (a file, or ranged HTTP reads)."""

    def __init__(self, read):
        self._read = read

    def take(self, n):
        b = self._read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return b

    def scalar(self, t):
        fmt = _SCALAR[t]
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.scalar(10)
        if n >= 1 << 30:
            raise ValueError("invalid GGUF string")
        return self.take(n).decode("utf-8", "replace")

    def value(self, t, skip=False):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.scalar(4), self.scalar(10)
            if et in _SCALAR and et != 7:
                size = struct.calcsize(_SCALAR[et])
                b = self.take(size * n)
                return None if skip else list(struct.unpack(f"<{n}{_SCALAR[et][1]}", b))
            return [self.value(et) for _ in range(n)]
        if t not in _SCALAR:
            raise ValueError(f"invalid GGUF value type {t}")
        return self.scalar(t)


def read_header(read):
    """(metadata {key: value}, tensors {name: (ggml type id, shape row-major)}) of a GGUF from `read(n)`."""
    r = Reader(read)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = r.scalar(4)
    if version not in (2, 3):
        raise ValueError(f"GGUF version {version}")
    n_tensors, n_kv = r.scalar(10), r.scalar(10)
    if n_tensors >= 1 << 20 or n_kv >= 1 << 20:
        raise ValueError("invalid GGUF header")
    kv = {}
    for _ in range(n_kv):
        key = r.string()
        kv[key] = r.value(r.scalar(4))
    tensors = {}
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.scalar(10) for _ in range(r.scalar(4))]
        while len(dims) > 1 and dims[-1] == 1:  # (some files write all four dimensions)
            dims.pop()
        t = r.scalar(4)
        r.scalar(10)  # (offset)
        tensors[name] = (t, tuple(reversed(dims)))
    return kv, tensors


_cache = {}


def header(path):
    """read_header of a local file (cached by path, size and modification time)."""
    from . import basalt  # (whose header is checked as a GGUF's)

    path = pathlib.Path(path)
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _cache:
        with path.open("rb") as f:
            if path.suffix.lower() == ".basalt":
                def read_at(offset, length):
                    f.seek(offset)
                    return f.read(length)
                _cache[key] = basalt.header(*basalt.read(read_at, st.st_size))
            else:
                _cache[key] = read_header(io.BufferedReader(f, 1 << 20).read)
    return _cache[key]


# Qwen4-35B-A3B's tensors the engine also reads in F16 / BF16: the token embedding, the indexer's projections and the
# n-gram embedding's key, value and convolution
QWEN4_FLOATS = re.compile(r"^token_embd\.weight$|\.(indexer\.[qk]_proj|ple_conv1d|ple_key|ple_value)\.weight$")

# F8_E4M3 (43, a scale in the tensor .scale): the matrices of Qwen3.8-27B the engine also reads in it
QWEN35_F8 = re.compile(r"\.(attn_q|attn_k|attn_v|attn_output|attn_qkv|attn_gate|ssm_out)\.weight$")


def model_type(kv):
    """The model_type a GGUF header stands for (ARCHS), or None."""
    return ARCHS.get(kv.get("general.architecture"))


# The ggml types of Qwen4-35B-A3B's n-gram table the engine decodes (qw4::gg_rows; unsloth's are IQ4_NL, Q5_1 or Q8_0).
# Its token embedding may be in any block type the engine runs, F16 or BF16.
QWEN4_TABLE_TYPES = (20, 6, 7, 8, 1, 30)  # IQ4_NL, Q5_0, Q5_1, Q8_0, F16, BF16
QWEN4_TABLE = "per_layer_token_embd.weight"


def check(kv, tensors):
    """None if a GGUF header is of a model the server runs (Qwen3.8-27B's text model, the first part of
    Qwen4-35B-A3B, Muse Glimmer, or NemoChonk Nano in one file or the first of several) with block types the engine
    runs, else why not (the engine checks the same, and every shape, when it loads the file)."""
    if "adapter.type" in kv:
        return "a LoRA adapter, not a model: name it in model.lora (QJET_LORA) beside the weights"
    arch = kv.get("general.architecture")
    dims = (kv.get(f"{arch}.embedding_length"), kv.get(f"{arch}.block_count"))
    split = kv.get("split.count") or 1
    if arch == "qwen4exp":
        if dims[0] != 2048 or kv.get("qwen4exp.expert_count") != 256 or kv.get("qwen4exp.ple.eos_token_id") is None:
            return f"not Qwen4-35B-A3B (qwen4exp, {dims[0]} wide, {kv.get('qwen4exp.expert_count')} experts; " \
                   "expected 2048, 256)"
        if split > 2 or kv.get("split.no", 0) != 0 or "token_embd.weight" not in tensors:
            return "expected a model in one file, or the first of two with the n-gram table in the second (as unsloth's " \
                   f"GGUF of Qwen4-35B-A3B; this file is {kv.get('split.no', 0) + 1} of {split})"
        if QWEN4_TABLE in tensors and (why := check_table(tensors)):
            return why
        skip = "blk.40."  # (the MTP layer, if any, is read from llama.cpp's MTP file)
        floats = QWEN4_FLOATS
        tensors = {n: t for n, t in tensors.items() if n != QWEN4_TABLE}
    elif arch == "qwen35" and dims[0] == 5120 and dims[1] in (64, 65):
        if split != 1:
            return f"split into {split} files, which the engine does not read for Qwen3.8-27B " \
                   "(llama-gguf-split --merge makes one file)"
        skip, floats = "blk.64.", None  # (the MTP layer is not read)
    elif arch == "muse-glimmer":
        if dims != (6656, 52):
            return f"not Muse Glimmer 1.5 30B (muse-glimmer, {dims[0]} wide, {dims[1]} blocks; expected 6656, 52)"
        if split != 1:
            return f"split into {split} files, which the engine does not read for Muse Glimmer " \
                   "(llama-gguf-split --merge makes one file)"
        skip, floats = "blk.52.", None
    elif arch == "nemochonk":
        if dims != (3072, 40) or kv.get("nemochonk.expert_count") != 512:
            return f"not NemoChonk Nano 95B A7B (nemochonk, {dims[0]} wide, {dims[1]} blocks, " \
                   f"{kv.get('nemochonk.expert_count')} experts; expected 3072, 40, 512)"
        if kv.get("split.no", 0) != 0:
            return f"expected the first of {split} files (this one is {kv.get('split.no', 0) + 1})"
        bad = sorted({type_name(t) for t, _ in tensors.values() if t not in ENGINE_TYPES and t not in (1, 30)})
        return f"block types the engine does not run: {', '.join(bad)}" if bad else None
    else:
        return f"not a model the server runs (architecture {arch}, {dims[0]} wide, {dims[1]} layers; expected " \
               "Qwen3.8-27B's text model, qwen35 5120 wide with 64 layers, Qwen4-35B-A3B, qwen4exp, Muse Glimmer " \
               "1.5 30B, muse-glimmer, or NemoChonk Nano, nemochonk)"
    bad = sorted({type_name(t) for n, (t, _) in tensors.items()
                  if t not in ENGINE_TYPES and not n.startswith(skip) and not (floats and t in (1, 30) and floats.search(n))
                  and not (arch == "qwen35" and t == 43 and QWEN35_F8.search(n))})
    if bad:
        return f"block types the engine does not run: {', '.join(bad)} (it runs " \
               f"{', '.join(v for v in map(type_name, sorted(ENGINE_TYPES)) if '_' in v or v.startswith('IQ') or v.endswith('FP4'))})"
    return None


def check_table(tensors):
    """None if a GGUF file holds the n-gram table of Qwen4-35B-A3B in a type the engine reads (QWEN4_TABLE_TYPES), else
    why not."""
    t = tensors.get(QWEN4_TABLE)
    if t is None:
        return f"no n-gram table ({QWEN4_TABLE}) in the file; model.ple_table (QWEN4_PLE_TABLE) names one in another file"
    if tuple(t[1]) != (160003584, 128):
        return f"another model's n-gram table ({' x '.join(map(str, t[1]))}; expected 160003584 x 128)"
    if t[0] not in QWEN4_TABLE_TYPES:
        return f"the n-gram table is {type_name(t[0])}; the engine reads it in {', '.join(map(type_name, QWEN4_TABLE_TYPES))}"
    return None
