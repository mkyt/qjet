"""GGUF weights named the way llama.cpp names them, and the metadata of a GGUF file, with the Python standard library
only (the API server, the Windows package's downloader and the planner use it; reference/formats/gguf.py reads the
tensors).

A GGUF in WEIGHTS is one of
  - ORG/NAME:QUANT or ORG/NAME@REVISION:QUANT: the file of quantization QUANT in a Hugging Face repository, as
    llama.cpp's `-hf ORG/NAME:QUANT` picks it (e.g. unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL). ORG/NAME alone, for a
    repository of GGUF files, takes Q4_K_M as llama.cpp does, or the repository's only model file;
  - a path to a .gguf file, or to a single-file Basalt v2 pack of Qwen4-35B-A3B (.basalt: read_basalt).
The model is the one of the file's header (general.architecture): Qwen3.8-27B (qwen35), Qwen4-35B-A3B (qwen4exp),
Muse Glimmer 1.5 30B (muse-glimmer) or NemoChonk Nano 95B A7B (nemochonk). None needs anything else: the tokenizer,
the chat template and the end-of-turn tokens are made from the GGUF's (tokenizer_json, paths.gguf_model_dir), whose
vocabulary must be the model's (vocabulary_problem), and the vision tower is the repository's mmproj GGUF
(companions). Qwen4-35B-A3B's n-gram table is in the second of its two files, in the model's when it is one file, or in
a file of its own that a setting names (pick_table).
"""

import hashlib
import io
import json
import pathlib
import re
import struct

GGUF_REPO = re.compile(r"([\w.-]+/[\w.-]+)(?:@([\w.-]+))?:([\w.+-]+)")
FILES = (".gguf", ".basalt")  # the files that hold a whole model with its tokenizer (header reads both)
TEMPLATES = pathlib.Path(__file__).resolve().parents[1] / "frontend/templates"  # the server's own chat templates
DEFAULT_QUANT = "Q4_K_M"  # (llama.cpp's tag when none is given)
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$")
# general.architecture -> the model_type it stands for (engine/python/q27lib.py GGUF_ARCHS picks the library by it)
ARCHS = {"qwen35": "qwen3_5", "qwen4exp": "qwen4_moe", "muse-glimmer": "muse_glimmer",
         "nemochonk": "nemochonk"}
MODEL_NAMES = {"qwen3_5": "Qwen3.8-27B", "qwen4_moe": "Qwen4-35B-A3B",
               "muse_glimmer": "Muse Glimmer 1.5 30B", "nemochonk": "NemoChonk Nano 95B A7B"}

class NotThere(ValueError):
    """No file of the quantization among the files (pick): not downloaded, or not in the repository."""


_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
# The ggml types the engine runs (kernels.h GgType, and F32 for the norms and the GDN's small tensors); the others
# (F16 / BF16 matrices among them: unsloth's UD-Q8_K_XL) are refused before a download.
ENGINE_TYPES = {0: "F32", 2: "Q4_0", 3: "Q4_1", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
                16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
                23: "IQ4_XS", 29: "IQ1_M", 15: "Q8_K", 39: "MXFP4", 40: "NVFP4"}
GGML_NAMES = {1: "F16", 6: "Q5_0", 9: "Q8_1", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 43: "F8_E4M3", **ENGINE_TYPES}


def parse(weights):
    """("repo", repo, revision or None, quant) for ORG/NAME[@REVISION]:QUANT, ("file", path) for a .gguf/.basalt path,
    else None (ORG/NAME alone is a repository of either kind: paths.engine_target looks at what was downloaded)."""
    if weights.lower().endswith(FILES):
        return ("file", pathlib.Path(weights))
    m = GGUF_REPO.fullmatch(weights)
    return ("repo", m[1], m[2], m[3]) if m else None


# A file of Qwen4-35B-A3B's n-gram table alone, by the names in use: ple-<model>-BF16, <model>-PLE-Q8_0,
# <model>-ngram-IQ4_NL (not no-ple-<model>-IQ4_XS or <model>-IQ4_XS-engram_Q8, which are models).
TABLE_FILE = re.compile(r"^(ple|n-?gram|engram)[-_.]|(^|[-_.])(ple|n-?gram|engram)-[a-z0-9_]+$")


def is_table_file(name):
    return name.lower().endswith(".gguf") and bool(TABLE_FILE.search(pathlib.PurePosixPath(name).name[:-5].lower()))


def model_files(names):
    """The model files of a repository's listing: .gguf files except the vision projectors (mmproj), importance
    matrices (imatrix), llama.cpp's MTP and DFlash drafts (mtp-*, dflash-*), n-gram tables (is_table_file) and the
    later parts of split files."""
    out = []
    for n in names:
        stem = pathlib.PurePosixPath(n).name
        low = stem.lower()
        if not low.endswith(".gguf") or "mmproj" in low or "imatrix" in low or low.startswith(("mtp-", "dflash-")) \
                or is_table_file(n):
            continue
        m = SPLIT.search(stem[:-5])
        if m and int(m[1]) != 1:
            continue
        out.append(n)
    return sorted(out)


def pick(names, quant):
    """The file of quantization `quant` among a repository's files, as llama.cpp matches a tag: a model file whose name
    ends with the tag (case-insensitive, after "-", "." or "_", before a split suffix), or the first part of the files
    in a folder named after it. quant None: Q4_K_M, else the only model file. ValueError lists the tags when none or
    several match. A split file is its first part (parts() names the others; check() says which models take one)."""
    files = model_files(names)
    if not files:
        raise NotThere("no GGUF model file in the repository")
    if quant is None:
        try:
            return pick(names, DEFAULT_QUANT)
        except NotThere:
            if len(files) == 1:
                return files[0]
            raise NotThere(f"no {DEFAULT_QUANT} file; name the quantization (ORG/NAME:QUANT): {', '.join(tags(files))}") from None
    q = quant.lower()
    hits = [f for f in files if file_tag(f).lower() == q]  # (Q4_K_XL is not UD-Q4_K_XL when both are there)
    if not hits:
        for f in files:
            p = pathlib.PurePosixPath(f)
            stem = SPLIT.sub("", p.name[:-5]).lower()
            if stem == q or any(stem.endswith(sep + q) for sep in "-._") or p.parent.name.lower() == q:
                hits.append(f)
    if not hits:
        raise NotThere(f"no {quant} file in the repository: {', '.join(tags(files))}")
    if len(hits) > 1:
        raise ValueError(f"several files match {quant}: {', '.join(hits)}")
    return hits[0]


def table_files(names):
    """The files of a repository that may hold Qwen4-35B-A3B's n-gram table, as pick_table looks for them: the tables'
    own files, else the second of the models' two files, else the models in one file."""
    seconds = [n for n in names if (m := SPLIT.search(pathlib.PurePosixPath(n).name[:-5])) and int(m[1]) == int(m[2]) == 2]
    return [n for n in names if is_table_file(n)] or seconds or model_files(names)


def pick_table(names, quant):
    """The file of a repository that holds Qwen4-35B-A3B's n-gram table in quantization `quant` (None: the only one):
    a table's own file, else the second of a model's two files (`quant` is then the model's), else a model in one file
    (check_table says whether it has one). NotThere / ValueError as pick()."""
    seconds = [n for n in names if (m := SPLIT.search(pathlib.PurePosixPath(n).name[:-5])) and int(m[1]) == int(m[2]) == 2]
    for files in ([n for n in names if is_table_file(n)], seconds):
        hits = [f for f in files if quant is None or file_tag(f).lower() == quant.lower()]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise ValueError(f"several n-gram tables; name one: {', '.join(tags(hits))}")
    try:
        return pick(names, quant)
    except NotThere:
        have = tags([n for n in names if is_table_file(n)] + seconds)
        raise NotThere(f"no {quant or 'n-gram table'} file in the repository" + (f": {', '.join(have)}" if have else "")) from None


def parts(name):
    """All the files of a split GGUF from its first part's name ("dir/m-00001-of-00002.gguf"), else [name]."""
    p = pathlib.PurePosixPath(name)
    m = SPLIT.search(p.name[:-5])
    if not m:
        return [name]
    stem = p.name[:m.start()]
    n = int(m[2])
    return [str(p.with_name(f"{stem}-{i:05d}-of-{n:05d}.gguf")) for i in range(1, n + 1)]


def companions(names, model_file, mmproj=True, mtp=True):
    """The files a model file of a repository comes with, by the repository's listing: the vision tower (the first
    mmproj*.gguf of its folder or the repository's top, as the engine looks for it: mmproj-BF16 before -F16 / -F32)
    and llama.cpp's MTP draft (mtp-*.gguf), for Qwen4-35B-A3B and NemoChonk Nano."""
    folder = str(pathlib.PurePosixPath(model_file).parent)
    out = []
    if mmproj:
        for where in dict.fromkeys((folder, ".")):
            found = sorted(n for n in names if str(pathlib.PurePosixPath(n).parent) == where
                           and pathlib.PurePosixPath(n).name.lower().startswith("mmproj") and n.lower().endswith(".gguf"))
            if found:
                out.append(found[0])
                break
    if mtp:
        found = sorted(n for n in names if pathlib.PurePosixPath(n).name.lower().startswith("mtp-") and n.lower().endswith(".gguf"))
        out += found[:1]
    return out


def file_tag(f):
    """The quantization tag of a model file: the folder of a split file, else the part of the name after the last
    "-" (with unsloth's "UD-" prefix), e.g. Qwen3.8-27B-UD-Q4_K_XL.gguf -> UD-Q4_K_XL."""
    p = pathlib.PurePosixPath(f)
    if SPLIT.search(p.name[:-5]) and p.parent.name:
        return p.parent.name
    parts = SPLIT.sub("", p.name[:-5]).split("-")
    return "-".join(parts[-2:]) if len(parts) > 2 and parts[-2].upper() == "UD" else parts[-1]


def tags(files):
    return sorted({file_tag(f) for f in files})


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


def read_basalt(read_at, size):
    """Read the v2 directory and metadata via read_at(offset, length), also usable with HTTP ranges."""
    raw = read_at(0, 65536)
    if len(raw) != 65536:
        raise ValueError("truncated Basalt directory")
    magic, version, count, length = struct.unpack_from("<8sIIQ", raw)
    if (magic, version, length) != (b"BASALTMF", 2, size) or count > 511:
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


def basalt_header(sections, model):
    """Return the model's GGUF-style header or raise ValueError with the compatibility problem."""
    try:
        kv = dict(model["gguf_kv"])
        if model_type(kv) != "qwen4_moe":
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
            if typ not in GGML_NAMES or typ == 43:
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
        if why := check_table(pool):
            raise ValueError(why)
        # Expose the file-backed embeddings. Other weights are adapted by the model loader.
        tensors = {name: pool[name] for name in ("token_embd.weight", QWEN4_TABLE)}
        if why := check(kv, tensors):
            raise ValueError(why)
        kv.setdefault("general.name", model.get("name", "Qwen4-35B-A3B"))
        if not kv.get("tokenizer.chat_template"):
            if kv.get("tokenizer.chat_protocol", "qwen4") != "qwen4":
                raise ValueError("unsupported Basalt chat protocol")
            kv["tokenizer.chat_template"] = (TEMPLATES / "qwen4.jinja").read_text(encoding="utf-8")
        return kv, tensors
    except (AttributeError, KeyError, TypeError, IndexError) as e:
        raise ValueError(f"invalid Basalt metadata: {e}") from e


def basalt_problem(sections, model):
    """None or a reason for rejecting read_basalt's result, without reading any weight data."""
    try:
        kv, _ = basalt_header(sections, model)
        return vocabulary_problem(kv)
    except (ValueError, KeyError, IndexError, TypeError) as e:
        return str(e)


def header(path):
    """read_header of a local file (cached by path, size and modification time)."""
    path = pathlib.Path(path)
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _cache:
        with path.open("rb") as f:
            if path.suffix.lower() == ".basalt":
                def read_at(offset, length):
                    f.seek(offset)
                    return f.read(length)
                _cache[key] = basalt_header(*read_basalt(read_at, st.st_size))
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
QWEN4_TABLE_TYPES = {20: "IQ4_NL", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 1: "F16", 30: "BF16"}
QWEN4_TABLE = "per_layer_token_embd.weight"


def type_name(t):
    return ENGINE_TYPES.get(t) or GGML_NAMES.get(t) or f"type {t}"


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
    bad = sorted({GGML_NAMES.get(t, f"type {t}") for n, (t, _) in tensors.items()
                  if t not in ENGINE_TYPES and not n.startswith(skip) and not (floats and t in (1, 30) and floats.search(n))
                  and not (arch == "qwen35" and t == 43 and QWEN35_F8.search(n))})
    if bad:
        return f"block types the engine does not run: {', '.join(bad)} (it runs " \
               f"{', '.join(v for v in ENGINE_TYPES.values() if '_' in v or v.startswith('IQ') or v.endswith('FP4'))})"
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
        return f"the n-gram table is {type_name(t[0])}; the engine reads it in {', '.join(QWEN4_TABLE_TYPES.values())}"
    return None


# Token ids the engines are built for (Qwen3.8-27B and Qwen4-35B-A3B share the vocabulary): the end of a turn, the
# vision marks and the reasoning marks.
QWEN_TOKENS = {248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>", 248053: "<|vision_start|>",
               248054: "<|vision_end|>", 248056: "<|image_pad|>", 248057: "<|video_pad|>", 248068: "<think>",
               248069: "</think>"}


# The same for NemoChonk Nano: the end of a turn and the marks of its chat format
NEMOCHONK_TOKENS = {1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 9: "[TOOL_CALLS]", 32: "[ARGS]", 34: "[THINK]",
                    35: "[/THINK]", 36: "[MODEL_SETTINGS]"}


# The same for Muse Glimmer: the ends of a text and a turn, the marks of its messages, images and videos
GLIMMER_TOKENS = {200000: "<|begin_of_text|>", 200001: "<|end_of_text|>", 200007: "<|eom|>", 200008: "<|eot|>",
                  200018: "<|finetune_right_pad|>", 200022: "<|start|>", 200023: "<|message|>", 200080: "<|image_start|>",
                  200081: "<|image_end|>", 200082: "<|vid_start|>", 200083: "<|vid_end|>",
                  200087: "<|vid_frame_separator|>", 200091: "<|video|>", 200092: "<|patch|>"}


def vocabulary_problem(kv):
    """None if a GGUF's vocabulary is its model's (Qwen's, Muse Glimmer's or NemoChonk's), as the engines read it (its
    tokenizer made by tokenizer_json, the ids of QWEN_TOKENS, GLIMMER_TOKENS or NEMOCHONK_TOKENS, a chat template), else
    why not."""
    if model_type(kv) == "nemochonk":  # (the server's own chat template: paths.NEMOCHONK_TEMPLATE)
        tokens = kv.get("tokenizer.ggml.tokens") or []
        if kv.get("tokenizer.ggml.pre") not in TEKKEN_PATTERNS or len(tokens) != 262144:
            return f"another vocabulary than NemoChonk's (pre {kv.get('tokenizer.ggml.pre')}, {len(tokens)} tokens)"
        bad = [f"{i}: {t}" for i, t in NEMOCHONK_TOKENS.items() if tokens[i] != t]
        return f"another vocabulary than NemoChonk's (expected {', '.join(bad)})" if bad else None
    try:
        tok = tokenizer_json(kv)
    except (ValueError, KeyError) as e:
        return str(e)
    tokens = kv["tokenizer.ggml.tokens"]
    if model_type(kv) == "muse_glimmer":
        bad = [f"{i}: {t}" for i, t in GLIMMER_TOKENS.items() if i >= len(tokens) or tokens[i] != t]
        if len(tokens) != 202048 or len(tok["model"]["vocab"]) != 200000 or bad:
            return f"another vocabulary than Muse Glimmer's ({len(tokens)} tokens, {len(tok['model']['vocab'])} of them " \
                   f"normal{'; expected ' + ', '.join(bad) if bad else ''})"
        return None if kv.get("tokenizer.chat_template") else "no chat template (tokenizer.chat_template)"
    if len(tokens) > 248320 or len(tok["model"]["vocab"]) != 248044:
        return f"another vocabulary than Qwen's ({len(tokens)} tokens, {len(tok['model']['vocab'])} of them normal)"
    bad = [f"{i}: {t}" for i, t in QWEN_TOKENS.items() if i >= len(tokens) or tokens[i] != t]
    if bad:
        return f"another vocabulary than Qwen's (expected {', '.join(bad)})"
    if not kv.get("tokenizer.chat_template"):
        return "no chat template (tokenizer.chat_template)"
    return None


def special_tokens(kv):
    """{bos_token: text, eos_token: ..., ...} of a GGUF's special token ids, as transformers passes them to a
    template."""
    tokens = kv.get("tokenizer.ggml.tokens") or []
    out = {}
    for name in ("bos", "eos", "unknown", "padding"):
        i = kv.get(f"tokenizer.ggml.{name}_token_id")
        if isinstance(i, int) and 0 <= i < len(tokens):
            out[{"unknown": "unk", "padding": "pad"}.get(name, name) + "_token"] = tokens[i]
    return out


# The pre-tokenizer of Qwen's byte-level BPE (Qwen3.5 / Qwen3.8 and Qwen4: llama.cpp's "qwen35" / "qwen4"), as
# tokenizer.json writes it.
QWEN_PRETOKENIZE = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
# Muse Glimmer's (llama.cpp's "inkling2")
GLIMMER_PRETOKENIZE = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
PRETOKENIZERS = {"qwen35": QWEN_PRETOKENIZE, "qwen4": QWEN_PRETOKENIZE, "inkling2": GLIMMER_PRETOKENIZE}
# Mistral's tekken vocabularies by llama.cpp's name: the pattern of the release's tekken.json (v15)
TEKKEN_PATTERNS = {"tekken-num3": (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")}
# Added tokens that are text in Qwen's tokenizers ("special": false, so decoding keeps them): the reasoning, tool call
# and code completion marks. A GGUF marks every added token as a control token.
TEXT_TOKENS = re.compile(r"</?(think|tool_call|tool_response)>|<\|fim_\w+\|>|<\|repo_name\|>|<\|file_sep\|>")


def tokenizer_json(kv):
    """A tokenizer.json (dict) of a GGUF's vocabulary, as Qwen's own: the byte-level BPE of tokenizer.ggml.tokens and
    merges, its control and user-defined tokens as added tokens (the unused padding entries are left out). ValueError
    for a vocabulary that is not Qwen's kind (another tokenizer model or pre-tokenizer). A tekken vocabulary
    (TEKKEN_PATTERNS) as the release's converted one (tekken.convert)."""
    if (pattern := TEKKEN_PATTERNS.get(kv.get("tokenizer.ggml.pre"))) and kv.get("tokenizer.ggml.model") == "gpt2":
        from . import tekken

        n = kv["tokenizer.ggml.token_type"].index(1)  # (the special tokens come first)
        tokens = kv["tokenizer.ggml.tokens"]
        return tekken.tokenizer_json(tokens[:n], tokens[n:], [m.split(" ", 1) for m in kv["tokenizer.ggml.merges"]], pattern)
    pre = kv.get("tokenizer.ggml.pre")
    if pre == "llama4" and model_type(kv) == "muse_glimmer":  # (some GGUFs of Muse Glimmer say so: the same pattern)
        pre = "inkling2"
    if kv.get("tokenizer.ggml.model") != "gpt2" or pre not in PRETOKENIZERS:
        raise ValueError(f"not a vocabulary the server knows (tokenizer.ggml.model {kv.get('tokenizer.ggml.model')}, "
                         f"pre {kv.get('tokenizer.ggml.pre')})")
    tokens, types, merges = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"], kv["tokenizer.ggml.merges"]
    vocab, added = {}, []
    for i, (t, ty) in enumerate(zip(tokens, types)):
        if ty == 1:  # (normal)
            vocab[t] = i
        elif ty in (3, 4):  # (control, user-defined)
            added.append({"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": not TEXT_TOKENS.fullmatch(t)})
    if pre == "inkling2":
        bos = kv["tokenizer.ggml.bos_token_id"]
        return _glimmer_tokenizer(tokens[bos], bos, vocab, added, merges)
    byte_level = {"add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": PRETOKENIZERS[pre]}, "behavior": "Isolated",
                 "invert": False},
                dict(type="ByteLevel", **byte_level)]},
            "post_processor": dict(type="ByteLevel", **byte_level), "decoder": dict(type="ByteLevel", **byte_level),
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                      "vocab": vocab, "merges": [m.split(" ", 1) for m in merges]}}


def _glimmer_tokenizer(bos, bos_id, vocab, added, merges):
    """tokenizer_json() of Muse Glimmer: its checkpoint's file (no normalizer, the text after <|begin_of_text|>)."""
    text = {"Sequence": {"id": "A", "type_id": 0}}
    first = {"SpecialToken": {"id": bos, "type_id": 0}}
    pair = [first, text, {"SpecialToken": {"id": bos, "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}]
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": GLIMMER_PRETOKENIZE}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
            "post_processor": {"type": "TemplateProcessing", "single": [first, text], "pair": pair,
                               "special_tokens": {bos: {"id": bos, "ids": [bos_id], "tokens": [bos]}}},
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                      "vocab": vocab, "merges": [m.split(" ", 1) for m in merges]}}


def vocabulary_digest(tok):
    """(vocabulary, added tokens) of a tokenizer.json (dict, also tokenizer_json's) as two short digests: the first of
    what gives the normal token ids their meaning (model type, vocabulary, merges), the second of the added tokens'
    ids and texts. Qwen's tokenizer.json and a GGUF of Qwen's vocabulary give the same digests; the models' files
    (frontend/models/*.toml) hold their own."""
    model = tok["model"]
    merges = [m if isinstance(m, str) else " ".join(m) for m in model.get("merges", ())]
    vocab = json.dumps([model.get("type"), model.get("vocab"), merges], sort_keys=True)
    added = json.dumps(sorted((a["id"], a["content"]) for a in tok.get("added_tokens", ())))
    return hashlib.sha256(vocab.encode()).hexdigest()[:16], hashlib.sha256(added.encode()).hexdigest()[:16]


def template_digest(text):
    """A chat template's text as a short digest (the models' files name the templates they know by it)."""
    return hashlib.sha256(text.encode()).hexdigest()[:16] if isinstance(text, str) and text.strip() else None
