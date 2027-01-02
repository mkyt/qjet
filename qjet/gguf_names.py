"""GGUF weights named the way llama.cpp names them: the files of a repository a name stands for.

A GGUF in WEIGHTS is one of
  - ORG/NAME:QUANT or ORG/NAME@REVISION:QUANT: the file of quantization QUANT in a Hugging Face repository, as
    llama.cpp's `-hf ORG/NAME:QUANT` picks it (e.g. unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL). ORG/NAME alone, for a
    repository of GGUF files, takes Q4_K_M as llama.cpp does, or the repository's only model file;
  - a path to a .gguf file, or to a single-file Basalt v2 pack of Qwen4-35B-A3B (.basalt: basalt.py).
A Basalt pack of a repository is named the same way, by the end of its file's name (ORG/NAME:NVFP4) or the whole name.
ORG/NAME alone is the repository's only pack; among several one must be named, even when this version reads only one of
them (Several), so that a name means the same file in every version. In a repository that also has GGUF files,
ORG/NAME alone and the quantizations mean those.
Qwen4-35B-A3B's n-gram table is in the second of its two files, in the model's when it is one file, or in a file of its
own that a setting names (pick_table).
"""

import pathlib
import re

GGUF_REPO = re.compile(r"([\w.-]+/[\w.-]+)(?:@([\w.-]+))?:([\w.+-]+(?:/[\w.+-]+)*)")
FILES = (".gguf", ".basalt")  # the files that hold a whole model with its tokenizer (header reads both)
DEFAULT_QUANT = "Q4_K_M"  # (llama.cpp's tag when none is given)
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$")


class NotThere(ValueError):
    """No file of the quantization among the files (pick): not downloaded, or not in the repository."""


class Several(ValueError):
    """Several Basalt packs (files) of which the name says no single one."""

    def __init__(self, text, files, names):
        super().__init__(f"{text}: {', '.join(tags(files, names))}")
        self.files = files


def is_pack(name):
    return str(name).lower().endswith(".basalt")


def stem_of(name):
    """A file's name without its folder and .gguf or .basalt."""
    name = pathlib.PurePosixPath(name).name
    return name[:-len(".basalt")] if is_pack(name) else name[:-len(".gguf")]


def parse(weights):
    """("repo", repo, revision or None, quant) for ORG/NAME[@REVISION]:QUANT, ("file", path) for a .gguf/.basalt path,
    else None (ORG/NAME alone is a repository of either kind: paths.engine_target looks at what was downloaded; some
    repositories of Basalt packs are called ORG/NAME.basalt)."""
    if m := GGUF_REPO.fullmatch(weights):
        return ("repo", m[1], m[2], m[3])
    if weights.lower().endswith(FILES):
        if is_pack(weights) and re.fullmatch(r"[\w.-]*\w[\w.-]*/[\w.-]+", weights) and not pathlib.Path(weights).exists():
            return None
        return ("file", pathlib.Path(weights))
    return None


# A file of Qwen4-35B-A3B's n-gram table alone, by the names in use: ple-<model>-BF16, <model>-PLE-Q8_0,
# <model>-ngram-IQ4_NL (not no-ple-<model>-IQ4_XS or <model>-IQ4_XS-engram_Q8, which are models).
TABLE_FILE = re.compile(r"^(ple|n-?gram|engram)[-_.]|(^|[-_.])(ple|n-?gram|engram)-[a-z0-9_]+$")


def is_table_file(name):
    return name.lower().endswith(".gguf") and bool(TABLE_FILE.search(pathlib.PurePosixPath(name).name[:-5].lower()))


def model_files(names):
    """The model files of a repository's listing: Basalt packs, and .gguf files except the vision projectors (mmproj),
    importance matrices (imatrix), llama.cpp's MTP and DFlash drafts (mtp-*, dflash-*), n-gram tables (is_table_file),
    the later parts of split files and the LoRA adapters beside Basalt packs."""
    out = [n for n in names if is_pack(n)]
    lora = re.compile(r"(^|[-_./])lora([-_./]|$)") if out else None
    for n in names:
        stem = pathlib.PurePosixPath(n).name
        low = stem.lower()
        if not low.endswith(".gguf") or lora and lora.search(n.lower()) or "mmproj" in low or "imatrix" in low or low.startswith(("mtp-", "dflash-")) \
                or is_table_file(n):
            continue
        m = SPLIT.search(stem_of(n))
        if m and int(m[1]) != 1:
            continue
        out.append(n)
    return sorted(out)


def packs_only(names):
    """Whether Basalt packs are all the weights of a repository: ORG/NAME alone then means its pack."""
    return bool(files := model_files(names)) and all(map(is_pack, files)) and not any(n.endswith(".safetensors") for n in names)


def matches(names, quant):
    """The model files that `quant` names (pick): the GGUF files of that quantization, else the Basalt packs whose name
    ends with it, those of exactly this last part first, or is it."""
    q, files = quant.lower(), model_files(names)
    ends = lambda stem: stem == q or any(stem.endswith(sep + q) for sep in "-._")  # noqa: E731
    gguf, packs = [f for f in files if not is_pack(f)], [f for f in files if is_pack(f)]
    return ([f for f in gguf if file_tag(f).lower() == q]  # (Q4_K_XL is not UD-Q4_K_XL when both are there)
            or [f for f in gguf if ends(SPLIT.sub("", stem_of(f)).lower()) or pathlib.PurePosixPath(f).parent.name.lower() == q]
            or [f for f in packs if f.lower() == q]
            or [f for f in packs if pathlib.PurePosixPath(f).name.lower() == q]
            or [f for f in packs if file_tag(f).lower() == q]
            or [f for f in packs if ends(stem_of(f).lower())])


def pick(names, quant):
    """The file of quantization `quant` among a repository's files, as llama.cpp matches a tag: a model file whose name
    ends with the tag (case-insensitive, after "-", "." or "_", before a split suffix), or the first part of the files
    in a folder named after it. quant None: Q4_K_M, else the only model file. ValueError lists the tags when none or
    several match. A split file is its first part (parts() names the others; check() says which models take one). A
    Basalt pack: matches(); quant None: the only one of a repository without GGUF model files, else Several."""
    files = model_files(names)
    if not files:
        raise NotThere("no GGUF model file or Basalt pack in the repository")
    if quant is None:
        gguf = [f for f in files if not is_pack(f)]
        if not gguf:
            if len(files) == 1:
                return files[0]
            raise Several("several Basalt packs; name one (ORG/NAME:PACK)", files, names)
        try:
            return pick(gguf, DEFAULT_QUANT)
        except NotThere:
            if len(gguf) == 1:
                return gguf[0]
            raise NotThere(f"no {DEFAULT_QUANT} file; name the quantization (ORG/NAME:QUANT): {', '.join(tags(files, names))}") from None
    hits = matches(names, quant)
    if not hits:
        raise NotThere(f"no {quant} file in the repository: {', '.join(tags(files, names))}")
    if len(hits) > 1:
        if is_pack(hits[0]):
            raise Several(f"several Basalt packs match {quant}", hits, names)
        raise ValueError(f"several files match {quant}: {', '.join(hits)}")
    return hits[0]


def table_files(names):
    """The files of a repository that may hold Qwen4-35B-A3B's n-gram table, as pick_table looks for them: the tables'
    own files, else the second of the models' two files, else the models in one file (not the Basalt packs)."""
    names = [n for n in names if not is_pack(n)]
    seconds = [n for n in names if (m := SPLIT.search(stem_of(n))) and int(m[1]) == int(m[2]) == 2]
    return [n for n in names if is_table_file(n)] or seconds or model_files(names)


def pick_table(names, quant):
    """The file of a repository that holds Qwen4-35B-A3B's n-gram table in quantization `quant` (None: the only one):
    a table's own file, else the second of a model's two files (`quant` is then the model's), else a model in one file
    (check_table says whether it has one). NotThere / ValueError as pick()."""
    names = [n for n in names if not is_pack(n)]
    seconds = [n for n in names if (m := SPLIT.search(stem_of(n))) and int(m[1]) == int(m[2]) == 2]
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
    m = SPLIT.search(stem_of(name))
    if not m or is_pack(name):
        return [name]
    stem = p.name[:m.start()]
    n = int(m[2])
    return [str(p.with_name(f"{stem}-{i:05d}-of-{n:05d}.gguf")) for i in range(1, n + 1)]


def companions(names, model_file, mmproj=True, mtp=True):
    """The files a model file of a repository comes with, by the repository's listing: the vision tower (the first
    mmproj*.gguf of its folder or the repository's top, as the engine looks for it: mmproj-BF16 before -F16 / -F32)
    and llama.cpp's MTP draft (mtp-*.gguf), for Qwen4-35B-A3B and NemoChonk Nano. A Basalt pack has all in itself."""
    if is_pack(model_file):
        return []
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
    if SPLIT.search(stem_of(f)) and p.parent.name:
        return p.parent.name
    parts = SPLIT.sub("", stem_of(f)).split("-")
    return "-".join(parts[-2:]) if len(parts) > 2 and parts[-2].upper() == "UD" else parts[-1]


# A part of a Basalt pack's name that says a format: NVFP4, MXFP8, STQ, EXL3, a GGUF's IQ3_S.
FORMAT = re.compile(r"(UD|BF16|F16|([A-Z]{2})?FP\d\w*|STQ\w*|EXL\d\w*|I?Q\d\w*)", re.I)


def tag_of(f, names):
    """What names a model file of a repository after the colon: a GGUF's file_tag; of a Basalt pack the end of its name
    from the format on (NVFP4, NVFP4-PLE-Q8_0), longer (1.8-NVFP4) up to the whole name or path until it is the only one."""
    if not is_pack(f):
        return file_tag(f)
    words = stem_of(f).split("-")
    for i in range(next((i for i, w in enumerate(words) if FORMAT.fullmatch(w)), 0), -1, -1):
        if matches(names, tag := "-".join(words[i:])) == [f]:
            return tag
    name = pathlib.PurePosixPath(f).name
    return name if matches(names, name) == [f] else f


def tags(files, names=None):
    return sorted({tag_of(f, names or files) for f in files})
