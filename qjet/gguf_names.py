"""GGUF weights named the way llama.cpp names them: the files of a repository a name stands for.

A GGUF in WEIGHTS is one of
  - ORG/NAME:QUANT or ORG/NAME@REVISION:QUANT: the file of quantization QUANT in a Hugging Face repository, as
    llama.cpp's `-hf ORG/NAME:QUANT` picks it (e.g. unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL). ORG/NAME alone, for a
    repository of GGUF files, takes Q4_K_M as llama.cpp does, or the repository's only model file;
  - a path to a .gguf file, or to a single-file Basalt v2 pack of Qwen4-35B-A3B (.basalt: basalt.py).
Qwen4-35B-A3B's n-gram table is in the second of its two files, in the model's when it is one file, or in a file of its
own that a setting names (pick_table).
"""

import pathlib
import re

GGUF_REPO = re.compile(r"([\w.-]+/[\w.-]+)(?:@([\w.-]+))?:([\w.+-]+)")
FILES = (".gguf", ".basalt")  # the files that hold a whole model with its tokenizer (header reads both)
DEFAULT_QUANT = "Q4_K_M"  # (llama.cpp's tag when none is given)
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$")


class NotThere(ValueError):
    """No file of the quantization among the files (pick): not downloaded, or not in the repository."""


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
