"""Which files on this system a name stands for: model.weights, a drafter, an n-gram table, a commit of a downloaded
repository (no PyTorch, so the API server can use it)."""

import json
import os
import pathlib
import re

from . import checkpoints, gguf_names, gguf_tokenizer, ggufmeta, model_dirs, releases

HF_HUB = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface")) / "hub"

# Development copy on the Linux file system (gitignored): the HF cache on /mnt/d loads at ~1.1 GB/s,
# a copy here comes from the page cache. Used when present, e.g.
#   cp -L <HF cache>/models--nvidia--Qwen3.8-27B-NVFP4/snapshots/<rev>/* cache/weights/nvidia--Qwen3.8-27B-NVFP4/<rev>/
LOCAL_COPIES = pathlib.Path(__file__).resolve().parents[1] / "cache/weights"
# A local build of the gdnfp4 weight variant (scripts/build-gdnfp4.sh: a shard of NVFP4 GDN projections + links to TARGET),
# used when the published GDNFP4 is not downloaded. Its outputs are the same as the published one's.
GDNFP4_DIR = "allfp4-gdn"


def snapshot(repo: str, rev: str) -> pathlib.Path:
    local = LOCAL_COPIES / repo.replace("/", "--") / rev
    if (local / "config.json").is_file():
        return local
    path = HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    if not path.is_dir():
        raise FileNotFoundError(f"{repo}@{rev} is not in {HF_HUB} (scripts/download-weights.sh)")
    return path


def gguf_file(repo: str, rev: str, name: str) -> pathlib.Path:
    """A GGUF file of a pinned revision: the local copy (cache/weights/<repo>/<rev>/<name>) or the HF cache."""
    for base in (LOCAL_COPIES / repo.replace("/", "--") / rev, HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / rev):
        if (base / name).is_file():
            return base / name
    raise FileNotFoundError(f"{repo}@{rev}/{name} is not in {LOCAL_COPIES} or {HF_HUB}")


def draft_snapshot(spec: str | None = None) -> pathlib.Path:
    """The draft checkpoint of a SPEC value (dspine | dflash2; default $SPEC, else dspine, as the server)."""
    return snapshot(*checkpoints.DRAFTS[spec or os.environ.get("SPEC") or "dspine"])


def qwen4_model() -> pathlib.Path:
    """The tested Qwen4-35B-A3B GGUF (QWEN4_TESTED), for the tests and scripts."""
    try:
        return gguf_file(*checkpoints.QWEN4)
    except FileNotFoundError:
        raise FileNotFoundError(f"{checkpoints.QWEN4_TESTED} is not downloaded: "
                                f"scripts/download_weights.py --weights {checkpoints.QWEN4_TESTED}") from None


def qwen4_tokenizer(gguf=None) -> pathlib.Path:
    """The tokenizer.json of a Qwen4-35B-A3B GGUF (default the tested one), as the server reads it."""
    return model_dirs.gguf_model_dir(gguf or qwen4_model()) / "tokenizer.json"


def qwen4_drafts(gguf=None, kind=None) -> str | None:
    """The drafters of a Qwen4-35B-A3B GGUF (default the tested one) downloaded, as the engine takes them
    (comma-separated: llama.cpp's MTP GGUF of its repository, the DFlash 2 directory), or None. kind "mtp" or
    "dflash": that drafter only (each takes VRAM from the KV: the MTP GGUF about 0.9 GiB and a KV layer, DFlash 2
    about 0.7 GiB). The directory of the safetensors release (qwen4_release) has the MTP block itself."""
    gguf = pathlib.Path(gguf or qwen4_model())
    out = []
    if kind in (None, "mtp") and releases.qwen4_release(gguf):
        out.append(str(gguf))
    elif kind in (None, "mtp"):
        try:  # (a GGUF of unsloth's repository: the pinned, updated MTP GGUF when downloaded, else the one next to it)
            if checkpoints.QWEN4[0].replace("/", "--") in str(gguf):
                out.append(str(gguf_file(*checkpoints.QWEN4_MTP)))
        except FileNotFoundError:
            pass
        for d in (gguf.parent, gguf.parent.parent) if not out else ():
            found = sorted(d.glob("mtp-*.gguf")) + sorted(d.glob("*/mtp-*.gguf"))
            if found:
                out.append(str(found[0]))
                break
    if kind in (None, "dflash"):
        try:
            out.append(str(snapshot(*checkpoints.QWEN4_DFLASH2)))
        except FileNotFoundError:
            pass
    return ",".join(out) or None


def qwen4_spec_drafts(gguf=None, spec=None) -> str | None:
    """The drafter a server of a Qwen4-35B-A3B GGUF loads for QWEN4_SPEC (`spec`, default the variable): the one it
    names (dflash:D, mtp:D), none for none; unset: DFlash 2, or the MTP GGUF when DFlash 2 is not downloaded."""
    spec = os.environ.get("QWEN4_SPEC", "") if spec is None else spec
    name = spec.split(":")[0]
    if name == "none":
        return None
    if name in ("dflash", "mtp"):
        draft = qwen4_drafts(gguf, name)
        if name == "mtp" and not draft:
            # The engine accepts shard one itself as the MTP GGUF. Only opt
            # into this extra allocation when MTP was requested explicitly.
            target = gguf or qwen4_model()
            if "blk.40.nextn.eh_proj.weight" in ggufmeta.header(target)[1]:
                return str(target)
        return draft
    return qwen4_drafts(gguf, "dflash") or qwen4_drafts(gguf, "mtp")


def gguf_model_type(path) -> str | None:
    """The model_type of a GGUF file's header (ggufmeta.ARCHS), or None."""
    try:
        return ggufmeta.model_type(ggufmeta.header(path)[0])
    except (OSError, ValueError, KeyError):
        return None


def model_type(weights: str) -> str:
    """The model WEIGHTS name (qwen3_5: Qwen3.8-27B, qwen4_moe: Qwen4-35B-A3B, muse_glimmer: Muse Glimmer 1.5 30B,
    nemochonk: NemoChonk Nano 95B A7B): a GGUF's by its header, a checkpoint's by its config.json (the names of
    RELEASES: the tested ones), else Qwen3.8-27B's.
    FileNotFoundError when a GGUF is not downloaded."""
    gguf = gguf_path(weights)
    if gguf:
        return gguf_model_type(gguf) or "qwen3_5"
    if weights == "glimmer":
        return "muse_glimmer"
    if weights == "nemochonk":
        return "nemochonk"
    if weights == "qwen4-nvfp4":
        return "qwen4_moe"
    if weights in checkpoints.WEIGHT_VARIANTS:
        return "qwen3_5"
    try:
        cfg = json.loads((engine_target(weights) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, FileNotFoundError):
        return "qwen3_5"
    return cfg["model_type"] if cfg.get("model_type") in ("muse_glimmer", "nemochonk", "qwen4_moe") else "qwen3_5"


def engine_source(weights) -> str:
    """What the engine opens for a WEIGHTS value whose model directory is a made one (NemoChonk Nano, Qwen4-35B-A3B): the
    release's directory or the GGUF (first) file."""
    cfg = json.loads((engine_target(weights) / "config.json").read_text(encoding="utf-8"))
    return cfg.get("release") or cfg["gguf"]


# Another checkpoint of the model on the Hugging Face Hub, e.g. a fine-tune quantized like NVIDIA's (modelopt) or
# QUASAR (compressed-tensors): "org/name" (its main branch) or "org/name@revision" (a commit, branch or tag).
HF_REPO = re.compile(r"[\w.-]+/[\w.-]+(@[\w.-]+)?")


def hf_repo(weights: str):
    """(repo, revision or None) if `weights` names a Hugging Face repository (not a weight variant or an existing path)."""
    if weights in checkpoints.WEIGHT_VARIANTS or not HF_REPO.fullmatch(weights) or pathlib.Path(weights).exists():
        return None
    repo, _, rev = weights.partition("@")
    return repo, rev or None


def version_ref(repo: str, tag: str | None, kind: str = "weights") -> pathlib.Path:
    """The file with the commit a name without a revision stays at on this system: refs/qjet/<tag> for one of several
    files of a repository (a GGUF's quantization; kind "table": an n-gram table's; "lora": an adapter's folder or file), so
    that updating one leaves the others where they are, else refs/main."""
    refs = HF_HUB / f"models--{repo.replace('/', '--')}" / "refs"
    if not tag:
        return refs / "main"
    return refs / "qjet" / (("" if kind == "weights" else kind + "--") + re.sub(r"[^\w.-]+", "--", tag.lower()))


def commit_of(repo: str, rev: str | None = None, tag: str | None = None, kind: str = "weights") -> str:
    """The commit of a downloaded repository's commit, branch or tag (default: version_ref's, else main), through the
    cache's refs/, as huggingface_hub and scripts/download_weights.py record them. A release without a revision: the
    tested commit, as the download script takes it, unless main was downloaded."""
    if not rev and tag and (ref := version_ref(repo, tag, kind)).is_file():
        return ref.read_text(encoding="utf-8").strip()
    if not rev and not (HF_HUB / f"models--{repo.replace('/', '--')}" / "refs" / "main").is_file():
        rev = dict(checkpoints.RELEASES.values()).get(repo)
    rev = rev or "main"
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        ref = HF_HUB / f"models--{repo.replace('/', '--')}" / "refs" / rev
        if not ref.is_file():
            raise FileNotFoundError(f"{repo}@{rev} is not in {HF_HUB} (scripts/download_weights.py --weights {repo})")
        rev = ref.read_text(encoding="utf-8").strip()
    return rev


def repo_snapshot(repo: str, rev: str | None = None) -> pathlib.Path:
    """The downloaded snapshot of a repository at a commit, or at a branch or tag (default main)."""
    return snapshot(repo, commit_of(repo, rev))


def gguf_files(snap: pathlib.Path):
    """The .gguf files and Basalt packs of a snapshot directory, relative ("dir/name.gguf")."""
    return sorted(str(f.relative_to(snap)).replace(os.sep, "/") for end in gguf_names.FILES for f in snap.rglob("*" + end) if f.is_file())


def gguf_path(weights: str):
    """The GGUF file a WEIGHTS value names (ggufmeta: ORG/NAME[@REVISION]:QUANT, a .gguf or .basalt path, or ORG/NAME
    of a downloaded repository of GGUF files or of one Basalt pack), else None. FileNotFoundError when it is not downloaded, ValueError when the
    quantization names no single file."""
    spec = gguf_names.parse(weights)
    if spec is None:
        repo = hf_repo(weights)
        if not repo:
            return None
        try:
            snap = repo_snapshot(*repo)
        except FileNotFoundError:
            return None
        files = gguf_files(snap)
        if not gguf_names.model_files(files) or (snap / "config.json").is_file() and not (
                gguf_names.packs_only(files) and not any(snap.rglob("*.safetensors"))):
            return None
        return snap / gguf_names.pick(files, None)
    if spec[0] == "file":
        if not spec[1].is_file():
            raise FileNotFoundError(f"{weights}: no such file")
        return spec[1]
    _, repo, rev, quant = spec
    missing = FileNotFoundError(f"{weights} is not downloaded (scripts/download_weights.py --weights {weights})")
    try:
        commit = commit_of(repo, rev, quant)
    except FileNotFoundError:
        raise missing from None
    for snap in (LOCAL_COPIES / repo.replace("/", "--") / commit,
                 HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / commit):
        files = gguf_files(snap) if snap.is_dir() else []
        if gguf_names.model_files(files):
            try:
                return snap / gguf_names.pick(files, quant)
            except gguf_names.NotThere:  # (several files match, or a split file: ValueError)
                pass
    raise missing


def table_path(value: str) -> pathlib.Path:
    """The GGUF file of Qwen4-35B-A3B's n-gram table that a QWEN4_PLE_TABLE value names: a .gguf file, or
    ORG/NAME[@REVISION][:QUANT] of a downloaded repository (gguf_names.pick_table: a repository of tables, or the table of
    a model's quantization). FileNotFoundError when it is not downloaded, ValueError when it names no single file."""
    spec = gguf_names.parse(value)
    if spec and spec[0] == "file":
        if not spec[1].is_file():
            raise FileNotFoundError(f"model.ple_table: {value}: no such file")
        return spec[1]
    repo, rev, quant = spec[1:] if spec else (*(hf_repo(value) or (None, None)), None)
    if not repo:
        raise ValueError(f"model.ple_table: a .gguf file or ORG/NAME[@REVISION][:QUANT], not {value!r}")
    missing = f"model.ple_table: {value} is not downloaded (scripts/download_weights.py with the model's weights)"
    try:
        commit = commit_of(repo, rev, quant, "table")
    except FileNotFoundError:
        raise FileNotFoundError(missing) from None
    for snap in (LOCAL_COPIES / repo.replace("/", "--") / commit,
                 HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / commit):
        try:
            return snap / gguf_names.pick_table(gguf_files(snap) if snap.is_dir() else [], quant)
        except gguf_names.NotThere:
            pass
    raise FileNotFoundError(missing)


def release_table() -> pathlib.Path:
    """The n-gram table Qwen4-35B-A3B's NVFP4 release runs with: the tested GGUF's (QWEN4_TESTED), or that of another
    downloaded version of it, the one in use first (unsloth's update of the model file left the table as it was, and the
    tested version may have been deleted since). FileNotFoundError when none is here."""
    try:
        return table_path(checkpoints.QWEN4_TESTED)
    except FileNotFoundError:
        repo, quant = checkpoints.QWEN4[0], checkpoints.QWEN4_TESTED.rpartition(":")[2]
        try:
            now = commit_of(repo, None, quant)
        except FileNotFoundError:
            now = None
        snaps = (HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots").glob("*")
        for snap in sorted(snaps, key=lambda s: (s.name != now, s.name)):
            try:
                return snap / gguf_names.pick_table(gguf_files(snap), quant)
            except gguf_names.NotThere:
                pass
        raise


def draft_path(value: str) -> pathlib.Path:
    """The folder of the DFlash 2 drafter a QJET_DRAFT_MODEL value (model.draft_model) names: a folder, or ORG/NAME[@REVISION]
    of a downloaded repository. FileNotFoundError when it is not there, ValueError for another kind of name."""
    from qjet import drafters

    if parts := name_parts(value, "draft"):
        try:
            path = snapshot(parts[0], commit_of(*parts[:2]))
            drafters.files([f.name for f in path.iterdir()])
            return path
        except (FileNotFoundError, ValueError):
            raise FileNotFoundError(f"model.draft_model: {value} is not downloaded (scripts/download_weights.py with the "
                                    "model's weights)") from None
    path = pathlib.Path(value)
    if path.is_dir():
        return path
    if path.is_absolute():
        raise FileNotFoundError(f"model.draft_model: {value}: no such folder")
    raise ValueError(f"model.draft_model: {drafters.FORM}, not {value!r}")


def qwen4_table(path) -> pathlib.Path:
    """The file the n-gram table of a Qwen4-35B-A3B GGUF comes from: QWEN4_PLE_TABLE's, else the second of its two
    files, else the model's file."""
    if value := os.environ.get("QWEN4_PLE_TABLE"):
        return table_path(value)
    path = pathlib.Path(path)
    return path.with_name(pathlib.PurePosixPath(gguf_names.parts(path.name)[-1]).name)


def gguf_problem(path) -> str | None:
    """None if the server runs a GGUF: the Qwen3.8-27B text model, Qwen4-35B-A3B, Muse Glimmer or
    NemoChonk Nano in block types the engine runs, with the model's vocabulary (gguf_tokenizer.vocabulary_problem) and, for
    Qwen4-35B-A3B, an n-gram table (qwen4_table)."""
    try:
        kv, tensors = ggufmeta.header(path)
    except (OSError, ValueError, KeyError) as e:
        return f"{path}: {e}"
    why = ggufmeta.check(kv, tensors)
    if why:
        return why
    st = pathlib.Path(path).stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _vocab_checked:  # (the stats page asks again and again; the vocabulary is 248K tokens)
        _vocab_checked[key] = gguf_tokenizer.vocabulary_problem(kv)
    if _vocab_checked[key]:
        return _vocab_checked[key]
    if ggufmeta.model_type(kv) == "qwen4_moe":
        try:
            table = qwen4_table(path)
        except (FileNotFoundError, ValueError) as e:
            return str(e)
        try:
            why = ggufmeta.check_table(tensors if table == pathlib.Path(path) else ggufmeta.header(table)[1])
        except (OSError, ValueError, KeyError) as e:
            return f"the n-gram table, {table.name}: {e}"
        return f"{table.name}: {why}" if why else None
    return None


_vocab_checked = {}


def engine_target(weights: str = "nvidia") -> pathlib.Path:
    """The model directory the engine opens for a weight variant (nvidia | gdnfp4 | quasar), a Hugging Face repository
    (hf_repo: "org/name[@revision]", downloaded) or a directory, e.g. one from scripts/quantize_proj.py. QUASAR keeps
    the BF16 original lm_head, so the engine reads TARGET's NVFP4 one (Q27_LM_HEAD_CKPT, set here); other BF16
    lm_heads are quantized at load. A GGUF (gguf_path: ORG/NAME[@REVISION]:QUANT or a .gguf file) of either model:
    the directory made from its header (gguf_model_dir), whose config.json names the GGUF the engine opens; the vision
    tower is the mmproj GGUF next to it."""
    if gguf := gguf_path(weights):  # (the engine opens the GGUF itself)
        return model_dirs.gguf_model_dir(gguf)
    if weights == "gdnfp4":  # Phase Q: GDN projections in NVFP4 (GPTQ), attention FP8
        try:
            return snapshot(*checkpoints.GDNFP4)
        except FileNotFoundError:
            path = LOCAL_COPIES / GDNFP4_DIR
            if not (path / "config.json").is_file():
                raise FileNotFoundError(f"{checkpoints.GDNFP4[0]}@{checkpoints.GDNFP4[1]} is not in {HF_HUB}: "
                                        "run scripts/download-weights.sh") from None
            return path
    if weights == "glimmer":  # Muse Glimmer 1.5 30B (libglimmer)
        return snapshot(*checkpoints.GLIMMER)
    if weights == "nemochonk":  # NemoChonk Nano 95B A7B (libnemochonk)
        path = snapshot(*checkpoints.NEMOCHONK)
        if not releases.nemochonk_complete(path):
            raise FileNotFoundError(f"{checkpoints.NEMOCHONK[0]} is not downloaded completely (scripts/download_weights.py --weights nemochonk)")
        return model_dirs.nemochonk_model_dir(path)
    if weights == "qwen4-nvfp4":  # Qwen4-35B-A3B (libqwen4), the safetensors release
        return model_dirs.qwen4_model_dir(snapshot(*checkpoints.QWEN4_NVFP4))
    if weights not in ("nvidia", "quasar"):
        repo = hf_repo(weights)
        path = repo_snapshot(*repo) if repo else pathlib.Path(weights)
        return model_dirs.nemochonk_model_dir(path) if releases.nemochonk_release(path) else model_dirs.qwen4_model_dir(path) if releases.qwen4_release(path) else path
    if weights == "quasar":
        os.environ["Q27_LM_HEAD_CKPT"] = str(snapshot(*checkpoints.TARGET))
        return snapshot(*checkpoints.QUASAR)
    return snapshot(*checkpoints.TARGET)


def name_parts(name: str, kind: str = "weights"):
    """(repository, revision or None, tag or None) of a name of a checkpoint (model.weights), an n-gram table (kind "table",
    model.ple_table), a LoRA adapter ("lora", one of model.lora) or a DFlash 2 drafter ("draft", model.draft_model); None for a path, a weight variant or a release."""
    if kind == "lora":
        from qjet import adapters
        a = adapters.Adapter(name)
        return (a.repo, a.revision, a.which) if a.repo else None
    if kind == "draft":  # (a tested drafter without a revision: the tested commit)
        r = hf_repo(name)
        return (r[0], r[1] or checkpoints.DFLASH2S.get(r[0]), None) if r else None
    spec = gguf_names.parse(name)
    if spec:
        return spec[1:] if spec[0] == "repo" else None
    r = None if name in checkpoints.VARIANT_REPOS else hf_repo(name)
    return (*r, None) if r else None
