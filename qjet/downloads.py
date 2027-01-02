"""What is downloaded: the models' checkpoints in the cache, the versions of each, and removing them."""

import os
import pathlib
import re
import shutil
import stat
import sys

from . import checkpoints, gguf_names, ggufmeta, paths, releases


def downloaded_repos():
    """{weights value: snapshot} of the models' checkpoints in the cache besides the weight variants, the releases and the
    drafters (is_model, or a GGUF's header; the engine checks the rest when it plans them). model_type(weights): whose."""
    pinned = {r for r, _ in (checkpoints.TARGET, checkpoints.QUASAR, checkpoints.GDNFP4, checkpoints.BF16, checkpoints.DSPINE, checkpoints.GLIMMER, checkpoints.NEMOCHONK, checkpoints.QWEN4_NVFP4)} | set(checkpoints.DFLASH2S)
    out = {}
    for base in sorted(paths.HF_HUB.glob("models--*--*")):
        repo = base.name.removeprefix("models--").replace("--", "/", 1)
        if repo in pinned:
            continue


        def name(snap, tag=None):  # (the version in use by its short name)
            try:
                return repo if paths.commit_of(repo, None, tag) == snap.name else f"{repo}@{snap.name}"
            except FileNotFoundError:
                return f"{repo}@{snap.name}"

        for snap in sorted(base.glob("snapshots/*")):
            if releases.is_model(snap):
                out[name(snap)] = snap
            files = gguf_names.model_files(paths.gguf_files(snap))
            if (snap / "config.json").exists():
                files = [f for f in files if gguf_names.is_pack(f)]
            for f in files:  # (GGUF files of the model: name:QUANT)
                try:
                    if ggufmeta.check(*ggufmeta.header(snap / f)) is None:
                        tag = pack_tag(base, snap, f) if gguf_names.is_pack(f) else gguf_names.file_tag(f)
                        out[name(snap, tag) + (f":{tag}" if tag else "")] = snap / f
                except (OSError, ValueError, KeyError):
                    pass
    return out


def pack_tag(base, snap, f):
    """What follows the colon in the name of a downloaded Basalt pack: as it was named for the download (version_ref),
    None for a repository's name alone, else the file's whole name, which fits whatever else the repository has."""
    files = paths.gguf_files(snap)
    for ref in sorted((base / "refs" / "qjet").glob("*"), key=lambda r: len(r.name)):
        if ref.is_file() and ref.read_text(encoding="utf-8").strip() == snap.name and gguf_names.matches(files, ref.name) == [f]:
            stem = gguf_names.stem_of(f)
            return stem[-len(ref.name):] if stem.lower().endswith(ref.name) else pathlib.PurePosixPath(f).name
    main = base / "refs" / "main"
    if gguf_names.packs_only(files) and len(gguf_names.model_files(files)) == 1 and not (snap / "config.json").exists() \
            and main.is_file() and main.read_text(encoding="utf-8").strip() == snap.name:
        return None
    name = pathlib.PurePosixPath(f).name
    return name if gguf_names.matches(files, name) == [f] else f


def unreadable_repos():
    """The repositories of this model whose config.json is a link this system cannot follow (Windows, with the LX
    symlinks huggingface_hub leaves under WSL on a 9p mount of the drive: scripts/download_weights.py --fix-links)."""
    return [base.name.removeprefix("models--").replace("--", "/", 1) for base in sorted(paths.HF_HUB.glob("models--*--*"))
            if any(w in base.name.lower() for w in checkpoints.MODEL_WORDS) and any(os.path.lexists(s / "config.json") and not (s / "config.json").is_file()
                                                           for s in base.glob("snapshots/*"))]


def is_downloaded(weights) -> bool:
    """Whether the files of weights are in HF_HUB (the model's: not its drafter or vision tower)."""
    try:
        if paths.gguf_path(weights):
            return True
        if weights == "nemochonk":  # (engine_target would make its model directory)
            return releases.nemochonk_complete(paths.snapshot(*checkpoints.NEMOCHONK))
        if weights == "qwen4-nvfp4":
            return releases.qwen4_complete(paths.snapshot(*checkpoints.QWEN4_NVFP4))
        return (paths.engine_target(weights) / "config.json").is_file()
    except (ValueError, KeyError, OSError):
        return False


def _blob_key(path: pathlib.Path):
    """What a file's bytes are, through links: the same for a blob, a symbolic link to it and a hard link to it (as
    scripts/download_weights.py --fix-links leaves them on Windows)."""
    st = path.stat()
    return st.st_dev, st.st_ino


def _freed(files) -> int:
    """The bytes that deleting these files frees: of each file whose hard links are all among them (not the shared store's
    small lists)."""
    links = {}
    for f in files:
        if f.is_file() and not f.is_symlink() and f.suffix != ".refs":
            links.setdefault(_blob_key(f), []).append(f)
    return sum(st.st_size for found in links.values() for st in [found[0].stat()] if st.st_nlink <= len(found))


def _store_files(base: pathlib.Path, keys) -> list[pathlib.Path]:
    """The files with these bytes (_blob_key) in the store that the cache's repositories share (huggingface_hub 2:
    hub/blobs/<2 digits>/<hash>, a repository's blobs being links to them) when no repository but `base` uses them, with
    their lists of links (<hash>.refs) and the links of `base`. As huggingface_hub, without a readable list a file
    stays."""
    store, out = paths.HF_HUB / "blobs", []
    if not (store / ".huggingface-shared-blobs").is_file():
        return out
    for f in store.glob("[0-9a-f][0-9a-f]/*"):
        if not re.fullmatch("[0-9a-f]{64}", f.name) or not f.is_file() or _blob_key(f) not in keys:
            continue
        refs = f.with_name(f.name + ".refs")
        try:
            links = [paths.HF_HUB / line for line in refs.read_text(encoding="utf-8").splitlines() if line]
        except (OSError, UnicodeError):
            continue
        links = [x for x in links if os.path.lexists(x)]
        if all(x.parent == base / "blobs" for x in links):
            out += [*links, f, refs]
    return out


def _delete(path):
    """Deletes a file, a read-only one too: huggingface_hub makes its files read-only, and Windows refuses to delete
    such a file. (The attribute belongs to the file, so hard links that stay become writable.)"""
    try:
        os.unlink(path)
    except PermissionError:
        mode = os.lstat(path).st_mode
        if mode & stat.S_IWRITE:
            raise
        os.chmod(path, mode | stat.S_IWRITE)
        try:
            os.unlink(path)
        except OSError:
            os.chmod(path, mode)
            raise


def _delete_tree(folder):
    def failed(function, path, _):
        if function not in (os.unlink, os.remove):
            raise  # (the error being handled)
        _delete(path)

    shutil.rmtree(folder, **{"onexc" if sys.version_info >= (3, 12) else "onerror": failed})


def version_files(names, tag, kind="weights"):
    """The files among a repository's that a name stands for (name_parts' tag): an adapter's, a table's, a GGUF's parts, or
    of a safetensors checkpoint all but the documentation. NotThere / ValueError as gguf_names.pick."""
    if kind == "lora":
        from qjet import adapters
        return adapters.pick(names, tag)
    if kind == "table":
        return [gguf_names.pick_table(names, tag)]
    if kind == "draft":
        from qjet import drafters
        return drafters.files(names)
    if tag or gguf_names.model_files(names) and not any(n.endswith(".safetensors") for n in names):
        return gguf_names.parts(gguf_names.pick(names, tag))
    found = [n for n in names if not re.search(r"\.(md|txt|pdf|png|jpe?g|gif|svg|webp|gitattributes)$|(^|/)LICENSE", n, re.I)]
    if not any(n.endswith(".safetensors") for n in found):
        raise gguf_names.NotThere("no weights in the repository")
    return found


def local_versions(name: str, kind: str = "weights") -> dict | None:
    """The versions (commits) on this system of what a name stands for: {repo, revision (named), tag, fixed (a weight
    variant or a release: the commit this QJet was tested with), current (the commit in use, None: not downloaded),
    versions: [{commit, downloaded (time), bytes, current}], the newest download first}; None for a path."""
    fixed = checkpoints.VARIANT_REPOS.get(name) if kind == "weights" else None
    parts = (*fixed[:2], None) if fixed else paths.name_parts(name, kind)
    if not parts:
        return None
    repo, rev, tag = parts
    try:
        current = paths.commit_of(repo, rev, tag, kind)
    except FileNotFoundError:
        current = None
    out = []
    for snap in (paths.HF_HUB / f"models--{repo.replace('/', '--')}").glob("snapshots/*"):
        names = [f.relative_to(snap).as_posix() for f in snap.rglob("*") if f.is_file()]
        try:
            files = [snap / f for f in version_files(names, tag, kind)]
        except ValueError:  # (NotThere too)
            continue
        if not all(f.is_file() for f in files) or (not tag and any(n.endswith(".incomplete") for n in names)):
            continue
        out.append({"commit": snap.name, "downloaded": max(f.stat().st_mtime for f in files),
                    "bytes": sum(f.stat().st_size for f in files), "current": snap.name == current})
    out.sort(key=lambda v: -v["downloaded"])
    return {"repo": repo, "revision": rev, "tag": tag, "fixed": bool(fixed),
            "current": current if any(v["current"] for v in out) else None, "versions": out}


def removal(weights: str, kind: str = "weights") -> dict:
    """What removing a downloaded checkpoint deletes from HF_HUB: {"repo", "paths", "bytes", "whole"}. The
    repository's folder, unless it is a GGUF repository that keeps other quantizations: then only this one's files (all
    parts) and the blobs no other file of the repository uses; its vision projector and MTP file stay with the others,
    and a file with a hard link elsewhere (download_weights.py links the same bytes) frees no bytes. The blobs in the
    store that repositories share go too when no other repository uses them (_store_files).
    Draft models and other repositories stay. ValueError for a .gguf file outside the cache, FileNotFoundError when it
    is not downloaded. ORG/NAME:QUANT of a repository of Qwen4-35B-A3B's n-gram tables: that table. ORG/NAME@COMMIT when
    the repository has other versions here: that version's files. ORG/NAME of a Basalt pack: that pack, as with a quantization. kind: name_parts'."""
    if kind == "lora":
        parts = paths.name_parts(weights, kind)
        if not parts:
            raise ValueError(f"{weights} is outside the models folder; delete it yourself")
        spec = ("repo", *parts)
    else:
        spec = gguf_names.parse(weights)
    if spec and spec[0] == "file":
        raise ValueError(f"{weights} is a file outside the models folder; delete it yourself")
    if weights in checkpoints.VARIANT_REPOS:
        repo = checkpoints.VARIANT_REPOS[weights][0]
    elif spec:
        repo = spec[1]
    elif r := paths.hf_repo(weights):
        repo = r[0]
    else:
        raise ValueError(f"{weights!r} names no checkpoint in the models folder")
    base = paths.HF_HUB / f"models--{repo.replace('/', '--')}"
    if not base.is_dir():
        raise FileNotFoundError(f"{repo} is not in {paths.HF_HUB}")

    def whole():
        files = [f for f in base.rglob("*") if f.is_file()]
        store = [f for f in _store_files(base, {_blob_key(f) for f in files}) if base not in f.parents]
        return {"repo": repo, "paths": [str(p) for p in [base, *store]], "bytes": _freed(files + store), "whole": True}

    if not spec and weights not in checkpoints.VARIANT_REPOS:  # (a repository's Basalt pack: others of it may be here)
        try:
            if (pack := paths.gguf_path(weights)) and gguf_names.is_pack(pack):
                snap = base / "snapshots" / paths.commit_of(*r)
                spec = ("repo", repo, r[1], pack.relative_to(snap).as_posix())
        except (FileNotFoundError, ValueError):
            pass
    if not spec:
        rev = None if weights in checkpoints.VARIANT_REPOS else r[1]
        if not rev or len(list(base.glob("snapshots/*"))) < 2:
            return whole()
        spec = ("repo", repo, rev, None)
    snap = base / "snapshots" / paths.commit_of(repo, spec[2], spec[3], kind)
    files = [f.relative_to(snap).as_posix() for f in snap.rglob("*") if os.path.lexists(f) and not f.is_dir()]
    try:
        tables = [f for f in files if spec[3] and gguf_names.is_table_file(f) and gguf_names.file_tag(f).lower() == spec[3].lower()]
        mine = version_files(files, spec[3], kind) if kind == "lora" else tables if len(tables) == 1 \
            else gguf_names.parts(gguf_names.pick(files, spec[3])) if spec[3] else files
        if not mine:
            raise gguf_names.NotThere("nothing there")
    except (gguf_names.NotThere, ValueError):
        raise FileNotFoundError(f"{weights} is not downloaded") from None
    others = [s for s in base.glob("snapshots/*") if s != snap] if kind == "lora" or not spec[3] else \
        [(s, f) for s in base.glob("snapshots/*") for names in [paths.gguf_files(s)]
         for f in gguf_names.model_files(names) + [n for n in names if gguf_names.is_table_file(n)]
         if not (s == snap and f in mine)]
    if not others:
        return whole()
    rest = [f for f in files if f not in mine]
    if any(s != snap for s in base.glob("snapshots/*")) and (repo, snap.name) != checkpoints.QWEN4_MTP[:2] and \
            not any(f.endswith(".safetensors") or gguf_names.is_table_file(f) for f in rest) and not gguf_names.model_files(rest):
        mine = files  # (what goes with a version's models only: its vision projector, an unfinished download)
    gone = [snap / f for f in mine if os.path.lexists(snap / f)]
    keys = {_blob_key(p) for p in gone if p.exists()}
    kept = {_blob_key(e) for e in base.glob("snapshots/**/*") if e.is_file() and e not in gone}
    blobs = [b for b in (base / "blobs").glob("*") if b.is_file() and _blob_key(b) in keys - kept]
    blobs = list(dict.fromkeys(blobs + _store_files(base, keys - kept)))
    return {"repo": repo, "paths": [str(p) for p in gone + blobs], "bytes": _freed(gone + blobs), "whole": False}


def remove(weights: str, kind: str = "weights") -> dict:
    """Deletes what removal(weights) lists, and the record of the version in use when it was that one; returns the list."""
    plan = removal(weights, kind)
    parts = paths.name_parts(weights, kind)
    if parts and parts[2] and not plan["whole"]:
        ref = paths.version_ref(parts[0], parts[2], kind)
        if ref.is_file() and ref.read_text(encoding="utf-8").strip() == paths.commit_of(*parts, kind):
            ref.unlink()
    for p in map(pathlib.Path, plan["paths"]):
        if p.is_dir() and not p.is_symlink():
            _delete_tree(p)
        elif os.path.lexists(p):
            _delete(p)
    if not plan["whole"]:
        for snap in (paths.HF_HUB / f"models--{plan['repo'].replace('/', '--')}").glob("snapshots/*"):  # (a version all gone)
            if not any(not f.is_dir() or f.is_symlink() for f in snap.rglob("*")):
                _delete_tree(snap)
    return plan
