"""Download the checkpoints the server starts with into the Hugging Face cache, with the Python standard library only:
the Windows package runs it before the server (no huggingface_hub, uv or symlinks), and it works on Linux as well.

    python scripts/download_weights.py [--weights gdnfp4|nvidia|quasar|glimmer|nemochonk|qwen4-nvfp4|ORG/NAME[@REVISION][:QUANT]] [--no-draft] [--jobs 4]
                                       [--also nvidia|quasar|bf16|ORG/NAME[@REVISION][:QUANT]]...

--weights defaults to $WEIGHTS, else gdnfp4; the draft of SPEC comes too (DSpine, or DFlash2 with SPEC=dflash2) unless --no-draft or SPEC=none. --also adds
more checkpoints (bf16: the BF16 original; scripts/download-weights.sh uses it for --dev, --bf16, --quasar). A weight variant's
revision is pinned (qjet/checkpoints.py); a repository's branch or tag (default main) is resolved to its
commit, recorded under refs/ as huggingface_hub does (a GGUF's quantization, a LoRA adapter or an n-gram table of its own:
refs/qjet/), and stays at that commit when the repository changes: --update moves what this run downloads to the newest
once its files are here, --versions says whether there is a newer one, and --version selects one, such as the one
before. A commit already downloaded is never downloaded again. Before downloading a repository, its safetensors headers (a few
hundred KB) go through the engine's own checks (q27_plan, no GPU), so an unsupported checkpoint stops here rather than
after 20 GB; the check needs the engine library (QJET_LIB), and is skipped without it.

A single-file Basalt pack of Qwen4-35B-A3B is ORG/NAME[@REVISION] where the repository has only one and no other weights, else
ORG/NAME[@REVISION]:PACK with the end of the file's name (NVFP4) or all of it; among several one must be named. Its header
(a few MB) is checked first; the n-gram table and the vision tower are in it, and the drafter comes as with a GGUF.

A GGUF is named as llama.cpp's -hf names it: ORG/NAME[@REVISION]:QUANT (ORG/NAME alone, for a repository of GGUF files:
Q4_K_M, or its only model file). Before a download its header (a few MB) is checked, and says which model it is:
  - Qwen3.8-27B (llama.cpp's qwen35): one file, the repository's mmproj GGUF (the vision tower; not with VISION=off)
    and the draft of SPEC; block types the engine runs.
  - Qwen4-35B-A3B (qwen4exp): its two files (the second holds the n-gram table; a quantization sharing it with one
    downloaded before links that file) or one file, the table QWEN4_PLE_TABLE (model.ple_table) names instead of its
    own, the repository's mmproj GGUF
    (not with VISION=off), llama.cpp's MTP GGUF of the repository with QWEN4_SPEC=mtp:D (of unsloth's repository: the
    updated one, checkpoints.QWEN4_MTP, at its own commit), and the DFlash 2 drafter
    (checkpoints.QWEN4_DFLASH2) unless SPEC=none.
Qwen4-35B-A3B's NVFP4 release (--weights qwen4-nvfp4 or its repository; 26 GB, the vision tower and the MTP block are
part of it) comes without the shards of its BF16 n-gram table (21 GB); the table is the one QWEN4_PLE_TABLE names, by
default that of the tested GGUF (11.5 GB), and the drafter as above.
NemoChonk Nano 95B A7B (--weights nemochonk or its repository, 63 GB; the MTP block and the vision
tower are part of it; a GGUF of it is named like any): the release alone, or the GGUF with the repository's mmproj GGUF
(not with VISION=off) and its MTP GGUF (SPEC=mtp only).
Muse Glimmer 1.5 30B (--weights glimmer or its repository): the checkpoint, or a GGUF (muse-glimmer, one file) with the
repository's mmproj GGUF (not with VISION=off), and the model's DFlash 2 drafter (checkpoints.GLIMMER_DFLASH2; not with
--no-draft).
NemoChonk Nano gets its DFlash 2 drafter (checkpoints.NEMOCHONK_DFLASH2), with SPEC=mtp the repository's MTP GGUF instead. QJET_DRAFT_MODEL
(model.draft_model) names another DFlash 2 drafter than a model's tested one: its config.json and the headers of its
tensors are checked first (qjet/drafters.py), and only its config and weights are downloaded.
The LoRA adapters QJET_LORA (model.lora) names come with the main checkpoint: of their repositories only the
adapter's files.
The tokenizer, the chat template and the end-of-turn tokens of a GGUF come from the file.

huggingface_hub under WSL with a 9p mount of a Windows drive leaves links (LX symlinks) that Windows programs cannot
read. --fix-links, on Windows, replaces the links of the model's repositories with hard links to the same
blobs (following a blob that links on to another file in $HF_HOME/hub, such as a store shared by the repositories),
which both systems read as plain files: nothing is copied or downloaded. It prints {"fixed": n, "failed": [paths]}.

The files go to $HF_HOME/hub/models--<org>--<name>/snapshots/<commit>/ (HF_HOME defaults to ~/.cache/huggingface),
where paths.py looks for them. Files already there with the right size are kept; a download resumes from its
.incomplete file (also on network errors, retried), and every LFS file is checked against its SHA-256 before it takes
its final name. HF_TOKEN, if set, is sent (needed for gated repositories).

--check only checks --weights (from its headers, nothing downloaded) and prints what it found: the model, the format, the
size, for a GGUF repository its quantizations (sizes; the named one's header checked, every one's with --all-quants),
and whether its tokenizer and chat template are those of the model (the digests in frontend/models/*.toml). Of a
repository of several Basalt packs every one is checked.

--list prints the checkpoints in $HF_HOME as JSON (as the configurator lists them). --remove WEIGHTS deletes one: its
repository's folder, or for one quantization of a GGUF repository that holds others, only its files and their blobs.
Its draft model and other repositories stay. With --dry-run it lists what it would delete.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "frontend"))

import config  # noqa: E402
import models  # noqa: E402

if __name__ == "__main__":  # (the weights and the draft of the chosen profile, and its HF_HOME)
    try:
        config.apply_environ()
    except config.ConfigError as e:
        sys.exit(f"settings: {e}")

from qjet import adapters, basalt, checkpoints, downloads, drafters, gguf_names, gguf_tokenizer, ggufmeta, paths, releases  # noqa: E402

HF = "https://huggingface.co"
CHUNK = 8 << 20
RETRIES = 8  # per file, on network errors (each resumes from the .incomplete file), 5 s doubling up to 2 min apart
JSON = False  # --json: one JSON object per line (the configurator reads them), instead of text


def say(text, event="note", **fields):
    """A line of the output: the text, or with --json an object {"event": ..., "text": ..., fields}."""
    print(json.dumps({"event": event, "text": text, **fields}) if JSON else text, flush=True)


def fail(text):
    """Stop with an error: the text on stderr and exit code 1, or with --json an "error" event and exit code 1."""
    if JSON:
        say(text, "error")
        sys.exit(1)
    sys.exit(text)
VARIANT_PINS = {"gdnfp4": [checkpoints.GDNFP4], "nvidia": [checkpoints.TARGET], "quasar": [checkpoints.QUASAR, checkpoints.TARGET]}
# What the server reads besides the weights (frontend/tokenizer.py, launch.py); a chat template in
# chat_template.jinja or tokenizer_config.json.
SERVER_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")


def request(url, headers=None):
    h = {"User-Agent": "qjet-download"}
    if os.environ.get("HF_TOKEN"):
        h["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    return urllib.request.Request(url, headers={**h, **(headers or {})})


def get(url, headers=None):
    with urllib.request.urlopen(request(url, headers), timeout=60) as r:
        return r.read()


def commit_of(repo, rev):
    """The commit of a branch, tag or commit."""
    if re.fullmatch(r"[0-9a-f]{40}", rev):
        return rev
    return json.loads(get(f"{HF}/api/models/{repo}/revision/{urllib.parse.quote(rev, safe='')}"))["sha"]


def files_of(repo, rev):
    """The files of a revision (but git's own): [(path, size, sha256 or None)]."""
    tree = json.loads(get(f"{HF}/api/models/{repo}/tree/{rev}?recursive=true"))
    return [(t["path"], t["size"], t.get("lfs", {}).get("oid")) for t in tree
            if t["type"] == "file" and t["path"] != ".gitattributes"]


def check_remote(repo, rev, files):
    """None if the engine accepts the checkpoint (its plan from the safetensors headers and config.json), else why
    not; "skipped: ..." without the engine library."""
    names = {p for p, _, _ in files}
    missing = [f for f in SERVER_FILES if f not in names]
    if missing:
        return f"missing {', '.join(missing)}"
    base = f"{HF}/{repo}/resolve/{rev}/"
    if "chat_template.jinja" not in names and "chat_template" not in json.loads(get(base + "tokenizer_config.json")):
        return "no chat template (chat_template.jinja or tokenizer_config.json)"
    model = models.of(json.loads(get(base + "config.json")).get("model_type"))
    if model.planner != "engine":
        return f"not a format the server reads {model.name} from"
    sys.path.insert(0, str(ROOT / "engine/python"))
    shards = sorted(p for p in names if p.endswith(".safetensors"))
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for f in ("config.json", "generation_config.json", "model.safetensors.index.json"):
            if f in names:
                (d / f).write_bytes(get(base + f))
        try:  # (the library of this checkpoint's model; a process loads one)
            import q27lib
            if q27lib.LIB_PATH and q27lib.library_path(str(d)) != q27lib.LIB_PATH:
                return "skipped: the engine library of another model is loaded"
            q27lib.lib(str(d))
        except (ImportError, OSError) as e:
            return f"skipped: no engine library ({e})"
        except RuntimeError as e:  # (no library for its model_type)
            return str(e).removeprefix(f"{d}: ")
        for f in shards:  # (header only: the plan reads no tensor data)
            url = base + urllib.parse.quote(f)
            n = struct.unpack("<Q", get(url, {"Range": "bytes=0-7"}))[0]
            (d / f).write_bytes(struct.pack("<Q", n) + get(url, {"Range": f"bytes=8-{7 + n}"}))
        saved = {k: os.environ.get(k) for k in ("VISION", "Q27_LM_HEAD_CKPT")}
        os.environ["VISION"] = "host"
        os.environ.pop("Q27_LM_HEAD_CKPT", None)
        try:
            q27lib.Engine.plan(str(d), 30 << 30, 32 << 30, max_tokens=32768, kv_dtype="nvfp4").close()
        except RuntimeError as e:
            return str(e).removeprefix("q27_plan: ")
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return None


def remote_header(repo, rev, path):
    """(metadata, tensors) of a GGUF file of a repository, read with ranged requests."""
    url = f"{HF}/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"
    buf, pos = bytearray(), 0

    def read(n):
        nonlocal pos
        while len(buf) < pos + n:
            step = max(4 << 20, pos + n - len(buf))
            got = get(url, {"Range": f"bytes={len(buf)}-{len(buf) + step - 1}"})
            if not got:
                break
            buf.extend(got)
        out = bytes(buf[pos:pos + n])
        pos += len(out)
        return out

    return ggufmeta.read_header(read)


def gguf_header(repo, rev, path, local, size=None):
    """(metadata, tensors) of a GGUF file or a Basalt pack (of `size` bytes): the downloaded one, else from the repository."""
    if local.is_file():
        try:
            return ggufmeta.header(local)
        except (ValueError, KeyError, struct.error):
            if not repo or gguf_names.is_pack(path):
                raise
            pass  # (a partial file)
    if gguf_names.is_pack(path):
        url = f"{HF}/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"
        return basalt.header(*basalt.read(lambda at, n: get(url, {"Range": f"bytes={at}-{at + n - 1}"}), size))
    return remote_header(repo, rev, path)


def check_gguf(kv, tensors):
    """None if the server runs a GGUF file with this header (the model, block types, a Qwen vocabulary and chat
    template), else why not."""
    return ggufmeta.check(kv, tensors) or gguf_tokenizer.vocabulary_problem(kv)


class Progress:
    def __init__(self, total):
        self.total, self.done, self.lock, self.t0, self.last = total, 0, threading.Lock(), time.time(), 0.0

    def add(self, n):
        with self.lock:
            self.done += n
            now = time.time()
            if now - self.last >= (1 if JSON else 5):
                self.last = now
                rate = self.done / max(now - self.t0, 1e-6) / 1e6
                say(f"  {self.done / 1e9:.1f} / {self.total / 1e9:.1f} GB ({rate:.0f} MB/s)", "progress", done=self.done,
                    total=self.total, rate=rate * 1e6)


def fetch(repo, rev, path, size, sha, dst, progress):
    part = dst.with_name(dst.name + ".incomplete")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    h = hashlib.sha256()
    if sha and have:
        with part.open("rb") as f:
            while b := f.read(CHUNK):
                h.update(b)
    if have < size:
        url = f"{HF}/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"
        with urllib.request.urlopen(request(url, {"Range": f"bytes={have}-"} if have else None), timeout=60) as r:
            if have and r.status != 206:  # (no range support: start over)
                have, h = 0, hashlib.sha256()
            with part.open("ab" if have else "wb") as f:
                while b := r.read(CHUNK):
                    f.write(b)
                    h.update(b)
                    progress.add(len(b))
    if part.stat().st_size != size:
        raise OSError(f"{path}: got {part.stat().st_size} bytes, expected {size}")
    if sha and h.hexdigest() != sha:
        part.unlink()
        raise OSError(f"{path}: SHA-256 mismatch (removed; run again)")
    os.replace(part, dst)


def fetch_retrying(repo, rev, path, size, sha, dst, progress):
    for attempt in range(RETRIES + 1):
        try:
            return fetch(repo, rev, path, size, sha, dst, progress)
        except OSError as e:  # (urllib's errors, timeouts, a short read, a SHA-256 mismatch)
            if attempt == RETRIES:
                raise
            wait = min(120, 5 << attempt)
            say(f"  {path}: {e}; retrying in {wait} s", "retry")
            time.sleep(wait)


SHA_CACHE = ".qjet-sha256.json"  # (in a repository's folder: the SHA-256 of its snapshot files, by path, size and mtime)


def sha_cache(base):
    try:
        return json.loads((base / SHA_CACHE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def remember_sha(base, cache, path, sha):
    """Records the SHA-256 of a snapshot file (a download checked it, or local_copy computed it)."""
    st = path.stat()
    cache[path.relative_to(base).as_posix()] = [st.st_size, st.st_mtime_ns, sha]
    try:
        (base / SHA_CACHE).write_text(json.dumps(cache), encoding="utf-8")
    except OSError:
        pass


def local_copy(base, size, sha, dst, cache):
    """A file in the repository's folder with the bytes of an LFS file (size, SHA-256), other than dst, or None: the
    blob named by its SHA-256 (huggingface_hub's layout), else a snapshot file of that size whose SHA-256 (computed
    once, then kept in SHA_CACHE) matches. unsloth's GGUF repositories hold the same n-gram table under every
    quantization of a family (Qwen4-35B-A3B: 11.5 GB for the 15 IQ4_NL ones)."""
    blob = base / "blobs" / sha
    if blob.is_file() and blob.stat().st_size == size:
        return blob
    for f in sorted(base.glob("snapshots/*/**/*")):
        if f == dst or f.name.endswith(".incomplete") or not f.is_file():
            continue
        st = f.stat()
        if st.st_size != size:
            continue
        key = f.relative_to(base).as_posix()
        known = cache.get(key)
        if known and known[:2] == [st.st_size, st.st_mtime_ns]:
            digest = known[2]
        else:
            say(f"  {key}: computing its SHA-256 ({size / 1e9:.1f} GB) to see whether it is the same file")
            h = hashlib.sha256()
            with f.open("rb") as r:
                while b := r.read(CHUNK):
                    h.update(b)
            digest = h.hexdigest()
            remember_sha(base, cache, f, digest)
        if digest == sha:
            return f
    return None


def link_copy(src, dst):
    """dst as a hard link to src (the real file behind a symlink), or a copy where the file system has no hard links
    or src is on another drive."""
    src = src.resolve()
    temporary = dst.with_name(dst.name + ".link-tmp")
    if os.path.lexists(temporary):
        temporary.unlink()
    try:
        os.link(src, temporary)
        how = "linked"
    except OSError:
        shutil.copyfile(src, temporary)
        how = "copied"
    os.replace(temporary, dst)
    part = dst.with_name(dst.name + ".incomplete")
    if part.exists():
        part.unlink()
    return how


IO_REPARSE_TAG_LX_SYMLINK = 0xA000001D


def lx_target(path):
    """The target of an LX symlink, which Windows keeps in the reparse point and does not follow (Windows only)."""
    import ctypes
    import ctypes.wintypes as w

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = w.HANDLE
    kernel32.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    kernel32.DeviceIoControl.argtypes = [w.HANDLE, w.DWORD, w.LPVOID, w.DWORD, w.LPVOID, w.DWORD, ctypes.POINTER(w.DWORD), w.LPVOID]
    kernel32.CloseHandle.argtypes = [w.HANDLE]
    # (OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS; FSCTL_GET_REPARSE_POINT)
    handle = kernel32.CreateFileW(str(path), 0, 7, None, 3, 0x02200000, None)
    if handle in (None, w.HANDLE(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    buffer = ctypes.create_string_buffer(16384)
    size = w.DWORD()
    done = kernel32.DeviceIoControl(handle, 0x900A8, None, 0, buffer, len(buffer), ctypes.byref(size), None)
    kernel32.CloseHandle(handle)
    if not done:
        raise ctypes.WinError(ctypes.get_last_error())
    tag, length = struct.unpack_from("<IH", buffer.raw)
    if tag != IO_REPARSE_TAG_LX_SYMLINK:
        raise OSError(f"{path}: not an LX symlink")
    return buffer.raw[12:8 + length].decode("utf-8")  # (header 8 bytes, version 4 bytes, the path in UTF-8)


def read_link(path):
    """The target of the link `path` (an LX symlink on Windows, or a symlink), or None for a file."""
    if os.name == "nt" and getattr(os.lstat(path), "st_reparse_tag", 0) == IO_REPARSE_TAG_LX_SYMLINK:
        return lx_target(path)
    if os.path.islink(path):
        target = os.readlink(path)
        return target[4:] if target.startswith("\\\\?\\") else target  # (Windows' extended-length prefix)
    return None


def link_to_blob(path, target, hub):
    """Replaces the link `path` with a hard link to the file its target leads to, following links on the way (a
    repository's blob may itself link to a store shared by the repositories), as long as that file is in `hub`."""
    blob = pathlib.Path(os.path.normpath(path.parent / target))
    for _ in range(8):
        if hub not in blob.parents or not os.path.lexists(blob):
            break
        then = read_link(blob)
        if then is None:
            break
        blob = pathlib.Path(os.path.normpath(blob.parent / then))
    else:
        raise OSError(f"{path}: more than 8 links to {target}")
    if hub not in blob.parents or not blob.is_file() or read_link(blob) is not None:
        raise OSError(f"{path}: the target {target} leads to {blob}, not a file in {hub}")
    temporary = path.with_name(path.name + ".link-tmp")
    os.link(blob, temporary)
    os.replace(temporary, path)


def fix_links():
    """The links of the model's repositories that Windows cannot follow, as hard links to the files they lead to."""
    if os.name != "nt":
        sys.exit("--fix-links is for Windows, which tells the links it cannot read from those it can")
    fixed, failed = 0, []
    hub = pathlib.Path(os.path.normpath(paths.HF_HUB))
    for base in sorted(hub.glob("models--*--*")):
        if not any(w in base.name.lower() for w in checkpoints.MODEL_WORDS):
            continue
        for path in base.glob("snapshots/*/**/*"):
            try:
                target = read_link(path)
                if target is None or path.exists():  # (a file, or a link Windows follows)
                    continue
                link_to_blob(path, target, hub)
                fixed += 1
            except OSError as e:
                failed.append(f"{path}: {e}")
    return {"fixed": fixed, "failed": failed}


# ------------------------------------------------------------ compatibility (--check)


def version_here(repo, rev, tag=None, kind="weights"):
    """The commit that a name (paths.name_parts) stays at on this system, None when what it names is not downloaded (a
    download begun counts): the one recorded for it, else its branch's (refs/main) if the files are of that commit."""
    base = paths.HF_HUB / f"models--{repo.replace('/', '--')}"
    if re.fullmatch(r"[0-9a-f]{40}", rev):
        return rev
    for ref in [paths.version_ref(repo, tag, kind)] * (rev == "main") + [base / "refs" / rev]:
        commit = ref.read_text(encoding="utf-8").strip() if ref.is_file() else None
        if not commit or not (snap := base / "snapshots" / commit).is_dir():
            continue
        names = [f.relative_to(snap).as_posix().removesuffix(".incomplete") for f in snap.rglob("*") if not f.is_dir()]
        if not tag or any(n == tag or n.startswith(tag + "/") or n.endswith(".gguf") and gguf_names.file_tag(n).lower() == tag.lower()
                          for n in names) or kind == "weights" and any(map(gguf_names.is_pack, gguf_names.matches(names, tag))):
            return commit
    return None


def listing_of(repo, rev, tag=None, kind="weights"):
    """(commit, [(path, size, sha256 or None)], offline) of a repository: the commit downloaded before (version_here),
    else the Hub's; without the Hub, the downloaded snapshot's files."""
    commit = version_here(repo, rev, tag, kind)
    if commit and kind == "weights" and not tag and rev == "main":
        base = paths.HF_HUB / f"models--{repo.replace('/', '--')}"
        files = gguf_names.model_files(paths.gguf_files(base / "snapshots" / commit))
        if any(not gguf_names.is_pack(f) or downloads.pack_tag(base, base / "snapshots" / commit, f) for f in files):
            commit = None  # (a repository of GGUF files or of several packs as a whole: the newest, which another one is downloaded from)
    try:
        commit = commit or commit_of(repo, rev)
        return commit, files_of(repo, commit), False
    except OSError:
        snap = paths.snapshot(repo, paths.commit_of(repo, None if rev == "main" else rev, tag, kind))  # (or FileNotFoundError)
        return snap.name, [(str(f.relative_to(snap)).replace(os.sep, "/"), f.stat().st_size, None)
                           for f in snap.rglob("*") if f.is_file()], True


def small_file(repo, commit, name, snap):
    """A small file of a repository (config, tokenizer): the downloaded one, else from the Hub."""
    local = snap / name
    return local.read_bytes() if local.is_file() else get(f"{HF}/{repo}/resolve/{commit}/{urllib.parse.quote(name)}")


def model_info(family):
    """The model's file of the configurator (frontend/models/*.toml), {} for none."""
    import catalog

    return catalog.models().get(family) or {}


def compare_tokenizer(family, tok):
    """How a checkpoint's tokenizer (tokenizer.json as a dict) compares with its model's (the digests in the model's
    file): {same, vocabulary, added_tokens, text}."""
    m = model_info(family)
    vocab, added = gguf_tokenizer.vocabulary_digest(tok)
    if not m.get("vocabulary"):
        return {"same": None, "text": "no tokenizer of the model to compare with"}
    same_vocab, same_added = vocab == m["vocabulary"], added == m.get("added_tokens")
    if [vocab, added] == m.get("basalt_tokenizer"):
        same_vocab = same_added = True
    if same_vocab and same_added:
        text = f"the same as {m['name']}'s"
    elif same_vocab:
        text = f"{m['name']}'s vocabulary with other added tokens (special tokens): the reasoning and tool call marks " \
               "may differ"
    else:
        text = f"another vocabulary than {m['name']}'s: the model's draft models do not fit it (spec = none)"
    return {"same": same_vocab and same_added, "vocabulary": same_vocab, "added_tokens": same_added, "text": text}


def compare_template(family, text):
    """How a checkpoint's chat template compares with those the model's file knows: {same_as, chars, text}."""
    d = gguf_tokenizer.template_digest(text)
    if d is None:
        return {"same_as": None, "chars": 0, "text": "no chat template"}
    known = model_info(family).get("templates") or {}
    if d in known:
        return {"same_as": known[d], "chars": len(text), "text": f"the same as {known[d]}"}
    return {"same_as": None, "chars": len(text), "digest": d,
            "text": f"its own ({len(text):,} characters): prompts are rendered with it"}


def missing_bytes(snap, files, sizes):
    return sum(sizes.get(f, 0) for f in files if not ((snap / f).is_file() and (snap / f).stat().st_size == sizes.get(f)))


def check_table(value):
    """None if the n-gram table QWEN4_PLE_TABLE names is one the engine reads (a repository's: from its header), else
    why not."""
    spec = gguf_names.parse(value)
    if spec and spec[0] == "file":
        return ggufmeta.check_table(ggufmeta.header(paths.table_path(value))[1])
    repo, rev, quant = spec[1:] if spec else (*(paths.hf_repo(value) or (None, None)), None)
    if not repo:
        return f"QWEN4_PLE_TABLE: a .gguf file or ORG/NAME[@REVISION][:QUANT], not {value!r}"
    commit, listing, _ = listing_of(repo, rev or "main")
    name = gguf_names.pick_table([p for p, _, _ in listing], quant)
    snap = paths.HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / commit
    why = ggufmeta.check_table(gguf_header(repo, commit, name, snap / name)[1])
    return f"{repo}/{name}: {why}" if why else None


def draft_files(repo, commit, snap, names):
    """The files of the DFlash 2 drafter in a repository (drafters.files)."""
    return drafters.files(names, lambda: small_file(repo, commit, drafters.INDEX, snap))


def check_drafter(repo, commit, snap, files, family):
    """(None or why the engine does not run the DFlash 2 drafter of these files for the model, notes)."""
    dims, tensors = models.of(family).facts["drafter"], {}
    config_json = json.loads(small_file(repo, commit, drafters.CONFIG, snap))
    if why := drafters.config_problem(config_json, dims):
        return why, []
    for name in files:
        if name.endswith(".safetensors"):
            if (snap / name).is_file():
                with open(snap / name, "rb") as f:
                    tensors.update(drafters.header(lambda at, n: (f.seek(at), f.read(n))[1]))
            else:
                url = f"{HF}/{repo}/resolve/{commit}/{urllib.parse.quote(name)}"
                tensors.update(drafters.header(lambda at, n: get(url, {"Range": f"bytes={at}-{at + n - 1}"})))
    return drafters.check(config_json, tensors, dims)


def draft_compat(name, family):
    """extra_compat() of a DFlash 2 drafter (model.draft_model) for the model `family`."""
    out = {"name": name, "ok": False, "why": None}
    parts = paths.name_parts(name, "draft")
    try:
        if not parts:
            path = pathlib.Path(name)
            if not path.is_absolute() and not path.exists():
                return {**out, "why": drafters.FORM}
            if not path.is_dir():
                return {**out, "path": str(path), "missing": True, "why": "no such folder on this system"}
            why, notes = drafters.check(*drafters.local(path), models.of(family).facts["drafter"])
            return {**out, "path": str(path), "ok": why is None, "why": why, "notes": notes}
        commit, listing, offline = listing_of(parts[0], parts[1] or "main", None, "draft")
    except FileNotFoundError as e:
        return {**out, "why": f"cannot reach {HF} and not downloaded ({e})"}
    except (OSError, ValueError, KeyError, struct.error) as e:
        return {**out, "why": str(e)}
    repo, sizes = parts[0], {p: s for p, s, _ in listing}
    snap = paths.HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / commit
    out.update(repo=repo, commit=commit, offline=offline, tested=checkpoints.DFLASH2S.get(repo) == commit)
    try:
        files = draft_files(repo, commit, snap, list(sizes))
        why, notes = check_drafter(repo, commit, snap, files, family)
    except (OSError, ValueError, KeyError, struct.error) as e:
        return {**out, "why": str(e)}
    return {**out, "ok": why is None, "why": why, "notes": notes, "bytes": sum(sizes[f] for f in files),
            "download": missing_bytes(snap, files, sizes)}


EXTRA_FILES = 12  # files of a repository whose headers one check reads (the smallest)
ADAPTER_BYTES = 8e9  # a larger GGUF is a merged model (rank 128 on every projection of a 30B is 2 GB)


def lora_facts(repo, commit, snap, files, family):
    """(None or why not, {rank, base}) of an adapter's files ([weights, config] or [a .gguf]), from the config or the
    header."""
    if files[0].endswith(".gguf"):
        kv, tensors = gguf_header(repo, commit, files[0], snap / files[0])
        rank = next((min(t[1]) for n, t in tensors.items() if n.endswith(".lora_a")), None)
        return adapters.check_gguf(kv, family), {"rank": rank, "base": kv.get("general.base_model.0.name")}
    text = small_file(repo, commit, files[1], snap)
    c = json.loads(text)
    return adapters.check_config(text), {"rank": c.get("r"), "base": c.get("base_model_name_or_path")}


def extra_compat(what, name, family):
    """Whether the engines take what a name of model.lora (what "lora": one adapter, for the model `family`) or
    model.ple_table ("table") stands for, from headers only: {name, repo, ok, why, choices: the adapters or tables in
    the repository ({which: what follows the colon, file, bytes, download, format, ok (None: not checked), why, rank,
    base}), which: the one the name stands for (None: one must be chosen)}, or for a path {name, path, missing, ok, why}."""
    out = {"name": name, "ok": False, "why": None}
    try:
        if what == "lora":
            if not models.of(family).lora:
                return {**out, "why": f"LoRA adapters are not supported with {models.of(family).name}"}
            a = adapters.Adapter(name)
            path, repo, rev, which = a.path, a.repo, a.revision, a.which
        else:
            spec = gguf_names.parse(name)
            path = spec[1] if spec and spec[0] == "file" else None
            repo, rev, which = spec[1:] if spec and not path else (*(paths.hf_repo(name) or (None, None)), None)
            if not path and not repo:
                return {**out, "why": "a .gguf file or ORG/NAME[@REVISION][:QUANT]"}
        if path:
            if not path.exists():
                return {**out, "path": str(path), "missing": True, "why": "no such file or folder on this system"}
            if what == "table":
                why, facts = check_table(name), {}
            else:
                f = a.files()
                files = [f.name] if f.suffix == ".gguf" else [adapters.WEIGHTS, adapters.CONFIG]
                why, facts = lora_facts(None, None, f.parent if f.suffix == ".gguf" else f, files, family)
            return {**out, "path": str(path), "ok": why is None, "why": why, **facts}
    except (OSError, ValueError, KeyError, struct.error) as e:
        return {**out, "why": str(e).removeprefix("model.lora: ").removeprefix("model.ple_table: ")}
    try:
        commit, listing, offline = listing_of(repo, rev or "main", which, what)
    except (OSError, FileNotFoundError) as e:
        return {**out, "repo": repo, "why": f"cannot reach {HF} and not downloaded ({e})"}
    snap = paths.HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / commit
    names, sizes = [p for p, _, _ in listing], {p: s for p, s, _ in listing}
    out.update(repo=repo, commit=commit, offline=offline)
    found = adapters.found_in(names, which) if what == "lora" else {f: [f] for f in gguf_names.table_files(names)}
    choices = [{"which": k if what == "lora" else gguf_names.file_tag(k), "file": f[0], "files": f, "ok": None, "why": None,
                "format": "gguf" if f[0].endswith(".gguf") else "peft", "bytes": sum(sizes.get(p, 0) for p in f),
                "download": missing_bytes(snap, f, sizes)} for k, f in found.items()]
    try:
        chosen = adapters.pick(names, which)[0] if what == "lora" else gguf_names.pick_table(names, which)
    except ValueError as e:  # (NotThere is one: nothing there, or nothing of this name)
        chosen = None
        if which or not choices:
            out["why"] = str(e)

    def look(c):
        try:
            if what == "lora" and c["format"] == "gguf" and c["bytes"] > ADAPTER_BYTES:
                c["why"] = "a merged model, by its size: choose it as the checkpoint instead"
            elif what == "lora":
                c["why"], facts = lora_facts(repo, commit, snap, c["files"], family)
                c.update(facts)
            else:
                c["why"] = ggufmeta.check_table(gguf_header(repo, commit, c["file"], snap / c["file"])[1])
        except (OSError, ValueError, KeyError, IndexError, struct.error) as e:
            c["why"] = str(e)
        c["ok"] = c["why"] is None

    first = sorted(choices, key=lambda c: (c["file"] != chosen, c["bytes"]))[:EXTRA_FILES]
    with cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(look, first))
    for c in choices:
        del c["files"]
    hit = next((c for c in choices if c["file"] == chosen), None)
    if hit:
        out.update(ok=hit["ok"], why=hit["why"], which=hit["which"])
    elif not out["why"]:
        good = any(c["ok"] for c in choices)
        out.update(which=None, ok=None if good else False, why=None if good else choices[0]["why"])
    return {**out, "choices": choices}


def check_quant(repo, commit, snap, q, sizes):
    """Reads the header of one of gguf_compat()'s quantizations q and fills in checked, ok, why and family; returns its
    metadata (None: unreadable)."""
    kv, model = None, None
    try:
        kv, tensors = gguf_header(repo, commit, q["file"], snap / q["file"], sizes.get(q["file"]))
        model = ggufmeta.model_type(kv)
        why = check_gguf(kv, tensors)
        if not why and model == "qwen4_moe":
            table = os.environ.get("QWEN4_PLE_TABLE")
            second = gguf_names.parts(q["file"])[-1]
            why = check_table(table) if table else ggufmeta.check_table(
                tensors if second == q["file"] else gguf_header(repo, commit, second, snap / second)[1])
    except (OSError, ValueError, KeyError, IndexError, struct.error) as e:
        why = str(e)
    q.update(checked=True, ok=why is None, why=why, family=model)
    return kv


def gguf_compat(repo, commit, snap, names, sizes, quant, all_quants, name=None, chosen=None):
    """compat() of a repository of GGUF files or Basalt packs: every quantization with its size and its name as weights
    (after `name`, the repository's with a revision; None: its path in snap), and the chosen one's header checked (all
    of them with all_quants: a few MB each). Among several Basalt packs none is chosen: all are checked."""
    files = gguf_names.model_files(names)
    alone = name and gguf_names.packs_only(names) and len(files) == 1  # (ORG/NAME is enough)
    quants = [{"tag": (tag := gguf_names.tag_of(f, names)), "file": f, "bytes": sum(sizes.get(p, 0) for p in gguf_names.parts(f)),
               "weights": str(snap / f) if not name else name if alone else f"{name}:{tag}", "checked": False} for f in files]
    out = {"format": "basalt" if gguf_names.packs_only(names) else "gguf", "quants": quants}
    try:
        chosen = chosen or gguf_names.pick(names, quant)
    except gguf_names.Several as e:
        few = e.files
        with cf.ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda q: check_quant(repo, commit, snap, q, sizes), [q for q in quants if q["file"] in few or all_quants]))
        return {**out, "format": "basalt", "quants": [q for q in quants if q["file"] in few] if quant else quants, "ok": None, "choose": True,
                "family": next((q["family"] for q in quants if q.get("family")), None),
                "note": f"several Basalt packs{f' match {quant}' if quant else ''}: choose one (ORG/NAME:PACK)"}
    except ValueError as e:
        if not files or quant:
            return {**out, "why": str(e)}
        # (nothing named and no quantization the server would take by itself: the smallest is checked for the repository)
        chosen = min(quants, key=lambda q: q["bytes"])["file"]
        out["choose"] = True
    kv_chosen = None
    for q in quants:
        if q["file"] != chosen and not all_quants:
            continue
        kv = check_quant(repo, commit, snap, q, sizes)
        if q["file"] == chosen:
            kv_chosen = kv
    q = next(x for x in quants if x["file"] == chosen)
    wanted = gguf_names.parts(chosen)
    extra = gguf_names.companions(names, chosen, mmproj=True, mtp=False)
    out.update(format="basalt" if gguf_names.is_pack(chosen) else "gguf", quant=q["tag"], choice=q["weights"], file=chosen, family=q["family"], ok=q["ok"], why=q["why"], bytes=q["bytes"],
               download=missing_bytes(snap, wanted, sizes), mmproj=extra[0] if extra else None,
               mmproj_bytes=sizes.get(extra[0]) if extra else None)
    if kv_chosen is not None and q["family"]:
        try:
            out["tokenizer"] = compare_tokenizer(q["family"], gguf_tokenizer.tokenizer_json(kv_chosen))
        except (ValueError, KeyError) as e:
            out["tokenizer"] = {"same": False, "text": str(e)}
        out["template"] = compare_template(q["family"], kv_chosen.get("tokenizer.chat_template"))
    return out


def safetensors_compat(repo, commit, snap, names, sizes, listing):
    """compat() of a repository of safetensors files: config.json says the model and the format, the engine's plan of
    the headers whether it runs (without the engine library: not checked), tokenizer.json and the template how they
    compare."""
    if releases.INDEX in names and "config.json" in names and \
            json.loads(small_file(repo, commit, "config.json", snap)).get("model_type") == "qwen4_moe":
        weight_map = json.loads(small_file(repo, commit, releases.INDEX, snap))["weight_map"]
        shards, why = releases.qwen4_shards(weight_map), releases.qwen4_problem(weight_map)
        return {"format": "bf16" if why else "nvfp4", "family": "qwen4_moe", "ok": why is None, "why": why,
                "bytes": sum(sizes.get(p, 0) for p in shards), "download": missing_bytes(snap, shards, sizes)}
    if repo == checkpoints.NEMOCHONK[0]:  # (Mistral's files; the engine checks the shapes when it loads them)
        return {"format": "mxfp4", "family": "nemochonk", "ok": True, "why": None, "bytes": sum(sizes.get(p, 0) for p in names),
                "download": missing_bytes(snap, names, sizes)}
    if "config.json" not in names:
        if "params.json" in names:
            return {"format": None, "why": "a checkpoint in Mistral's format other than the release: the server reads "
                                           f"{checkpoints.NEMOCHONK[0]} (nemochonk) and GGUF files"}
        if any(p.endswith(adapters.WEIGHTS) for p in names):
            return {"format": None, "why": "a LoRA adapter, not a checkpoint: name it in model.lora (QJET_LORA) beside the weights"}
        return {"format": None, "why": "no config.json and no GGUF model file or Basalt pack: not a checkpoint the server reads"}
    cfg = json.loads(small_file(repo, commit, "config.json", snap))
    mt = cfg.get("model_type")
    family = mt if mt in config.FAMILIES else None
    qc = cfg.get("quantization_config") or {}
    method = str(qc.get("quant_method") or "")
    fmt = "nvfp4" if method == "modelopt" or "fp4" in json.dumps(qc).lower() else (method or "bf16")
    shards = [p for p in names if p.endswith(".safetensors")]
    out = {"format": fmt, "family": family, "bytes": sum(sizes.get(p, 0) for p in shards),
           "download": missing_bytes(snap, [p for p in names if p.endswith(".safetensors") or p in SERVER_FILES], sizes)}
    if family is None:
        return {**out, "why": f"model_type {mt}: not a model the server runs ({', '.join(config.FAMILIES)})"}
    why = check_remote(repo, commit, listing)
    out.update(ok=why is None, why=why, checked=not (why or "").startswith("skipped"))
    if out["checked"] is False:
        out.update(ok=None, why=None, note=why)
    if "tokenizer.json" in names:
        out["tokenizer"] = compare_tokenizer(family, json.loads(small_file(repo, commit, "tokenizer.json", snap)))
    template = None
    if "chat_template.jinja" in names:
        template = small_file(repo, commit, "chat_template.jinja", snap).decode("utf-8")
    elif "tokenizer_config.json" in names:
        template = json.loads(small_file(repo, commit, "tokenizer_config.json", snap)).get("chat_template")
    out["template"] = compare_template(family, template if isinstance(template, str) else None)
    return out


def compat(weights, all_quants=False):
    """Whether the server runs a checkpoint, from its headers only (nothing else is downloaded): {weights, repo, commit,
    format, family, ok, why, bytes (its model files), download (what is not here yet), tokenizer and template (how
    they compare with the model's), quants (a GGUF repository's quantizations: tag, file, bytes, and for those checked
    ok and why), mmproj}."""
    out = {"weights": weights, "ok": False, "why": None}
    spec = gguf_names.parse(weights)
    if spec and spec[0] == "file":
        f = spec[1]
        if not f.is_file():
            return {**out, "why": f"{f}: no such file"}
        snap, name = f.parent, f.name
        names = paths.gguf_files(snap)
        sizes = {n: (snap / n).stat().st_size for n in names}
        return {**out, **gguf_compat(None, None, snap, names, sizes, None, all_quants, chosen=name)}
    quant = None
    if weights in VARIANT_PINS:
        repo, rev = VARIANT_PINS[weights][0][:2]
    elif weights in checkpoints.RELEASES:
        repo, rev = checkpoints.RELEASES[weights]
    elif spec:
        repo, rev, quant = spec[1], spec[2] or "main", spec[3]
    elif r := paths.hf_repo(weights):
        repo, rev = r[0], r[1] or "main"
    else:
        return {**out, "why": f"not a weight variant ({', '.join(VARIANT_PINS)}), ORG/NAME[@REVISION] or "
                              "ORG/NAME[@REVISION]:QUANT"}
    try:
        commit, listing, offline = listing_of(repo, rev, quant)
    except (OSError, FileNotFoundError) as e:
        return {**out, "repo": repo, "why": f"cannot reach {HF} and not downloaded ({e})"}
    snap = paths.HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / commit
    names = [p for p, _, _ in listing]
    sizes = {p: s for p, s, _ in listing}
    out.update(repo=repo, commit=commit, offline=offline)
    gguf = gguf_names.model_files(names)
    if quant and not gguf:
        return {**out, "why": f"{repo} has no GGUF model files or Basalt packs (no {quant})"}
    if gguf and (quant or not any(p.endswith(".safetensors") for p in names)):  # (unsloth's have a config.json too)
        return {**out, **gguf_compat(repo, commit, snap, names, sizes, quant, all_quants, weights.partition(":")[0])}
    try:
        return {**out, **safetensors_compat(repo, commit, snap, names, sizes, listing)}
    except (OSError, ValueError) as e:
        return {**out, "why": str(e)}


def say_compat(c):
    """compat()'s answer: one "compat" event, or text lines."""
    if JSON:
        say(f"{c['weights']}: " + ("the server runs it" if c.get("ok") else c.get("why") or c.get("note") or "not checked"),
            "compat", **c)
        return
    print(f"{c['weights']}: {c.get('repo') or ''}{'@' + c['commit'][:7] if c.get('commit') else ''} "
          f"{c.get('format') or ''} {model_info(c.get('family')).get('name', c.get('family') or '')}".rstrip())
    print("  " + ("runs: yes" if c.get("ok") else f"runs: no ({c['why']})" if c.get("why") else f"runs: {c.get('note') or 'not checked'}"))
    if c.get("bytes"):
        print(f"  size: {c['bytes'] / 1e9:.1f} GB, {c.get('download', 0) / 1e9:.1f} GB to download")
    for k in ("tokenizer", "template"):
        if c.get(k):
            print(f"  {k}: {c[k]['text']}")
    wide = max([14, *(len(q["tag"]) for q in c.get("quants") or ())])
    for q in c.get("quants") or ():
        state = "" if not q["checked"] else " ok" if q["ok"] else f" no: {q['why']}"
        print(f"  {q['tag']:<{wide}} {q['bytes'] / 1e9:6.1f} GB{state}")


KINDS = ("weights", "lora", "table", "draft")  # what a name is of: model.weights, one of model.lora, model.ple_table, model.draft_model


def tree_of(repo, rev):
    """{path: (size, SHA-256 of an LFS file, else git's hash)} of a revision."""
    return {t["path"]: (t["size"], t.get("lfs", {}).get("oid") or t["oid"])
            for t in json.loads(get(f"{HF}/api/models/{repo}/tree/{rev}?recursive=true")) if t["type"] == "file"}


def versions(kind, name):
    """downloads.local_versions(name, kind) and, from the Hub, whether a newer version has other files than the one in use:
    newest: {commit, date}, changed: its files that differ (None: nothing downloaded to compare with), download: bytes,
    log: [{date, title}] of the commits since, titles once, without those of the README; or why not in `error`."""
    out = downloads.local_versions(name, kind)
    if out is None or out["fixed"]:
        return {"name": name, "kind": kind, **(out or {"error": "a file of this system has no versions"})}
    out = {"name": name, "kind": kind, **out}
    repo, tag, current = out["repo"], out["tag"], out["current"]
    branch = "main" if not out["revision"] or re.fullmatch(r"[0-9a-f]{7,40}", out["revision"]) else out["revision"]
    base = paths.HF_HUB / f"models--{repo.replace('/', '--')}"
    try:
        log = json.loads(get(f"{HF}/api/models/{repo}/commits/{urllib.parse.quote(branch, safe='')}?limit=100"))
        dates = {c["id"]: c["date"] for c in log}
        for v in out["versions"]:
            v["date"] = dates.get(v["commit"])
        newest = log[0]["id"]
        out["newest"] = {"commit": newest, "date": log[0]["date"]}
        new = tree_of(repo, newest)
    except (OSError, IndexError, KeyError) as e:
        return {**out, "error": f"cannot read {repo} at {HF} ({e})"}
    try:
        wanted = downloads.version_files(list(new), tag, kind)
    except gguf_names.Several as e:
        return {**out, "gone": True, "error": f"the newest version has {e}"}
    except ValueError as e:
        return {**out, "gone": True, "error": f"the newest version does not have it: {e}"}
    if kind == "weights" and wanted[0].endswith(".gguf"):
        if os.environ.get("QWEN4_PLE_TABLE"):  # (the model's own table is not used)
            wanted = wanted[:1]
        wanted += gguf_names.companions(list(new), wanted[0], mmproj=os.environ.get("VISION") != "off", mtp=False)
    snap, known = base / "snapshots" / (current or "-"), sha_cache(base)
    try:
        old = tree_of(repo, current) if current else {}
    except OSError:  # (a commit the repository no longer has: what is known of the files here)
        old = {f.relative_to(snap).as_posix(): (f.stat().st_size, (known.get(f.relative_to(base).as_posix()) or [0, 0, None])[2])
               for f in snap.rglob("*") if f.is_file()}
    here = {h for p, (_, h) in old.items() if h and (snap / p).is_file()} | {v[2] for k, v in known.items() if (base / k).is_file()}
    changed = [p for p in wanted if new[p] != old.get(p)]
    part = lambda p: f.stat().st_size if (f := base / "snapshots" / newest / (p + ".incomplete")).is_file() else 0  # noqa: E731
    titles = {}
    for c in log:
        if c["id"] == current:
            break
        if not re.search(r"readme|\.gitattributes", c["title"], re.I):
            titles.setdefault(c["title"], c["date"])
    out.update(changed=changed if current else None, log=[{"date": d, "title": t} for t, d in titles.items()][:8] if current else [],
               download=sum(new[p][0] - part(p) for p in wanted
                            if new[p][1] not in here and not (base / "snapshots" / newest / p).is_file()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=os.environ.get("WEIGHTS") or "gdnfp4",
                    help="a weight variant (gdnfp4, nvidia, quasar), a Hugging Face repository ORG/NAME[@REVISION], or a GGUF "
                         "file or Basalt pack of one: ORG/NAME[@REVISION]:QUANT")
    ap.add_argument("--no-draft", action="store_true", default=os.environ.get("SPEC") == "none",
                    help="without the draft of SPEC (DSpine by default; speculative decoding off: SPEC=none)")
    ap.add_argument("--no-check", action="store_true", help="download a repository without the engine's check")
    ap.add_argument("--jobs", type=int, default=4, help="files downloaded at once")
    ap.add_argument("--dry-run", action="store_true", help="check and list the files to download, download none")
    ap.add_argument("--also", action="append", default=[], metavar="WEIGHTS",
                    help="another checkpoint to download: nvidia, quasar, bf16, ORG/NAME[@REVISION][:QUANT] (repeatable)")
    ap.add_argument("--update", action="store_true",
                    help="move a branch (main) already downloaded to its newest commit; without it the commit "
                         "downloaded before stays, so a start never downloads again when the repository changes")
    ap.add_argument("--fix-links", action="store_true", help="on Windows: the model's LX symlinks as hard links to their blobs")
    ap.add_argument("--list", action="store_true", help="list the checkpoints in the models folder (HF_HOME), as JSON")
    ap.add_argument("--remove", metavar="WEIGHTS", help="delete a checkpoint from the models folder (with --dry-run: "
                    "list what it deletes); its draft model and other repositories stay")
    ap.add_argument("--versions", nargs=2, metavar=("KIND", "NAME"), help="only say which versions (commits) of a checkpoint are "
                    "here and whether its repository has a newer one with other files; KIND weights, lora, table or draft (names of "
                    "model.weights, model.lora, model.ple_table, model.draft_model)")
    ap.add_argument("--version", nargs=3, metavar=("KIND", "NAME", "COMMIT"), action="append", default=[],
                    help="the version a name without @REVISION stands for from now on, downloaded if it is not here")
    ap.add_argument("--check", action="store_true", help="only check whether the server runs --weights, from its "
                    "headers (nothing downloaded): the model, the format, the size, a GGUF repository's quantizations, "
                    "how the tokenizer and the chat template compare with the model's")
    ap.add_argument("--check-lora", metavar="NAME", help="only check whether the engine takes a LoRA adapter (one of "
                    "model.lora, without its scale) for the model --family, and list the repository's")
    ap.add_argument("--check-table", metavar="NAME", help="the same for an n-gram table of Qwen4-35B-A3B (model.ple_table)")
    ap.add_argument("--check-draft", metavar="NAME", help="the same for a DFlash 2 drafter (model.draft_model) of the model --family: "
                    "a repository or a folder")
    ap.add_argument("--family", default="qwen3_5", choices=config.FAMILIES, help="with --check-lora and --check-draft: the model")
    ap.add_argument("--all-quants", action="store_true", help="with --check: read every quantization's header (a few MB "
                    "each), not only the named one's")
    ap.add_argument("--json", action="store_true", help="one JSON object per line: events repo, plan, start, progress, "
                    "retry, note, done, error, compat (the configurator)")
    args = ap.parse_args()
    global JSON
    JSON = args.json

    if args.fix_links:
        print(json.dumps(fix_links()))
        return
    if args.check:
        say_compat(compat(args.weights, args.all_quants))
        return
    if args.check_draft:
        c = draft_compat(args.check_draft, args.family)
        say("\n  ".join([f"{c['name']}: " + (f"the engine runs it ({c['bytes'] / 1e9:.2f} GB)" if c["ok"] and c.get("bytes") else
                                            "the engine runs it" if c["ok"] else c["why"]), *c.get("notes", ())]), "extra", **c)
        return
    if args.check_lora or args.check_table:
        c = extra_compat("lora", args.check_lora, args.family) if args.check_lora else \
            extra_compat("table", args.check_table, "qwen4_moe")
        say(f"{c['name']}: " + ("the engine takes it" if c["ok"] else c["why"] or "several, name one after a colon")
            + "".join(f"\n  {x['which'] or '(at the top)'}: {x['bytes'] / 1e9:.2f} GB, "
                      f"{'ok' if x['ok'] else x['why'] or 'not checked'}" for x in c.get("choices") or ()), "extra", **c)
        return
    if args.versions:
        if args.versions[0] not in KINDS:
            fail(f"--versions: {', '.join(KINDS)}, not {args.versions[0]!r}")
        try:
            v = versions(*args.versions)
        except ValueError as e:
            fail(str(e))
        day = lambda x: (x or "")[:10]  # noqa: E731
        say("\n".join([v["name"]] + [f"  {x['commit'][:7]} {day(x.get('date'))} {x['bytes'] / 1e9:.2f} GB{' (in use)' if x['current'] else ''}"
                                     for x in v.get("versions", [])]
                      + ([f"  newest: {v['newest']['commit'][:7]} {day(v['newest']['date'])}: "
                          + ("not downloaded" if v.get("changed") is None else f"{len(v['changed'])} other files" if v["changed"] else "the same files")
                          + f", {v['download'] / 1e9:.2f} GB to download"] if "download" in v else [])
                      + [f"    {x['date'][:10]} {x['title']}" for x in v.get("log", [])]
                      + ([f"  {v['error']}"] if v.get("error") else [])), "versions", **v)
        return
    if args.list:
        import configurator
        print(json.dumps(configurator.scan(paths.HF_HUB.parent), indent=1))
        return
    if args.remove:
        try:
            done = (downloads.removal if args.dry_run else downloads.remove)(args.remove)
        except (OSError, ValueError) as e:
            fail(f"--remove {args.remove}: {e}")
        say(f"{args.remove}: {'would delete' if args.dry_run else 'deleted'} {done['bytes'] / 1e9:.2f} GB "
            f"({'the repository ' + done['repo'] if done['whole'] else ', '.join(done['paths'])})", "removed", **done)
        return

    pins = []
    vision = os.environ.get("VISION") != "off"
    draft_model = os.environ.get("QJET_DRAFT_MODEL")
    mtp = (os.environ.get("QWEN4_SPEC") or "").startswith("mtp")

    try:
        lora = adapters.parse(os.environ.get("QJET_LORA"))
    except ValueError as e:
        fail(str(e))

    def add(*new):
        pins.extend(p for p in new if p not in pins)

    def add_drafter(family, main):
        """What the main checkpoint, of the model `family`, is served with besides: the drafter, when it is another
        checkpoint, and the LoRA adapters of QJET_LORA (model.lora)."""
        for a in lora if main else ():
            if not models.of(family).lora:
                fail(f"model.lora: LoRA adapters are not supported with {models.of(family).name}")
            if a.repo:
                add((a.repo, a.revision or "main", "lora", (a.which, family)))
            elif not a.path.exists():  # (a path inside the container, perhaps)
                say(f"model.lora: {a.path} is not on this system; the server looks for it when it starts", "note")
        if not main or args.no_draft:
            return
        spec = spec_of(family)
        if draft_model and spec == "dflash2" and not (mtp and family == "qwen4_moe"):
            if part := paths.name_parts(draft_model, "draft"):
                add((part[0], part[1] or "main", "draft", family))
            elif not pathlib.Path(draft_model).is_dir():  # (a path inside the container, perhaps)
                say(f"model.draft_model: {draft_model} is not on this system; the server looks for it when it starts", "note")
            elif not args.no_check and (why := drafters.problem(draft_model, models.of(family).facts["drafter"])):
                fail(why)
        elif pin := models.of(family).drafter(spec):
            add((*pin, None, None))

    def spec_of(family):
        """SPEC; unset, the model's default, or dflash2 when model.draft_model names a drafter (models' start_spec)."""
        return os.environ.get("SPEC") or ("dflash2" if draft_model and "dflash2" in models.of(family).specs else models.of(family).defaults["model.spec"])

    def add_table(value):
        """Qwen4-35B-A3B's n-gram table that a QWEN4_PLE_TABLE value names: checked (a file) or added to pins."""
        if (table := gguf_names.parse(value)) and table[0] == "file":
            if not args.no_check and (why := check_table(value)):
                fail(why)
        elif r := table[1:] if table else (*(paths.hf_repo(value) or fail(check_table(value))), None):
            add((r[0], r[1] or "main", "table", r[2]))

    for opt, w in [("--weights", args.weights)] + [("--also", a) for a in args.also]:
        spec = gguf_names.parse(w)
        main = opt == "--weights"
        repo, rev = checkpoints.RELEASES.get(w) or paths.hf_repo(w) or (None, None)
        release = next((name for name, pin in checkpoints.RELEASES.items() if pin[0] == repo), None)
        if release:  # (another model's release, by its name or its repository: the tested revision unless one is named)
            model = models.named(release)
            check = ("check-main" if main else "check") if model.planner == "engine" else None  # (else checked at the load)
            add((repo, rev or checkpoints.RELEASES[release][1], check, None))
            add_drafter(model.family, main)
        elif w in VARIANT_PINS or w == "bf16":
            add(*[(pin[0], pin[1], None, pin[2] if len(pin) > 2 else None) for pin in VARIANT_PINS.get(w, [checkpoints.BF16])])
            add_drafter("qwen3_5", main)
        elif spec and spec[0] == "repo":  # (a GGUF: its header says which model, add_drafter())
            add((spec[1], spec[2] or "main", "gguf-main" if main else "gguf", spec[3]))
        elif spec:  # (a local .gguf file)
            if not spec[1].is_file():
                fail(f"{opt}: {w}: no such file")
            try:
                add_drafter(ggufmeta.model_type(ggufmeta.header(spec[1])[0]), main)
            except (OSError, ValueError, KeyError) as e:
                fail(f"{opt}: {w}: {e}")
        elif repo:
            add((repo, rev or "main", "check-main" if main else "check", None))
        else:
            fail(f"{opt}: a weight variant ({', '.join(VARIANT_PINS)}), ORG/NAME[@REVISION] or ORG/NAME[@REVISION]:QUANT, "
                     f"not {w!r}")

    chosen = {}  # (--version: {(kind, repository, tag): commit})
    for kind, name, commit in args.version:
        try:
            part = paths.name_parts(name, kind) if kind in KINDS and re.fullmatch(r"[0-9a-f]{40}", commit) else None
        except ValueError:
            part = None
        if not part or part[1]:
            fail(f"--version {kind} {name} {commit}: KIND ({', '.join(KINDS)}), a repository's name without @REVISION and a whole commit")
        chosen[kind, part[0], part[2]] = commit
    moves = []  # (names that move to another version when everything is here: [(the file of refs/, commit)])

    def settle():
        for file, commit in moves:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(commit, encoding="utf-8")

    todo, total, planned, ready = [], 0, 0, 0
    for repo, rev, check, only in pins:  # (add_drafter() adds to pins while this runs)
        main = bool(check) and check.endswith("-main")
        check = check and check.removesuffix("-main")
        base = paths.HF_HUB / f"models--{repo.replace('/', '--')}"
        kind = check if check in ("lora", "table", "draft") else "weights"
        tag = only[0] if check == "lora" else only if check in ("gguf", "table") else None
        ref = paths.version_ref(repo, tag, kind) if rev == "main" else base / "refs" / rev
        here = version_here(repo, rev, tag, kind)
        pick = chosen.get((kind, repo, tag)) if rev == "main" else None
        try:
            commit = pick or (here if here and not (args.update and here != rev) else commit_of(repo, rev))
            listing = [f for f in files_of(repo, commit) if only is None or check in ("gguf", "table", "lora", "draft") or f[0] == only]
        except OSError as e:  # (offline: a snapshot already here is used as it is)
            try:
                snap = paths.snapshot(repo, pick or paths.commit_of(repo, None if rev == "main" else rev, tag, kind))
            except FileNotFoundError:
                fail(f"{repo}: cannot reach {HF} ({e})")
            if pick:
                moves.append((ref, pick))
            say(f"{repo}: cannot reach {HF} ({e}); using {snap}", "offline", repo=repo)
            continue
        names = [p for p, _, _ in listing]
        snap = base / "snapshots" / commit
        if check == "check" and (gguf_names.packs_only(names) or "config.json" not in names and gguf_names.model_files(names)):
            check = "gguf"  # (ORG/NAME of a repository of GGUF files: llama.cpp's default file; its only Basalt pack)
        elif check == "check" and "config.json" in names:
            add_drafter(json.loads(small_file(repo, commit, "config.json", snap)).get("model_type"), main)
        gguf_ok = False
        if check in ("check", None) and only is None and releases.INDEX in names and (
                repo == checkpoints.QWEN4_NVFP4[0] or check == "check" and "config.json" in names and
                json.loads(small_file(repo, commit, "config.json", snap)).get("model_type") == "qwen4_moe"):
            # A safetensors checkpoint of Qwen4-35B-A3B: the shards the engine reads, and a table instead of its BF16 one
            weight_map = json.loads(small_file(repo, commit, releases.INDEX, snap))["weight_map"]
            if not args.no_check and (why := releases.qwen4_problem(weight_map)):
                fail(f"{repo}@{commit[:7]} cannot be served: {why}")
            shards = releases.qwen4_shards(weight_map)
            listing = [f for f in listing if f[0] in shards or not f[0].endswith((".safetensors", ".py"))]
            add_table(os.environ.get("QWEN4_PLE_TABLE") or checkpoints.QWEN4_TESTED)
            check = None
        if check == "table":  # (Qwen4-35B-A3B's n-gram table from another repository, or another quantization's)
            try:
                only = gguf_names.pick_table(names, only)
                why = None if args.no_check else ggufmeta.check_table(gguf_header(repo, commit, only, snap / only)[1])
            except (OSError, ValueError, KeyError, struct.error) as e:
                why = str(e)
            if why:
                fail(f"{repo}@{commit[:7]}: {why}")
            listing = [f for f in listing if f[0] == only]
        if check == "draft":
            try:
                wanted = draft_files(repo, commit, snap, names)
                why, notes = (None, []) if args.no_check else check_drafter(repo, commit, snap, wanted, only)
            except (OSError, ValueError, KeyError, struct.error) as e:
                why, notes = str(e), []
            if why:
                fail(f"model.draft_model: {repo}@{commit[:7]}: {why}")
            for n in notes:
                say(f"model.draft_model: {repo}@{commit[:7]}: {n}", "note")
            listing = [f for f in listing if f[0] in wanted]
        if check == "lora":
            which, family = only
            try:
                only = adapters.pick(names, which)
                why = None if args.no_check else adapters.check_gguf(gguf_header(repo, commit, only[0], snap / only[0])[0], family) \
                    if only[0].endswith(".gguf") else adapters.check_config(small_file(repo, commit, only[1], snap))
            except (OSError, ValueError, KeyError, struct.error) as e:
                why = str(e)
            if why:
                fail(f"model.lora: {repo}@{commit[:7]}: {why}")
            listing = [f for f in listing if f[0] in only]
        if check == "gguf":
            try:
                only = gguf_names.pick(names, only)
                kv, tensors = gguf_header(repo, commit, only, snap / only, {p: s for p, s, _ in listing}[only])
            except gguf_names.Several:
                c = gguf_compat(repo, commit, snap, names, {p: s for p, s, _ in listing}, tag, False, repo if rev == "main" else f"{repo}@{rev}")
                fail(f"{repo}@{commit[:7]} has {c['note'].partition(':')[0]}; name the one you want:" + "".join(
                    f"\n  {q['weights']} ({q['bytes'] / 1e9:.1f} GB): " + ("runs" if q["ok"] else f"does not run ({q['why']})") for q in c["quants"]))
            except (OSError, ValueError, KeyError, struct.error) as e:
                fail(f"{repo}@{commit[:7]}: {e}")
            model = ggufmeta.model_type(kv)
            wanted = gguf_names.parts(only)
            other_table = os.environ.get("QWEN4_PLE_TABLE") if model == "qwen4_moe" else None
            if other_table:  # (the n-gram table from another file: the model's second one is not needed)
                wanted = [only]
                add_table(other_table)
            pinned_mtp = mtp and model == "qwen4_moe" and repo == checkpoints.QWEN4_MTP[0]
            wanted += gguf_names.companions(names, only, mmproj=vision,
                                           mtp=not args.no_draft and spec_of(model) != "dflash2" if model == "nemochonk" else mtp and model == "qwen4_moe" and not pinned_mtp)
            if pinned_mtp:  # (unsloth's updated MTP GGUF, whichever commit the model files are at: checkpoints.QWEN4_MTP)
                add((checkpoints.QWEN4_MTP[0], checkpoints.QWEN4_MTP[1], None, checkpoints.QWEN4_MTP[2]))
            add_drafter(model, main)
            missing_names = [p for p in wanted if p not in names]
            if missing_names:
                fail(f"{repo}@{commit[:7]}: {', '.join(missing_names)} not in the repository")
            listing = [f for f in listing if f[0] in wanted]
            if not args.no_check:
                why = check_gguf(kv, tensors)
                if not why and model == "qwen4_moe" and not other_table:
                    table = gguf_names.parts(only)[-1]
                    why = ggufmeta.check_table(tensors if table == only else gguf_header(repo, commit, table, snap / table)[1])
                if why:
                    fail(f"{repo}@{commit[:7]}/{only} cannot be served: {why}")
                gguf_ok = True
        missing = [(p, s, h) for p, s, h in listing if not ((snap / p).is_file() and (snap / p).stat().st_size == s)]
        cache, reuse = sha_cache(base), {}
        for p, s, h in missing:  # (the same bytes already in the repository's folder: a hard link, not a download)
            if h and (src := local_copy(base, s, h, snap / p, cache)):
                reuse[p] = (src, h)
        for p, (src, h) in reuse.items():
            say(f"{repo}@{commit[:7]}/{p}: the same file as {src.relative_to(base).as_posix()}"
                + (" (would link it)" if args.dry_run else ""))
            if not args.dry_run:
                (snap / p).parent.mkdir(parents=True, exist_ok=True)
                how = link_copy(src, snap / p)
                remember_sha(base, cache, snap / p, h)
                say(f"  {p}: {how}")
        missing = [m for m in missing if m[0] not in reuse]
        links = [p for p, _, _ in missing if os.path.lexists(snap / p) and not (snap / p).exists()]
        if links and os.name == "nt":  # (huggingface_hub under WSL: links Windows cannot follow; the files are there)
            fail(f"{repo}@{commit[:7]}: {', '.join(links)} are links Windows cannot read; "
                     "scripts/download_weights.py --fix-links makes them readable without downloading them again")
        if gguf_ok and missing:
            say(f"{repo}@{commit[:7]}/{only}: the server takes it ({ggufmeta.MODEL_NAMES.get(model, model)})", "check", repo=repo, ok=True, model=model)
        elif check == "check" and missing and not args.no_check:
            why = check_remote(repo, commit, listing)
            if why and not why.startswith("skipped"):
                fail(f"{repo}@{commit[:7]} cannot be served: {why}")
            say(f"{repo}@{commit[:7]}: " + (why or "the engine accepts it"), "check", repo=repo, ok=True)
        need = sum(s - ((snap / (p + ".incomplete")).stat().st_size if (snap / (p + ".incomplete")).exists() else 0)
                   for p, s, _ in missing)
        say(f"{repo}@{commit[:7]}: {len(missing)} of {len(listing)} files to download ({need / 1e9:.2f} GB)", "repo", repo=repo,
            commit=commit, main=main, files=[[p, s] for p, s, _ in missing], bytes=need,
            size=sum(s for _, s, _ in listing))
        if args.dry_run:
            planned += need
            # (what a run does without downloading: links, a file whose last byte came before its check, the commit of a name)
            whole = sum(1 for p, s, _ in missing if s == ((snap / (p + ".incomplete")).stat().st_size if (snap / (p + ".incomplete")).exists() else 0))
            ready += len(reuse) + whole + (here is None and rev != commit and not missing and not reuse)
            say(f"{repo}@{commit[:7]}: would download " + (", ".join(p for p, _, _ in missing) or "nothing"), "would")
            continue
        if rev != commit:  # (the branch or tag, for paths.commit_of; another version than the one here: when it is complete)
            for file in dict.fromkeys((ref, base / "refs" / rev)):
                if file == ref and here not in (None, commit):
                    moves.append((file, commit))
                elif file == ref or not file.is_file():
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_text(commit, encoding="utf-8")
        say(f"{repo}@{commit[:7]}: {len(missing)} files to download -> {snap}")
        for p, s, h in missing:
            (snap / p).parent.mkdir(parents=True, exist_ok=True)
            todo.append((repo, commit, p, s, h, snap / p))
            part = snap / (p + ".incomplete")
            total += s - (part.stat().st_size if part.exists() else 0)
    place = paths.HF_HUB.absolute()
    while not place.exists():  # (the first start: the drive it will be on)
        place = place.parent
    free = shutil.disk_usage(place).free
    if args.dry_run:
        say(f"dry run: nothing downloaded ({planned / 1e9:.1f} GB to download, {free / 1e9:.1f} GB free)", "plan",
            bytes=planned, ready=ready, free=free)  # (ready: the files a run puts in place without downloading them)
        return
    if not todo:
        settle()
        say("all checkpoints are present", "done", bytes=0)
        return
    if total > 0 and free < total + (1 << 30):
        fail(f"not enough disk space: {total / 1e9:.1f} GB to download, {free / 1e9:.1f} GB free")
    say(f"downloading {total / 1e9:.1f} GB", "start", bytes=total, free=free)
    progress = Progress(total)
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        futures = [ex.submit(fetch_retrying, *t, progress) for t in todo]
        errors = [f.exception() for f in futures if f.exception()]
    if errors:
        fail("download failed: " + "; ".join(map(str, errors)))
    for repo, commit, p, s, h, dst in todo:  # (local_copy then finds them without reading them again)
        if h:
            base = paths.HF_HUB / f"models--{repo.replace('/', '--')}"
            remember_sha(base, sha_cache(base), dst, h)
    settle()
    say(f"done in {time.time() - progress.t0:.0f} s", "done", bytes=total, seconds=time.time() - progress.t0)


if __name__ == "__main__":
    main()
