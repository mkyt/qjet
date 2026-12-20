"""Download the checkpoints the server starts with into the Hugging Face cache, with the Python standard library only:
the Windows package runs it before the server (no huggingface_hub, uv or symlinks), and it works on Linux as well.

    python scripts/download_weights.py [--weights gdnfp4|nvidia|quasar|ORG/NAME[@REVISION][:QUANT]] [--no-draft] [--jobs 4]
                                       [--also nvidia|quasar|bf16|ORG/NAME[@REVISION][:QUANT]]...

--weights defaults to $WEIGHTS, else gdnfp4; the draft of SPEC comes too (DSpine, or DFlash2 with SPEC=dflash2) unless --no-draft or SPEC=none. --also adds
more checkpoints (bf16: the BF16 original; scripts/download-weights.sh uses it for --dev, --bf16, --quasar). A weight variant's
revision is pinned (reference/qwen27b/paths.py); a repository's branch or tag (default main) is resolved to its
commit, recorded under refs/ as huggingface_hub does, and stays at that commit when the repository changes (--update
moves it to the newest; a commit already downloaded is never downloaded again). Before downloading a repository, its safetensors headers (a few
hundred KB) go through the engine's own checks (q27_plan, no GPU), so an unsupported checkpoint stops here rather than
after 20 GB; the check needs the engine library (QJET_LIB), and is skipped without it.

A GGUF is named as llama.cpp's -hf names it: ORG/NAME[@REVISION]:QUANT (ORG/NAME alone, for a repository of GGUF files:
Q4_K_M, or its only model file). Before a download its header (a few MB) is checked, and says which model it is:
  - Qwen3.8-27B (llama.cpp's qwen35): one file, the repository's mmproj GGUF (the vision tower; not with VISION=off)
    and the draft of SPEC; block types the engine runs.
  - Qwen4-35B-A3B (qwen4exp): its two files (the second holds the n-gram table, IQ4_NL), the repository's mmproj GGUF
    (not with VISION=off), llama.cpp's MTP GGUF of the repository with QWEN4_SPEC=mtp:D (of unsloth's repository: the
    updated one, paths.QWEN4_MTP, at its own commit), and the DFlash 2 drafter
    (paths.QWEN4_DFLASH2) unless SPEC=none.
Muse Glimmer 1.5 30B (--weights glimmer or its repository): the checkpoint and its DFlash 2 drafter
(paths.GLIMMER_DFLASH2; not with --no-draft).
Either way the tokenizer, the chat template and the end-of-turn tokens come from the GGUF (Qwen's vocabulary).

huggingface_hub under WSL with a 9p mount of a Windows drive leaves links (LX symlinks) that Windows programs cannot
read. --fix-links, on Windows, replaces the links of the model's repositories with hard links to the same
blobs (following a blob that links on to another file in $HF_HOME/hub, such as a store shared by the repositories),
which both systems read as plain files: nothing is copied or downloaded. It prints {"fixed": n, "failed": [paths]}.

The files go to $HF_HOME/hub/models--<org>--<name>/snapshots/<commit>/ (HF_HOME defaults to ~/.cache/huggingface),
where paths.py looks for them. Files already there with the right size are kept; a download resumes from its
.incomplete file (also on network errors, retried), and every LFS file is checked against its SHA-256 before it takes
its final name. HF_TOKEN, if set, is sent (needed for gated repositories).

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
sys.path.insert(0, str(ROOT / "reference"))
sys.path.insert(0, str(ROOT / "frontend"))

import config  # noqa: E402

if __name__ == "__main__":  # (the weights and the draft of the chosen profile, and its HF_HOME)
    try:
        config.apply_environ()
    except config.ConfigError as e:
        sys.exit(f"settings: {e}")

from qwen27b import ggufmeta, paths  # noqa: E402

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
VARIANT_PINS = {"gdnfp4": [paths.GDNFP4], "nvidia": [paths.TARGET], "quasar": [paths.QUASAR, paths.TARGET]}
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
    """The files of a revision: [(path, size, sha256 or None)]."""
    tree = json.loads(get(f"{HF}/api/models/{repo}/tree/{rev}?recursive=true"))
    return [(t["path"], t["size"], t.get("lfs", {}).get("oid")) for t in tree if t["type"] == "file"]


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
    sys.path.insert(0, str(ROOT / "engine/python"))
    try:
        import q27lib
        q27lib.lib()
    except (ImportError, OSError) as e:
        return f"skipped: no engine library ({e})"
    shards = sorted(p for p in names if p.endswith(".safetensors"))
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for f in ("config.json", "generation_config.json", "model.safetensors.index.json"):
            if f in names:
                (d / f).write_bytes(get(base + f))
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


def gguf_header(repo, rev, path, local):
    """(metadata, tensors) of a GGUF file: the downloaded one, else from the repository."""
    if local.is_file():
        try:
            return ggufmeta.header(local)
        except (ValueError, KeyError, struct.error):
            pass  # (a partial file)
    return remote_header(repo, rev, path)


def check_gguf(kv, tensors):
    """None if the server runs a GGUF file with this header (the model, block types, a Qwen vocabulary and chat
    template), else why not."""
    return ggufmeta.check(kv, tensors) or ggufmeta.vocabulary_problem(kv)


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
        if not any(w in base.name.lower() for w in paths.MODEL_WORDS):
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=os.environ.get("WEIGHTS") or "gdnfp4",
                    help="a weight variant (gdnfp4, nvidia, quasar), a Hugging Face repository ORG/NAME[@REVISION], or a GGUF "
                         "file of one as llama.cpp names it: ORG/NAME[@REVISION]:QUANT")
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
    ap.add_argument("--json", action="store_true", help="one JSON object per line: events repo, plan, start, progress, "
                    "retry, note, done, error (the configurator)")
    args = ap.parse_args()
    global JSON
    JSON = args.json

    if args.fix_links:
        print(json.dumps(fix_links()))
        return
    if args.list:
        import configurator
        print(json.dumps(configurator.scan(paths.HF_HUB.parent), indent=1))
        return
    if args.remove:
        try:
            done = (paths.removal if args.dry_run else paths.remove)(args.remove)
        except (OSError, ValueError) as e:
            fail(f"--remove {args.remove}: {e}")
        say(f"{args.remove}: {'would delete' if args.dry_run else 'deleted'} {done['bytes'] / 1e9:.2f} GB "
            f"({'the repository ' + done['repo'] if done['whole'] else ', '.join(done['paths'])})", "removed", **done)
        return

    pins = []
    draft27 = (*paths.DRAFTS.get(os.environ.get("SPEC") or "dspine", paths.DSPINE), None, None)
    vision = os.environ.get("VISION") != "off"
    mtp = (os.environ.get("QWEN4_SPEC") or "").startswith("mtp")

    def add(*new):
        pins.extend(p for p in new if p not in pins)

    def needs(model, main):
        """The checkpoints a GGUF of `model` (ggufmeta.ARCHS) is served with, besides its own files."""
        if model == "qwen4_moe":
            if main and not args.no_draft:
                add((*paths.QWEN4_DFLASH2, None, None))
        elif main and not args.no_draft:
            add(draft27)

    for opt, w in [("--weights", args.weights)] + [("--also", a) for a in args.also]:
        spec = ggufmeta.parse(w)
        main = opt == "--weights"
        if w == "glimmer" or (paths.hf_repo(w) or ("",))[0] == paths.GLIMMER[0]:
            # Muse Glimmer 1.5 30B: the tested revision unless one is named, and its DFlash 2 drafter (not Qwen's)
            rev = (paths.hf_repo(w) or (None, None))[1] if w != "glimmer" else None
            add((paths.GLIMMER[0], rev or paths.GLIMMER[1], "check-main" if main else "check", None))
            if main and not args.no_draft:
                add((*paths.GLIMMER_DFLASH2, None, None))
        elif w in VARIANT_PINS or w == "bf16":
            add(*[(pin[0], pin[1], None, pin[2] if len(pin) > 2 else None) for pin in VARIANT_PINS.get(w, [paths.BF16])])
            if main and not args.no_draft:
                add(draft27)
        elif spec and spec[0] == "repo":  # (a GGUF: its header says what else, needs())
            add((spec[1], spec[2] or "main", "gguf-main" if main else "gguf", spec[3]))
        elif spec:  # (a local .gguf file)
            if not spec[1].is_file():
                fail(f"{opt}: {w}: no such file")
            try:
                needs(ggufmeta.model_type(ggufmeta.header(spec[1])[0]), main)
            except (OSError, ValueError, KeyError) as e:
                fail(f"{opt}: {w}: {e}")
        elif repo := paths.hf_repo(w):
            add((repo[0], repo[1] or "main", "check-main" if main else "check", None))
        else:
            fail(f"{opt}: a weight variant ({', '.join(VARIANT_PINS)}), ORG/NAME[@REVISION] or ORG/NAME[@REVISION]:QUANT, "
                     f"not {w!r}")

    todo, total, planned = [], 0, 0
    for repo, rev, check, only in pins:  # (needs() adds to pins while this runs)
        main = bool(check) and check.endswith("-main")
        check = check and check.removesuffix("-main")
        base = paths.HF_HUB / f"models--{repo.replace('/', '--')}"
        ref = base / "refs" / rev
        try:
            if ref.is_file() and not args.update and (base / "snapshots" / ref.read_text(encoding="utf-8").strip()).is_dir():
                commit = ref.read_text(encoding="utf-8").strip()  # (the commit downloaded before: --update moves it)
            else:
                commit = commit_of(repo, rev)
            listing = [f for f in files_of(repo, commit) if only is None or check == "gguf" or f[0] == only]
        except OSError as e:  # (offline: a snapshot already here is used as it is)
            try:
                snap = paths.repo_snapshot(repo, rev)
            except FileNotFoundError:
                fail(f"{repo}: cannot reach {HF} ({e})")
            say(f"{repo}: cannot reach {HF} ({e}); using {snap}", "offline", repo=repo)
            continue
        names = [p for p, _, _ in listing]
        snap = base / "snapshots" / commit
        if check == "check" and "config.json" not in names and ggufmeta.model_files(names):
            check = "gguf"  # (ORG/NAME of a repository of GGUF files: llama.cpp's default file)
        elif check == "check" and main and not args.no_draft and repo != paths.GLIMMER[0]:
            add(draft27)
        gguf_ok = False
        if check == "gguf":
            try:
                only = ggufmeta.pick(names, only)
                kv, tensors = gguf_header(repo, commit, only, snap / only)
            except (OSError, ValueError, KeyError, struct.error) as e:
                fail(f"{repo}@{commit[:7]}: {e}")
            model = ggufmeta.model_type(kv)
            wanted = ggufmeta.parts(only)
            pinned_mtp = mtp and model == "qwen4_moe" and repo == paths.QWEN4_MTP[0]
            wanted += ggufmeta.companions(names, only, mmproj=vision, mtp=mtp and model == "qwen4_moe" and not pinned_mtp)
            if pinned_mtp:  # (unsloth's updated MTP GGUF, whichever commit the model files are at: paths.QWEN4_MTP)
                add((paths.QWEN4_MTP[0], paths.QWEN4_MTP[1], None, paths.QWEN4_MTP[2]))
            needs(model, main)
            missing_names = [p for p in wanted if p not in names]
            if missing_names:
                fail(f"{repo}@{commit[:7]}: {', '.join(missing_names)} not in the repository")
            listing = [f for f in listing if f[0] in wanted]
            if not args.no_check:
                why = check_gguf(kv, tensors)
                if not why and model == "qwen4_moe":
                    table = wanted[1]
                    why = ggufmeta.check_table(gguf_header(repo, commit, table, snap / table)[1])
                if why:
                    fail(f"{repo}@{commit[:7]}/{only} cannot be served: {why}")
                gguf_ok = True
        missing = [(p, s, h) for p, s, h in listing if not ((snap / p).is_file() and (snap / p).stat().st_size == s)]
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
            say(f"{repo}@{commit[:7]}: would download " + (", ".join(p for p, _, _ in missing) or "nothing"), "would")
            continue
        if rev != commit:  # (the branch or tag, for paths.repo_snapshot)
            (base / "refs").mkdir(parents=True, exist_ok=True)
            (base / "refs" / rev).write_text(commit, encoding="utf-8")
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
            bytes=planned, free=free)
        return
    if not todo:
        say("all checkpoints are present", "done", bytes=0)
        return
    if free < total + (1 << 30):
        fail(f"not enough disk space: {total / 1e9:.1f} GB to download, {free / 1e9:.1f} GB free")
    say(f"downloading {total / 1e9:.1f} GB", "start", bytes=total, free=free)
    progress = Progress(total)
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        futures = [ex.submit(fetch_retrying, *t, progress) for t in todo]
        errors = [f.exception() for f in futures if f.exception()]
    if errors:
        fail("download failed: " + "; ".join(map(str, errors)))
    say(f"done in {time.time() - progress.t0:.0f} s", "done", bytes=total, seconds=time.time() - progress.t0)


if __name__ == "__main__":
    main()
