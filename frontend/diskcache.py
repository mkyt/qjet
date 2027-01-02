"""The prefix cache on disk (engine.cache_disk_gib, QJET_CACHE_DISK_GIB): the engine writes its checkpoints to a file
when it stops, and the next engine with the same weights and settings resumes from them (engine/src/common/disk_cache.h).
Here: which file. Its name is a digest of everything the cached states depend on, so an engine never sees another
one's; the files of the other models and settings share the size limit and go oldest first."""

import hashlib
import os
import pathlib
import re
import time

import config
from qjet import gguf_names, paths

SUFFIX = ".qjc"
# The engines' variables: any of them may change what they compute (or how a state is laid out).
ENGINE_ENV = ("Q27_", "QWEN4_", "GLIMMER_", "NEMOCHONK_", "QJET_LORA", "QJET_ATTN", "VISION")
GiB = 1 << 30


def limit(environ=os.environ):
    """The size limit in GiB; 0: off."""
    try:
        return max(0.0, float(environ.get("QJET_CACHE_DISK_GIB") or 0))
    except ValueError:
        return 0.0


def folder(environ=os.environ):
    """QJET_CACHE_DISK_DIR (a relative one: from the settings file's folder), else prefix-cache/ next to that file."""
    base = config.user_path(environ).absolute().parent
    return base / os.path.expanduser(environ.get("QJET_CACHE_DISK_DIR") or "prefix-cache")


def files_of(path):
    """(name, size, time of the last change) of a weight file, or of the files in a directory (links resolved)."""
    path = pathlib.Path(path)
    files = sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path]
    out = []
    for f in files:
        real = f.resolve()
        st = real.stat()
        out.append((f.name, str(real), st.st_size, st.st_mtime_ns))
    return out


def key(cfg, library, environ=os.environ):
    """The digest of an engine configuration (worker.run) with an engine library."""
    h = hashlib.sha256()

    def add(*x):
        h.update(repr(x).encode() + b"\0")

    library = pathlib.Path(library)  # (with the code the models share, which it loads from its own directory)
    for lib in (library, library.with_name("qjet_common.dll"), library.with_name("libqjet_common.so")):
        if lib == library or lib.exists():
            add("library", hashlib.sha256(lib.read_bytes()).hexdigest())
    add("model", files_of(cfg["model"]))
    for d in (cfg.get("draft") or "").split(","):  # (directories, or a word: the model's own MTP block)
        add("draft", files_of(d) if os.path.exists(d) else d)
    if gguf := paths.gguf_path(cfg["weights"]):  # (cfg["model"] only names it)
        for p in gguf_names.parts(pathlib.Path(gguf).as_posix()):
            add(files_of(p))
    add("kv", cfg["kv_dtype"])
    for k in sorted(k for k in environ if k.startswith(ENGINE_ENV) and environ[k]):
        add(k, environ[k])
        for p in re.split(r"[,;*]", environ[k]):  # (the files a variable names: adapters, a table, a GGUF)
            if os.path.isabs(p) and os.path.exists(p):
                add(files_of(p))
    return h.hexdigest()[:32]


def prune(where, keep, gib):
    """Deletes the oldest files of other models and settings beyond the limit, `keep` counted first."""
    def size(p):
        try:
            return p.stat()
        except OSError:
            return None

    total = st.st_size if (st := size(keep)) else 0
    others = [(st.st_mtime, st.st_size, p) for p in where.glob("*" + SUFFIX) if p != keep and (st := size(p))]
    for _, n, p in sorted(others, reverse=True):
        total += n
        if total > gib * GiB:
            p.unlink(missing_ok=True)
    for p in where.glob(f"*{SUFFIX}.tmp"):  # (an engine killed while it wrote)
        if (st := size(p)) and time.time() - st.st_mtime > 3600:
            p.unlink(missing_ok=True)


class DiskCache:
    """An engine's file."""

    def __init__(self, engine, cfg, library, log):
        self.engine, self.gib, self.log = engine, limit(), log
        self.path = folder() / (key(cfg, library) + SUFFIX)
        prune(self.path.parent, self.path, self.gib)
        self.count = engine.cache_disk(self.path, self.gib)
        log(f"prefix cache on disk: {self.count} checkpoints, up to {self.gib:g} GiB in {self.path.parent}")

    def save(self, seconds):
        """Before the engine stops; an error costs the cache, not the stop."""
        try:
            t0 = time.time()
            self.count = self.engine.cache_disk_save(seconds)
            prune(self.path.parent, self.path, self.gib)
            size = self.path.stat().st_size / GiB if self.path.exists() else 0
            self.log(f"prefix cache on disk: {self.count} checkpoints, {size:.2f} GiB ({time.time() - t0:.1f} s)")
        except Exception as e:  # noqa: BLE001
            self.log(f"prefix cache on disk: not saved: {e}")


def opened(engine, cfg, library, log):
    """The DiskCache of a started engine, or None: off, or its folder cannot be used."""
    if limit() <= 0:
        return None
    try:
        return DiskCache(engine, cfg, library, log)
    except (OSError, RuntimeError) as e:
        log(f"prefix cache on disk: off: {e}")
        return None
