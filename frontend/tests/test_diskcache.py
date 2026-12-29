"""The prefix cache on disk (diskcache.py): which file an engine gets, and the size limit. No GPU."""

import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import diskcache  # noqa: E402


@pytest.fixture
def setup(tmp_path, monkeypatch):
    for k in list(os.environ):
        if k.startswith(diskcache.ENGINE_ENV):
            monkeypatch.delenv(k)
    monkeypatch.setenv("QJET_CONFIG", str(tmp_path / "config/qjet.toml"))
    monkeypatch.delenv("QJET_CACHE_DISK_DIR", raising=False)
    monkeypatch.setenv("QJET_CACHE_DISK_GIB", "4")
    model, blobs = tmp_path / "model", tmp_path / "blobs"
    model.mkdir()
    blobs.mkdir()
    (blobs / "a").write_bytes(b"weights")
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").symlink_to(blobs / "a")
    lib = tmp_path / "libq27.so"
    lib.write_bytes(b"library")
    return {"model": str(model), "draft": None, "kv_dtype": "fp8", "weights": str(model)}, lib, tmp_path


def test_the_key_follows_what_the_states_depend_on(setup, monkeypatch):
    cfg, lib, tmp = setup
    keys = [diskcache.key(cfg, lib)]
    assert diskcache.key(dict(cfg, max_seqs=3, eos=[1]), lib) == keys[0]

    def changed():
        keys.append(diskcache.key(cfg, lib))
        assert len(set(keys)) == len(keys)

    monkeypatch.setenv("QJET_DEVICE_FREE_BYTES", "1")  # (another at every start)
    assert diskcache.key(cfg, lib) == keys[0]
    cfg["kv_dtype"] = "nvfp4"
    changed()
    cfg["draft"] = str(tmp / "blobs")
    changed()
    cfg["draft"] = f"{tmp / 'blobs'},{tmp / 'model'}"
    changed()
    cfg["draft"] = "mtp"
    changed()
    lib.write_bytes(b"a newer library")
    changed()
    common = lib.with_name("libqjet_common.so")
    common.write_bytes(b"the kernels")
    changed()
    common.write_bytes(b"newer kernels")
    changed()
    (tmp / "blobs/b").write_bytes(b"other weights")
    (tmp / "model/model.safetensors").unlink()
    (tmp / "model/model.safetensors").symlink_to(tmp / "blobs/b")
    changed()
    monkeypatch.setenv("QWEN4_SPEC", "mtp:5")
    changed()
    adapter = tmp / "adapter.gguf"
    adapter.write_bytes(b"1")
    monkeypatch.setenv("QJET_LORA", f"{adapter}*0.5")
    changed()
    adapter.write_bytes(b"22")
    changed()


def test_where_the_files_are(setup, monkeypatch):
    tmp = setup[2]
    assert diskcache.folder() == tmp / "config/prefix-cache"
    monkeypatch.setenv("QJET_CACHE_DISK_DIR", "elsewhere")
    assert diskcache.folder() == tmp / "config/elsewhere"
    monkeypatch.setenv("QJET_CACHE_DISK_DIR", str(tmp / "abs"))
    assert diskcache.folder() == tmp / "abs"


def test_old_files_of_others_go_beyond_the_limit(tmp_path):
    def file(name, age, mib):
        p = tmp_path / name
        with open(p, "wb") as f:
            f.truncate(mib << 20)
        os.utime(p, (1e9 - age, 1e9 - age))
        return p

    keep, a, b, c = file("k.qjc", 99, 400), file("a.qjc", 1, 300), file("b.qjc", 2, 300), file("c.qjc", 3, 100)
    other, tmp = file("notes.txt", 5, 900), file("x.qjc.tmp", 5, 1)
    diskcache.prune(tmp_path, keep, 0.75)
    assert keep.exists() and a.exists() and other.exists()
    assert not b.exists() and not c.exists() and not tmp.exists()


class Engine:
    def __init__(self):
        self.calls = []

    def cache_disk(self, path, gib):
        self.calls.append(("open", path, gib))
        return 2

    def cache_disk_save(self, seconds):
        self.calls.append(("save", seconds))
        raise RuntimeError("no room")


def test_an_engine_opens_its_file_and_an_error_does_not_stop_the_stop(setup, monkeypatch):
    cfg, lib, tmp = setup
    log, e = [], Engine()
    d = diskcache.opened(e, cfg, lib, log.append)
    assert e.calls == [("open", tmp / "config/prefix-cache" / (diskcache.key(cfg, lib) + ".qjc"), 4.0)] and d.count == 2
    d.save(5)
    assert e.calls[-1] == ("save", 5) and "no room" in log[-1]
    for off in ("0", "", "x"):
        monkeypatch.setenv("QJET_CACHE_DISK_GIB", off)
        assert diskcache.opened(e, cfg, lib, log.append) is None
    monkeypatch.setenv("QJET_CACHE_DISK_GIB", "1")
    assert diskcache.opened(e, dict(cfg, model=str(tmp / "gone")), lib, log.append) is None
    assert len(e.calls) == 2
