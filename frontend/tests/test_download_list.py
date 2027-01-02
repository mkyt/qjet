"""What the configurator shows for a folder: downloads.unreadable_repos, download_weights.py --fix-links."""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

import download_weights as dw  # noqa: E402
from qjet import downloads, paths  # noqa: E402


def test_local_copy_finds_the_same_bytes_once(tmp_path, monkeypatch):
    """The n-gram table of a second quantization: a hard link to the first's (its SHA-256 computed once, cached)."""
    import hashlib

    base = tmp_path / "models--a--b"
    snap = base / "snapshots" / "c"
    (snap / "Q4").mkdir(parents=True)
    data = b"table" * 100
    sha = hashlib.sha256(data).hexdigest()
    (snap / "Q4" / "t2.gguf").write_bytes(data)
    (snap / "Q4" / "other.gguf").write_bytes(b"x" * len(data))  # (the same size, other bytes)
    dst = snap / "Q5" / "t2.gguf"
    dst.parent.mkdir()
    (dst.parent / "t2.gguf.incomplete").write_bytes(b"tab")
    monkeypatch.setattr(dw, "say", lambda *a, **k: None)
    cache = dw.sha_cache(base)
    assert dw.local_copy(base, len(data), sha, dst, cache) == snap / "Q4" / "t2.gguf"
    assert dw.local_copy(base, len(data) + 1, sha, dst, cache) is None
    assert dw.sha_cache(base)["snapshots/c/Q4/t2.gguf"][2] == sha  # (kept: not hashed again)
    assert dw.link_copy(snap / "Q4" / "t2.gguf", dst) == "linked"
    assert dst.read_bytes() == data and dst.stat().st_ino == (snap / "Q4" / "t2.gguf").stat().st_ino
    assert not (dst.parent / "t2.gguf.incomplete").exists()
    (base / "blobs").mkdir()
    (base / "blobs" / sha).write_bytes(data)  # (huggingface_hub's blobs are named by their SHA-256)
    assert dw.local_copy(base, len(data), sha, dst, {}) == base / "blobs" / sha


def test_link_to_blob_keeps_the_content_and_stays_in_the_repository(tmp_path):
    base = tmp_path / "models--a--b"
    (base / "blobs").mkdir(parents=True)
    (base / "snapshots" / "c").mkdir(parents=True)
    (base / "blobs" / "x").write_text("data")
    (tmp_path / "outside").write_text("no")
    path = base / "snapshots" / "c" / "f"
    path.write_text("")  # (what stands for the LX symlink: Linux has none)
    dw.link_to_blob(path, "../../blobs/x", base)
    assert path.read_text() == "data" and path.stat().st_ino == (base / "blobs" / "x").stat().st_ino and not path.is_symlink()
    for target in ("../../../../outside", "../../blobs/missing"):
        with pytest.raises(OSError):
            dw.link_to_blob(path, target, base)
    assert path.read_text() == "data"


def test_link_to_blob_follows_a_blob_that_links_on_to_a_shared_store(tmp_path):
    hub = tmp_path / "hub"
    base = hub / "models--a--b"
    (base / "snapshots" / "c").mkdir(parents=True)
    (base / "blobs").mkdir()
    (hub / "blobs" / "1d").mkdir(parents=True)
    (hub / "blobs" / "1d" / "x").write_text("data")
    (base / "blobs" / "x").symlink_to("../../blobs/1d/x")  # (the repository's blob: a link into the shared store)
    path = base / "snapshots" / "c" / "f"
    path.write_text("")
    dw.link_to_blob(path, "../../blobs/x", hub)
    assert path.read_text() == "data" and path.stat().st_ino == (hub / "blobs" / "1d" / "x").stat().st_ino
    (tmp_path / "outside").write_text("no")
    (base / "blobs" / "out").symlink_to(tmp_path / "outside")
    (base / "blobs" / "loop1").symlink_to("loop2")
    (base / "blobs" / "loop2").symlink_to("loop1")
    for target in ("../../blobs/out", "../../blobs/loop1"):
        with pytest.raises(OSError):
            dw.link_to_blob(path, target, hub)
    assert path.read_text() == "data"


def test_unreadable_repos_names_the_links_that_cannot_be_followed(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "HF_HUB", tmp_path)
    for repo, name in (("models--a--Qwen3.8-27B-Fine", "file"), ("models--a--Qwen3.8-27B-Linked", "link"), ("models--a--Other", "link")):
        snap = tmp_path / repo / "snapshots" / "c"
        snap.mkdir(parents=True)
        if name == "file":
            (snap / "config.json").write_text("{}")
        else:
            (snap / "config.json").symlink_to(tmp_path / "gone")
    assert downloads.unreadable_repos() == ["a/Qwen3.8-27B-Linked"]
