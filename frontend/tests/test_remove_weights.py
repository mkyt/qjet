"""Removing a checkpoint from the models folder: downloads.removal / downloads.remove, the configurator's /api/remove."""

import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import configurator  # noqa: E402
from qjet import checkpoints, downloads, paths  # noqa: E402

GGUF_REPO = "someone/Qwen3.8-27B-GGUF"
COMMIT = "a" * 40


def repo(hub, name, files, commit=COMMIT, links=True):
    """A repository in a Hugging Face cache: blobs, refs/main, a snapshot of links (or hard links) to the blobs."""
    base = hub / f"models--{name.replace('/', '--')}"
    snap = base / "snapshots" / commit
    snap.mkdir(parents=True)
    (base / "blobs").mkdir()
    (base / "refs").mkdir()
    (base / "refs" / "main").write_text(commit)
    for i, (path, size) in enumerate(files.items()):
        blob = base / "blobs" / f"blob{i}"
        blob.write_bytes(b"x" * size)
        (snap / path).parent.mkdir(parents=True, exist_ok=True)
        if links:
            (snap / path).symlink_to(os.path.relpath(blob, (snap / path).parent))
        else:
            os.link(blob, snap / path)
    return base


@pytest.fixture
def hub(tmp_path, monkeypatch):
    hub = tmp_path / "hf" / "hub"
    hub.mkdir(parents=True)
    monkeypatch.setattr(paths, "HF_HUB", hub)
    return hub


@pytest.mark.parametrize("links", [True, False])
def test_one_quantization_of_several(hub, links):
    base = repo(hub, GGUF_REPO, {"Qwen3.8-27B-UD-Q4_K_XL.gguf": 100, "Qwen3.8-27B-Q8_0.gguf": 200,
                                 "mmproj-F16.gguf": 10}, links=links)
    plan = downloads.removal(f"{GGUF_REPO}:UD-Q4_K_XL")
    assert not plan["whole"] and plan["bytes"] == 100 and plan["repo"] == GGUF_REPO
    downloads.remove(f"{GGUF_REPO}:UD-Q4_K_XL")
    left = sorted(p.name for p in (base / "snapshots" / COMMIT).iterdir())
    assert left == ["Qwen3.8-27B-Q8_0.gguf", "mmproj-F16.gguf"]
    assert sum(b.stat().st_size for b in (base / "blobs").iterdir()) == 210  # (its blob went too)
    # (the last quantization: the whole repository, with its vision projector)
    plan = downloads.removal(f"{GGUF_REPO}:Q8_0")
    assert plan["whole"] and plan["bytes"] == 210 + 40  # (and refs/main)
    downloads.remove(f"{GGUF_REPO}:Q8_0")
    assert not base.exists()


def test_split_file_goes_whole(hub):
    repo(hub, GGUF_REPO, {"Q8_0/Qwen3.8-27B-Q8_0-00001-of-00002.gguf": 50, "Q8_0/Qwen3.8-27B-Q8_0-00002-of-00002.gguf": 60,
                          "Qwen3.8-27B-UD-Q4_K_XL.gguf": 100})
    plan = downloads.removal(f"{GGUF_REPO}:Q8_0")
    assert not plan["whole"] and plan["bytes"] == 110


def test_a_table_shared_with_another_quantization_frees_nothing(hub):
    """download_weights.py hard-links the second quantization's n-gram table to the first's (the same bytes)."""
    q4 = "Q4/Qwen4-35B-A3B-Q4-0000{}-of-00002.gguf"
    q5 = "Q5/Qwen4-35B-A3B-Q5-0000{}-of-00002.gguf"
    base = repo(hub, GGUF_REPO, {q4.format(1): 100, q4.format(2): 70, q5.format(1): 120}, links=False)
    snap = base / "snapshots" / COMMIT
    os.link(snap / q4.format(2), snap / q5.format(2))
    plan = downloads.removal(f"{GGUF_REPO}:Q5")
    assert not plan["whole"] and plan["bytes"] == 120
    downloads.remove(f"{GGUF_REPO}:Q5")
    assert (snap / q4.format(2)).stat().st_size == 70 and not (snap / "Q5").exists() or not any((snap / "Q5").iterdir())
    assert downloads.removal(f"{GGUF_REPO}:Q4")["whole"]


def test_a_repository_and_a_variant(hub):
    other = repo(hub, "someone/Qwen3.8-27B-NVFP4", {"config.json": 5, "model.safetensors": 300})
    assert downloads.removal("someone/Qwen3.8-27B-NVFP4") == {"repo": "someone/Qwen3.8-27B-NVFP4", "paths": [str(other)],
                                                          "bytes": 305 + 40, "whole": True}
    repo(hub, checkpoints.GDNFP4[0], {"config.json": 5}, commit=checkpoints.GDNFP4[1])
    assert downloads.removal("gdnfp4")["repo"] == checkpoints.GDNFP4[0]
    with pytest.raises(FileNotFoundError):
        downloads.removal("nvidia")
    with pytest.raises(ValueError):
        downloads.removal("/somewhere/model.gguf")


def test_the_preset_in_use_is_refused(hub, tmp_path):
    repo(hub, GGUF_REPO, {"Qwen3.8-27B-UD-Q4_K_XL.gguf": 100})
    path = tmp_path / "qjet.toml"
    weights = f"{GGUF_REPO}:UD-Q4_K_XL"
    configurator.save(path, {"profile": "qwen3.8-27b-nvfp4", "values": {"model.weights": weights}, "save_as": "mine",
                             "server": {"hf_home": str(hub.parent)}})
    cfg = config.Config(environ={}, path=path)
    out = configurator.remove_checkpoint(cfg, weights, hub.parent, dry=False)
    assert "preset in use" in out["error"] and out["presets"] == ["mine"]
    assert (hub / f"models--{GGUF_REPO.replace('/', '--')}").is_dir()
    # (another folder than the server's: allowed)
    other = tmp_path / "other"
    repo(other / "hub", GGUF_REPO, {"Qwen3.8-27B-UD-Q4_K_XL.gguf": 100})
    out = configurator.remove_checkpoint(cfg, weights, other, dry=False)
    assert out["whole"] and out["presets"] == ["mine"] and not (other / "hub" / f"models--{GGUF_REPO.replace('/', '--')}").exists()


@pytest.fixture
def refuses_read_only(monkeypatch):
    """Deleting a read-only file fails, as on Windows."""
    unlink = os.unlink

    def refusing(path, *, dir_fd=None):
        if not os.stat(path, dir_fd=dir_fd, follow_symlinks=False).st_mode & 0o200:
            raise PermissionError(13, "Access is denied", str(path))
        unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", refusing)


def test_read_only_files(hub, refuses_read_only):
    """huggingface_hub makes its files read-only."""
    base = repo(hub, GGUF_REPO, {"Qwen3.8-27B-UD-Q4_K_XL.gguf": 100, "Qwen3.8-27B-Q8_0.gguf": 200}, links=False)
    for f in base.glob("blobs/*"):
        f.chmod(0o444)
    downloads.remove(f"{GGUF_REPO}:UD-Q4_K_XL")
    assert [p.name for p in (base / "snapshots" / COMMIT).iterdir()] == ["Qwen3.8-27B-Q8_0.gguf"]
    downloads.remove(f"{GGUF_REPO}:Q8_0")  # (the whole folder)
    assert not base.exists()


def test_a_file_that_cannot_be_deleted_stays_read_only(tmp_path, monkeypatch):
    f = tmp_path / "f"
    f.write_bytes(b"x")
    f.chmod(0o444)

    def in_use(path, **_):
        raise PermissionError(13, "in use", str(path))

    monkeypatch.setattr(os, "unlink", in_use)
    with pytest.raises(PermissionError, match="in use"):
        downloads._delete(f)
    assert f.stat().st_mode & 0o777 == 0o444


def share(hub, base, blob, digit, refs=None):
    """Moves a repository's blob into the store the repositories share, as huggingface_hub 2 lays it out."""
    f = hub / "blobs" / (digit * 2) / (digit * 64)
    f.parent.mkdir(parents=True, exist_ok=True)
    (hub / "blobs" / ".huggingface-shared-blobs").write_text("1\n")
    os.replace(base / "blobs" / blob, f)
    (base / "blobs" / blob).symlink_to(os.path.relpath(f, base / "blobs"))
    f.with_name(f.name + ".refs").write_text("".join(f"{r}\n" for r in refs or [f"{base.name}/blobs/{blob}"]))
    return f


@pytest.mark.parametrize("links", [True, False])
def test_the_store_shared_by_repositories(hub, links):
    base = repo(hub, GGUF_REPO, {"Qwen3.8-27B-Q4.gguf": 100, "Qwen3.8-27B-Q5.gguf": 200, "Qwen3.8-27B-Q8_0.gguf": 400}, links=links)
    other = repo(hub, "other/repo", {"model.safetensors": 1})
    (other / "blobs" / "same").symlink_to("../../blobs/bb/" + "b" * 64)
    q4, q8 = share(hub, base, "blob0", "a"), share(hub, base, "blob2", "c")
    q5 = share(hub, base, "blob1", "b", [f"{base.name}/blobs/blob1", f"{other.name}/blobs/same"])
    assert downloads.removal(f"{GGUF_REPO}:Q4")["bytes"] == 100
    downloads.remove(f"{GGUF_REPO}:Q4")
    assert not q4.exists() and not q4.with_name(q4.name + ".refs").exists() and not os.path.lexists(base / "blobs" / "blob0")
    assert downloads.removal(f"{GGUF_REPO}:Q5")["bytes"] == 0  # (another repository has it)
    downloads.remove(f"{GGUF_REPO}:Q5")
    assert (other / "blobs" / "same").stat().st_size == 200 == q5.stat().st_size
    q8.with_name(q8.name + ".refs").rename(hub / "list")
    assert downloads.removal(f"{GGUF_REPO}:Q8_0")["paths"] == [str(base)]  # (no list: it may be in use)
    (hub / "list").rename(q8.with_name(q8.name + ".refs"))
    plan = downloads.remove(f"{GGUF_REPO}:Q8_0")
    assert plan["whole"] and plan["bytes"] >= 400 and not base.exists() and not q8.exists() and q5.exists()


def test_a_hard_link_outside_the_folder_frees_nothing(hub, tmp_path):
    base = repo(hub, GGUF_REPO, {"Qwen3.8-27B-Q4.gguf": 100, "Qwen3.8-27B-Q8_0.gguf": 200}, links=False)
    os.link(base / "blobs" / "blob0", tmp_path / "copy.gguf")
    assert downloads.removal(f"{GGUF_REPO}:Q4")["bytes"] == 0


def test_deleting_the_table_of_the_nvfp4_release_says_so(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    name, part = checkpoints.QWEN4[0], "{0}/Qwen4-35B-A3B-{0}-0000{1}-of-00002.gguf"
    repo(hub, name, {part.format(q, i): 10 for q in ("UD-Q4_K_XL", "UD-Q2_K_XL") for i in (1, 2)})
    cfg = config.Config(environ={}, path=tmp_path / "none.toml")
    note = lambda q: configurator.remove_checkpoint(cfg, f"{name}:{q}", hub.parent).get("note", "")  # noqa: E731
    assert not note("UD-Q4_K_XL")  # (the release is not here)
    repo(hub, checkpoints.QWEN4_NVFP4[0], {"config.json": 1})
    assert "n-gram table" in note("UD-Q4_K_XL") and not note("UD-Q2_K_XL")
