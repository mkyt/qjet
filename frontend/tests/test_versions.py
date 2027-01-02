"""The versions (commits) of a checkpoint, an adapter or an n-gram table: which one a name stands for, moving it to a newer one
and back (scripts/download_weights.py), deleting one (downloads.removal). The Hub is a dictionary here."""

import hashlib
import json
import pathlib
import re
import sys
import urllib.error

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("scripts", "frontend", ".", "engine/python")]

import configurator  # noqa: E402
import download_weights as dw  # noqa: E402
from qjet import downloads, ggufmeta, paths  # noqa: E402

REPO = "org/Qwen3.8-27B-GGUF"
OLD, NEW = "a" * 40, "b" * 40
Q4, Q8 = "Qwen3.8-27B-UD-Q4_K_XL.gguf", "Qwen3.8-27B-Q8_0.gguf"


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """hub.commits: {commit: {file: bytes}} of REPO, the newest last; hub(*arguments) runs the script and gives its events."""
    monkeypatch.setattr(paths, "HF_HUB", tmp_path / "hf/hub")
    monkeypatch.setattr(dw, "JSON", False)
    monkeypatch.setattr(dw, "RETRIES", 0)
    for v in ("WEIGHTS", "SPEC", "VISION", "QWEN4_SPEC", "QJET_LORA", "QWEN4_PLE_TABLE"):
        monkeypatch.delenv(v, raising=False)
    commits = {}

    def get(url, headers=None):
        if run.offline:
            raise urllib.error.URLError("offline")
        api = url.removeprefix(f"{dw.HF}/api/models/{REPO}/")
        newest = list(commits)[-1]
        if api.startswith("commits/"):
            return json.dumps([{"id": c, "title": t, "date": "2026-12-28T00:00:00Z"} for c in reversed(commits)
                               for t in ("Update README.md", f"files of {c[0]}")]).encode()
        if api.startswith("revision/"):
            return json.dumps({"sha": newest}).encode()
        files = commits[re.match(r"tree/(\w+)", api)[1]]
        return json.dumps([{"type": "file", "path": p, "size": len(b), "oid": "git", "lfs": {"oid": hashlib.sha256(b).hexdigest()}}
                           for p, b in files.items()]).encode()

    def fetch(repo, commit, path, size, sha, dst, progress):
        if path in run.failing:
            dst.with_name(dst.name + ".incomplete").write_bytes(b"part")
            raise OSError("the line broke")
        dst.write_bytes(commits[commit][path])

    monkeypatch.setattr(dw, "get", get)
    monkeypatch.setattr(dw, "fetch", fetch)
    monkeypatch.setattr(dw, "gguf_header", lambda *a: ({"general.architecture": "qwen35"}, {}))
    monkeypatch.setattr(dw, "check_gguf", lambda *a: None)
    monkeypatch.setattr(ggufmeta, "header", lambda f: ({"general.architecture": "qwen35"}, {}))
    monkeypatch.setattr(ggufmeta, "check", lambda *a: None)

    def run(*args, capsys, weights=f"{REPO}:UD-Q4_K_XL"):
        monkeypatch.setattr(sys, "argv", ["download_weights.py", "--json", "--no-draft", *(["--weights", weights] if weights else []), *args])
        try:
            dw.main()
        except SystemExit as e:
            assert e.code, args
        return [json.loads(x) for x in capsys.readouterr().out.splitlines()]

    run.commits, run.offline, run.failing = commits, False, set()
    return run


def at(tag="UD-Q4_K_XL"):
    return paths.gguf_path(f"{REPO}:{tag}").parent.name


def test_update_and_back(hub, capsys):
    hub.commits[OLD] = {Q4: b"old4", Q8: b"same8", "mmproj-BF16.gguf": b"mm"}
    hub(capsys=capsys)
    hub(capsys=capsys, weights=f"{REPO}:Q8_0")
    assert at() == at("Q8_0") == OLD
    hub.commits[NEW] = {Q4: b"new4!", Q8: b"same8", "mmproj-BF16.gguf": b"mm"}
    assert hub(capsys=capsys)[-1]["bytes"] == 0 and at() == OLD  # (a newer version is not taken by itself)

    v = dw.versions("weights", f"{REPO}:UD-Q4_K_XL")
    assert v["current"] == OLD and v["newest"]["commit"] == NEW and v["changed"] == [Q4] and v["download"] == 5
    assert [x["title"] for x in v["log"]] == ["files of b"]
    v = dw.versions("weights", f"{REPO}:Q8_0")
    assert v["changed"] == [] and v["download"] == 0

    move = ("--version", "weights", f"{REPO}:UD-Q4_K_XL", NEW)
    hub.failing = {Q4}
    assert hub(*move, capsys=capsys)[-1]["event"] == "error" and at() == OLD  # (not before its files are here)
    hub.failing = set()
    assert hub(*move, capsys=capsys)[-1]["event"] == "done"
    assert at() == NEW and at("Q8_0") == OLD  # (only the one updated)
    assert (paths.gguf_path(f"{REPO}:UD-Q4_K_XL")).read_bytes() == b"new4!"
    here = downloads.local_versions(f"{REPO}:UD-Q4_K_XL")
    assert {x["commit"]: x["current"] for x in here["versions"]} == {OLD: False, NEW: True}
    assert set(downloads.downloaded_repos()) == {f"{REPO}:UD-Q4_K_XL", f"{REPO}@{OLD}:UD-Q4_K_XL", f"{REPO}:Q8_0"}

    hub.offline = True  # (back to the one before, without the Hub)
    hub("--version", "weights", f"{REPO}:UD-Q4_K_XL", OLD, capsys=capsys)
    assert at() == OLD
    hub.offline = False
    hub("--update", capsys=capsys)
    assert at() == NEW and at("Q8_0") == OLD


def test_a_file_not_here_yet_comes_from_the_newest(hub, capsys):
    hub.commits[OLD] = {Q4: b"old4", Q8: b"old8", "mmproj-BF16.gguf": b"mm"}
    hub(capsys=capsys)
    hub.commits[NEW] = {Q4: b"new4", Q8: b"new8", "mmproj-BF16.gguf": b"mm"}
    hub(capsys=capsys, weights=f"{REPO}:Q8_0")
    assert at() == OLD and at("Q8_0") == NEW
    # (a cache of an earlier QJet or huggingface_hub: refs/main alone)
    for f in (paths.HF_HUB / f"models--{REPO.replace('/', '--')}/refs/qjet").iterdir():
        f.unlink()
    assert at() == OLD and hub(capsys=capsys)[-1]["bytes"] == 0 and at() == OLD


def test_a_download_that_stopped_goes_on_at_its_version(hub, capsys):
    hub.commits[OLD] = {Q4: b"old4", "mmproj-BF16.gguf": b"mm"}
    hub.failing = {Q4}
    hub(capsys=capsys)
    hub.commits[NEW] = {Q4: b"new4", "mmproj-BF16.gguf": b"mm"}
    hub.failing = set()
    hub(capsys=capsys)
    assert at() == OLD


def test_delete_a_version(hub, capsys):
    base = paths.HF_HUB / f"models--{REPO.replace('/', '--')}"
    hub.commits[OLD] = {Q4: b"old4", Q8: b"old8", "mmproj-BF16.gguf": b"mm"}
    hub(capsys=capsys)
    hub.commits[NEW] = {Q4: b"new4!", Q8: b"new8", "mmproj-BF16.gguf": b"mm"}
    hub("--update", capsys=capsys)
    assert configurator.same_version(f"{REPO}@{NEW}:UD-Q4_K_XL", f"{REPO}:UD-Q4_K_XL")
    assert not configurator.same_version(f"{REPO}@{OLD}:UD-Q4_K_XL", f"{REPO}:UD-Q4_K_XL")
    plan = downloads.remove(f"{REPO}@{OLD}:UD-Q4_K_XL")
    assert plan["bytes"] == 4 and not plan["whole"]  # (its vision tower is a hard link: the bytes stay)
    assert [s.name for s in base.glob("snapshots/*")] == [NEW] and at() == NEW


def test_the_commit_is_named_in_full(hub, capsys):
    hub.commits[OLD] = {Q4: b"x"}
    for bad in (("weights", REPO, "main"), ("models", REPO, OLD), ("weights", f"{REPO}@{OLD}:Q4", OLD)):
        assert "--version" in hub("--version", *bad, capsys=capsys)[-1]["text"]


def test_adapters_and_tables_have_versions_of_their_own(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "HF_HUB", tmp_path)
    refs = {paths.version_ref("o/r", t, k).name for t, k in (("Q8_0", "weights"), ("Q8_0", "table"), ("a/b", "lora"), (None, "lora"))}
    assert refs == {"q8_0", "table--q8_0", "lora--a--b", "main"}
    base = tmp_path / "models--o--r"
    for commit in (OLD, NEW):
        d = base / "snapshots" / commit / "step"
        d.mkdir(parents=True)
        (d / "adapter_model.safetensors").write_bytes(b"12")
        (d / "adapter_config.json").write_bytes(b"3")
    (base / "refs").mkdir()
    (base / "refs/main").write_text(OLD)
    v = configurator.versions_here([{"key": "model.lora", "name": "o/r:step"}, {"key": "model.lora", "name": "/a/path"}], tmp_path.parent)
    assert [(x["name"], x["current"], x["versions"]) for x in v["versions"]] == [("o/r:step", None, [])]  # (another folder; no path)
    v = downloads.local_versions("o/r:step", "lora")
    assert v["current"] == OLD and [x["bytes"] for x in v["versions"]] == [3, 3]
    downloads.remove(f"o/r@{NEW}:step", "lora")
    assert [x["commit"] for x in downloads.local_versions("o/r:step", "lora")["versions"]] == [OLD]
