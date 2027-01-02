"""scripts/download_weights.py for every model: the drafter that is downloaded with a checkpoint, and the engine library
that checks it, are its own model's (the Hub is a dictionary here)."""

import json
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("scripts", "frontend", ".", "engine/python")]

import download_weights as dw  # noqa: E402
from qjet import checkpoints, paths  # noqa: E402

FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
         "model.safetensors")


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """repos: {repository: its model_type}, on a Hub with nothing downloaded; calls the script with arguments and gives
    the repositories it would download, or its error."""
    repos = {checkpoints.GLIMMER[0]: "muse_glimmer", checkpoints.GDNFP4[0]: "qwen3_5"}
    monkeypatch.setattr(paths, "HF_HUB", tmp_path / "hub")
    monkeypatch.setattr(dw, "JSON", False)
    monkeypatch.setattr(dw, "commit_of", lambda repo, rev: "c" * 40)
    monkeypatch.setattr(dw, "files_of", lambda repo, rev: [(f, 10, None) for f in FILES])
    for v in ("WEIGHTS", "SPEC", "VISION", "QWEN4_SPEC"):
        monkeypatch.delenv(v, raising=False)

    def get(url, headers=None):
        repo, name = re.fullmatch(rf"{dw.HF}/(.+?/.+?)/resolve/[^/]+/(.+)", url).groups()
        if name.endswith(".safetensors"):
            return (2).to_bytes(8, "little") if headers["Range"] == "bytes=0-7" else b"{}"
        return json.dumps({"model_type": repos.get(repo, "qwen3_5")}).encode()

    monkeypatch.setattr(dw, "get", get)

    def run(*args, capsys):
        monkeypatch.setattr(sys, "argv", ["download_weights.py", "--json", "--dry-run", *args])
        code = 0
        try:
            dw.main()
        except SystemExit as e:
            code = e.code
        lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
        return [x["repo"] for x in lines if x["event"] == "repo"] if not code else lines[-1]["text"]

    run.repos = repos
    return run


def test_the_drafter_is_the_models(hub, monkeypatch, capsys):
    hub.repos.update({"org/glimmer-tune": "muse_glimmer", "org/qwen-tune": "qwen3_5"})
    for weights, drafter in (("gdnfp4", checkpoints.DSPINE), ("org/qwen-tune", checkpoints.DSPINE), ("glimmer", checkpoints.GLIMMER_DFLASH2),
                             (checkpoints.GLIMMER[0], checkpoints.GLIMMER_DFLASH2), ("org/glimmer-tune", checkpoints.GLIMMER_DFLASH2),
                             ("nemochonk", checkpoints.NEMOCHONK_DFLASH2)):
        got = hub("--no-check", "--weights", weights, capsys=capsys)
        assert got[1:] == [drafter[0]], (weights, got)
        assert len(hub("--no-check", "--no-draft", "--weights", weights, capsys=capsys)) == 1, weights
    monkeypatch.setenv("SPEC", "mtp")  # (the MTP block is in the release)
    assert len(hub("--no-check", "--weights", "nemochonk", capsys=capsys)) == 1
    monkeypatch.setenv("SPEC", "dflash2")
    assert hub("--no-check", "--weights", "gdnfp4", capsys=capsys)[1:] == [checkpoints.DFLASH2[0]]
    assert hub("--no-check", "--weights", "gdnfp4", "--also", "glimmer", capsys=capsys)[1:] == [checkpoints.DFLASH2[0], checkpoints.GLIMMER[0]]


def test_the_library_that_checks_is_the_models(hub, monkeypatch, capsys):
    q27lib = pytest.importorskip("q27lib")
    planned = []

    class Plan:
        def __init__(self, path, *a, **kw):
            planned.append(pathlib.Path(q27lib.LIB_PATH).name)

        def close(self):
            pass

    monkeypatch.setattr(q27lib, "LIB_PATH", None)
    monkeypatch.setattr(q27lib, "lib", lambda d=None: setattr(q27lib, "LIB_PATH", q27lib.library_path(d)))
    monkeypatch.setattr(q27lib.Engine, "plan", Plan)
    monkeypatch.delenv("QJET_LIB", raising=False)
    monkeypatch.delenv("Q27_LIB", raising=False)
    assert hub("--weights", "glimmer", capsys=capsys) == [checkpoints.GLIMMER[0], checkpoints.GLIMMER_DFLASH2[0]]
    assert len(planned) == 1 and "glimmer" in planned[0]
    # (a second model in the same run: its library cannot be loaded too, which says nothing about the checkpoint)
    hub.repos["org/qwen-tune"] = "qwen3_5"
    assert "org/qwen-tune" in hub("--weights", "glimmer", "--also", "org/qwen-tune", capsys=capsys)
    # (models without a planner in their library, or without a library)
    hub.repos.update({"org/qwen4": "qwen4_moe", "org/other": "llama"})
    q27lib.LIB_PATH = None
    assert "not a format the server reads Qwen4-35B-A3B from" in hub("--weights", "org/qwen4", capsys=capsys)
    assert "model_type 'llama'" in hub("--weights", "org/other", capsys=capsys)


def test_files_that_need_no_download(hub, monkeypatch, capsys):
    """What a run does without downloading is counted by the dry run (the configurator's button), and then done: a link to
    the same file of another version, a download stopped before its last check, the commit of a name."""
    import hashlib

    import configurator

    data = b"weights" * 10
    monkeypatch.setattr(dw, "files_of", lambda repo, rev: [("model.safetensors", len(data), hashlib.sha256(data).hexdigest())])
    monkeypatch.setattr(configurator, "settings_env", lambda *a: {})
    base = paths.HF_HUB / "models--org--tune"
    old, new = (base / "snapshots" / (c * 40) / "model.safetensors" for c in "bc")

    def events(*args):
        monkeypatch.setattr(sys, "argv", ["download_weights.py", "--json", "--no-check", "--no-draft", "--weights", "org/tune", *args])
        dw.main()
        return [json.loads(x) for x in capsys.readouterr().out.splitlines()]

    def files():
        lines = events("--dry-run")
        monkeypatch.setattr(configurator, "run_json", lambda *a, **kw: (lines, 0, ""))
        got = configurator.files(None, None, {}, None)
        return got["bytes"], got["ready"]

    assert files() == (len(data), 0)
    old.parent.mkdir(parents=True)
    old.write_bytes(data)
    assert files() == (0, 1) and not new.exists()
    last = events()[-1]
    assert (last["event"], last["bytes"]) == ("done", 0)
    assert new.stat().st_ino == old.stat().st_ino and files() == (0, 0)
    (base / "refs" / "main").unlink()
    assert files() == (0, 1)  # (the files without the name's commit: the server does not find them)
    events()
    assert paths.commit_of("org/tune") == "c" * 40 and files() == (0, 0)
    old.unlink()
    part = new.with_name(new.name + ".incomplete")
    new.rename(part)
    assert files() == (0, 1)
    monkeypatch.setattr(dw.shutil, "disk_usage", lambda p: type("Usage", (), {"free": 1000}))  # (a full disk: nothing is written)
    assert events()[-1]["event"] == "done"
    assert new.read_bytes() == data and not part.exists() and files() == (0, 0)


def test_downloads_of_a_folder_run_one_after_another(monkeypatch, tmp_path):
    import subprocess
    import time

    import configurator

    log = tmp_path / "log"
    script = """import json, os, pathlib, sys, time
log = pathlib.Path(os.environ["LOG"])
log.open("a").write("+" + os.environ["NAME"])
while os.environ["NAME"] != "bad" and not pathlib.Path(os.environ["LOG"] + "-go").exists(): time.sleep(0.02)
log.open("a").write("-" + os.environ["NAME"])
if os.environ["NAME"] == "bad": sys.exit("no space left")
print(json.dumps({"event": "done", "text": "ok", "bytes": 0}))"""
    popen = subprocess.Popen
    monkeypatch.setattr(configurator.subprocess, "Popen", lambda cmd, **kw: popen([sys.executable, "-c", script], **kw))
    d = configurator.Downloads()
    env = lambda name, folder="f": {"LOG": str(log), "NAME": name, "HF_HOME": folder}  # noqa: E731

    def wait(test):
        end = time.time() + 20
        while not test():
            assert time.time() < end, d.list()
            time.sleep(0.02)

    state = lambda i: next(j for j in d.list() if j["id"] == i)  # noqa: E731
    a = d.start("x", env("a"))
    wait(lambda: log.exists() and "+a" in log.read_text())
    assert d.start("x", env("a")) == a  # (asked twice)
    b, c = d.start("x", env("b")), d.start("x", env("c"))  # (the same label, other settings)
    assert len({a, b, c}) == 3
    wait(lambda: "waiting" in state(b)["message"] and "waiting" in state(c)["message"])
    d.stop(c)
    wait(lambda: state(c)["state"] == "stopped")
    other = d.start("x", env("other", "g"))  # (another folder does not wait)
    wait(lambda: "+other" in log.read_text())
    assert "+b" not in log.read_text()
    (tmp_path / "log-go").touch()
    wait(lambda: all(state(i)["state"] == "done" for i in (a, b, other)))
    assert log.read_text().index("-a") < log.read_text().index("+b") and "+c" not in log.read_text()
    bad = d.start("x", env("bad"))
    wait(lambda: state(bad)["state"] == "failed")
    assert state(bad)["message"] == "no space left"
    json.dumps(d.list())
