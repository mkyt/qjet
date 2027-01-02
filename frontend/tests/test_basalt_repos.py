"""Basalt packs of Hugging Face repositories: how a name picks one, the check, the download, the list and the removal
(the Hub is a dictionary here, the packs are their headers)."""

import json
import pathlib
import struct
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("scripts", "frontend/tests", "frontend", ".")]

import download_weights as dw  # noqa: E402
from qjet import basalt, checkpoints, downloads, gguf_names, paths  # noqa: E402
from test_gguf_weights import basalt_metadata  # noqa: E402

A, B = "a" * 40, "b" * 40
UNBOUND = [f"Q-Unbound-{x}.basalt" for x in ("MXFP8-PLE-Q8_0", "MXFP8", "NVFP4-PLE-Q8_0", "NVFP4")]


def pack(experts="nvfp4", version=2):
    """(the bytes of a pack without its weights, the size it says it has)."""
    sections, model = basalt_metadata()
    model["checkpoint"]["experts"]["format"] = experts
    meta = json.dumps(model).encode()
    directory, start = struct.pack("<64sQQ48x", b"meta", 65536, len(meta)), 65536 + len(meta)
    for name, (_, size) in sections.items():
        directory += struct.pack("<64sQQ48x", name.encode(), start, size)
        start += size
    return (struct.pack("<8sIIQ40x", b"BASALTMF", version, len(sections) + 1, start) + directory).ljust(65536, b"\0") + meta, start


PACKS = {"NVFP4": pack(), "MXFP8": pack("mxfp8"), "v3": pack(version=3)}


def kind(name):
    return PACKS["MXFP8" if "MXFP8" in name else "v3" if "v3" in name else "NVFP4"]


# ---------------------------------------------------------------- names


def test_pick():
    pick = gguf_names.pick
    assert pick(["README.md", "Agent.basalt"], None) == "Agent.basalt"
    for tag, i in (("NVFP4", 3), ("nvfp4", 3), ("MXFP8", 1), ("NVFP4-PLE-Q8_0", 2), (UNBOUND[2], 2)):
        assert pick(UNBOUND, tag) == UNBOUND[i], tag
    for tag in (None, "Q8_0"):  # (also when this version reads only one of them: the headers are not looked at)
        with pytest.raises(gguf_names.Several):
            pick(UNBOUND, tag)
    with pytest.raises(gguf_names.NotThere, match="MXFP8, MXFP8-PLE-Q8_0, NVFP4, NVFP4-PLE-Q8_0"):
        pick(UNBOUND, "STQ")
    two = ["Q-1.8-NVFP4.basalt", "Q-v6-Repair-NVFP4.basalt"]
    with pytest.raises(gguf_names.Several, match="match NVFP4: 1.8-NVFP4, Repair-NVFP4"):
        pick(two, "NVFP4")
    assert pick(two, "1.8-NVFP4") == two[0]


@pytest.mark.parametrize("names, tags", [
    (UNBOUND, ["MXFP8-PLE-Q8_0", "MXFP8", "NVFP4-PLE-Q8_0", "NVFP4"]),
    (["Q-35B-NVFP4-mlfix-v3.2.basalt"], ["NVFP4-mlfix-v3.2"]),
    (["Agent-Venus-35B-A3B.basalt"], ["Agent-Venus-35B-A3B"]),
    (["new/Q.basalt", "old/Q.basalt", "Q-v7.basalt"], ["new/Q.basalt", "old/Q.basalt", "Q-v7"])])
def test_every_pack_has_a_name(names, tags):
    assert [gguf_names.tag_of(n, names) for n in names] == tags
    for n, t in zip(names, tags):
        assert gguf_names.parse(f"o/m:{t}") == ("repo", "o/m", None, t) and gguf_names.pick(names, t) == n


def test_repositories_with_other_weights():
    """ORG/NAME and the quantizations stay the GGUF files'; an adapter beside packs is no model."""
    mixed = ["M-Q4_K_M.gguf", "M-Q8_0.gguf", "M-NVFP4.basalt", "M-Q8_0.basalt"]
    assert gguf_names.pick(mixed, None) == "M-Q4_K_M.gguf" and gguf_names.pick(mixed, "Q8_0") == "M-Q8_0.gguf"
    assert gguf_names.pick(mixed, "NVFP4") == "M-NVFP4.basalt" and not gguf_names.packs_only(mixed)
    assert gguf_names.pick(["adapters/M-LoRA.gguf", "M-NVFP4.basalt"], None) == "M-NVFP4.basalt"
    assert not gguf_names.packs_only(["M.basalt", "model.safetensors"])
    with pytest.raises(gguf_names.NotThere):
        gguf_names.pick_table(["M-NVFP4.basalt"], None)


def test_a_repository_called_basalt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert gguf_names.parse("o/M-NVFP4.basalt") is None and paths.hf_repo("o/M-NVFP4.basalt") == ("o/M-NVFP4.basalt", None)
    assert gguf_names.parse("/o/M.basalt")[0] == gguf_names.parse("./M.basalt")[0] == "file"
    (tmp_path / "o").mkdir()
    (tmp_path / "o/M-NVFP4.basalt").touch()
    assert gguf_names.parse("o/M-NVFP4.basalt")[0] == "file"


def test_container_versions():
    data, size = PACKS["v3"]
    with pytest.raises(ValueError, match="container version 3"):
        basalt.read(lambda at, n: data[at:at + n], size)


# ---------------------------------------------------------------- the Hub


@pytest.fixture
def hub(monkeypatch, tmp_path, capsys):
    """hub.repos: {repository: {commit: [files]}}, the last commit its newest; hub(args): the script's events."""
    repos = {checkpoints.QWEN4_DFLASH2[0]: {checkpoints.QWEN4_DFLASH2[1]: ["config.json"]}}
    monkeypatch.setattr(paths, "HF_HUB", tmp_path / "hub")
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    monkeypatch.setattr(dw, "JSON", False)
    monkeypatch.setattr(dw, "commit_of", lambda repo, rev: rev if len(rev) == 40 else list(repos[repo])[-1])
    monkeypatch.setattr(dw, "files_of", lambda repo, rev: [(f, kind(f)[1] if f.endswith(".basalt") else 10, None) for f in repos[repo][rev]])
    monkeypatch.setattr(dw, "check_gguf", lambda kv, tensors: None)  # (the test's vocabulary is not the model's)
    for v in ("WEIGHTS", "SPEC", "VISION", "QWEN4_SPEC", "QWEN4_PLE_TABLE", "QJET_DRAFT_MODEL", "QJET_LORA"):
        monkeypatch.delenv(v, raising=False)

    def get(url, headers=None):
        at, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        assert end - at < 32 << 20
        return kind(url)[0][at:end + 1]

    monkeypatch.setattr(dw, "get", get)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["download_weights.py", "--json", *args])
        capsys.readouterr()
        try:
            dw.main()
        except SystemExit:
            pass
        return [json.loads(x) for x in capsys.readouterr().out.splitlines()]

    def plan(*args):
        events = run("--dry-run", "--weights", *args)
        return events[-1]["text"] if events[-1]["event"] == "error" else [f for e in events if e["event"] == "repo" for f, _ in e["files"]]

    def have(repo, commit, name, ref):
        """A pack downloaded (its header), under the name in refs/."""
        base = paths.HF_HUB / f"models--{repo.replace('/', '--')}"
        f = base / "snapshots" / commit / name
        f.parent.mkdir(parents=True, exist_ok=True)
        data, size = kind(name)
        with f.open("wb") as out:
            out.write(data)
            out.truncate(size)  # (a sparse file)
        for r in ("main", ref):
            (base / "refs" / r).parent.mkdir(parents=True, exist_ok=True)
            if r == ref or not (base / "refs" / r).exists():
                (base / "refs" / r).write_text(commit)
        return f

    run.repos, run.plan, run.have = repos, plan, have
    return run


def test_download(hub):
    hub.repos.update({"o/one": {A: ["config.json", "M-NVFP4.basalt"]}, "o/two": {A: ["M-MXFP8.basalt", "M-NVFP4.basalt"]},
                      "o/new": {A: ["M-v3.basalt"]}})
    assert hub.plan("o/one") == ["M-NVFP4.basalt", "config.json"]  # (the pack, and the drafter's)
    assert hub.plan("o/two:NVFP4")[0] == "M-NVFP4.basalt"
    why = hub.plan("o/two")
    assert "name the one you want" in why and "o/two:NVFP4 " in why and ": runs" in why
    assert "o/two:MXFP8 " in why and "does not run (unsupported Basalt expert type: MXFP8)" in why
    assert "expert type: MXFP8" in hub.plan("o/two:MXFP8")  # (not the other one instead)
    assert "container version 3" in hub.plan("o/new")


def test_a_repository_that_gets_more_packs(hub):
    """The name of its only pack goes on at the commit downloaded; --update asks which one."""
    hub.repos["o/one"] = {A: ["M-NVFP4.basalt"], B: ["M-NVFP4.basalt", "M-MXFP8.basalt"]}
    f = hub.have("o/one", A, "M-NVFP4.basalt", "main")
    assert hub.plan("o/one") == ["config.json"] and paths.gguf_path("o/one") == f
    assert dw.compat("o/one")["ok"] and dw.compat("o/one")["commit"] == A
    assert "o/one:MXFP8 " in hub.plan("o/one", "--update")
    (paths.version_ref("o/one", "NVFP4")).parent.mkdir()
    paths.version_ref("o/one", "NVFP4").write_text(A)  # (downloaded as one of several: a check of the repository shows all there are now)
    assert dw.compat("o/one")["choose"] and dw.compat("o/one:NVFP4")["commit"] == A


def test_check(hub):
    hub.repos.update({"o/one": {A: ["M-NVFP4.basalt"]}, "o/two": {A: ["M-MXFP8.basalt", "M-NVFP4.basalt"]}})
    c = dw.compat("o/one")
    assert c["ok"] and c["format"] == "basalt" and c["family"] == "qwen4_moe" and c["choice"] == "o/one"
    c = dw.compat("o/two")
    assert c["ok"] is None and c["why"] is None and c["choose"] and "quant" not in c and c["family"] == "qwen4_moe"
    assert [(q["weights"], q["ok"]) for q in c["quants"]] == [("o/two:MXFP8", False), ("o/two:NVFP4", True)]
    c = dw.compat(f"o/two@{A}:NVFP4")
    assert c["ok"] and c["choice"] == f"o/two@{A}:NVFP4"
    c = dw.compat("o/two:MXFP8")
    assert not c["ok"] and "MXFP8" in c["why"]


def test_check_of_a_file(hub, tmp_path):
    f = hub.have("o/x", A, "M-NVFP4.basalt", "main")
    (f.parent / "M-1-NVFP4.basalt").write_bytes(b"no pack")
    c = dw.compat(str(f))
    assert c["ok"] and c["file"] == f.name and c["choice"] == str(f) and c["download"] == 0
    assert "Basalt" in dw.compat(str(f.parent / "M-1-NVFP4.basalt"))["why"]


def test_list_and_remove(hub):
    hub.have("o/one", A, "M-NVFP4.basalt", "main")
    hub.have("o/two", A, "M-1.8-NVFP4.basalt", "qjet/1.8-nvfp4")
    hub.have("o/two", A, "M-Repair-NVFP4.basalt", "qjet/repair-nvfp4")
    f = hub.have("o/other", B, "sub/M-NVFP4.basalt", "other")  # (no name recorded for it at this commit)
    (paths.HF_HUB / "models--o--other/refs/main").write_text(A)
    got = downloads.downloaded_repos()
    assert set(got) == {"o/one", "o/two:1.8-NVFP4", "o/two:Repair-NVFP4", f"o/other@{B}:M-NVFP4.basalt"}
    for name, path in got.items():
        assert paths.gguf_path(name) == path and downloads.is_downloaded(name) and paths.model_type(name) == "qwen4_moe"
        assert [v["commit"] for v in downloads.local_versions(name)["versions"]] == [path.relative_to(paths.HF_HUB).parts[2]]
    plan = downloads.remove("o/two:1.8-NVFP4")
    assert not plan["whole"] and set(downloads.downloaded_repos()) == set(got) - {"o/two:1.8-NVFP4"}
    hub.have("o/one", B, "M-MXFP8.basalt", "qjet/mxfp8")
    assert not downloads.remove("o/one")["whole"]  # (the other pack stays)
    assert paths.gguf_path("o/one:MXFP8").is_file() and not downloads.is_downloaded("o/one")
    assert downloads.removal(f"o/other@{B}:M-NVFP4.basalt")["whole"] and f.is_file()
