"""LoRA adapters (model.lora): the names a value takes, the files they stand for in a repository and what the engine and
the download get."""

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "frontend"), str(ROOT / "reference"), str(ROOT / "engine/python")]

import launch  # noqa: E402
import models  # noqa: E402
from qwen27b import adapters, ggufmeta, paths  # noqa: E402

PEFT = ["adapter_config.json", "adapter_model.safetensors"]


def test_names(tmp_path):
    a, b, c = adapters.parse("org/one@v1:ckpt/500 *0.5, org/two*-1 ,org/three")
    assert (a.repo, a.revision, a.which, a.scale) == ("org/one", "v1", "ckpt/500", "0.5")
    assert (b.repo, b.revision, b.which, b.scale) == ("org/two", None, None, "-1")
    assert (c.repo, c.scale) == ("org/three", "")
    assert adapters.parse(f"{tmp_path / 'b.gguf'}*2")[0].path == tmp_path / "b.gguf"
    assert adapters.parse("") == adapters.parse(None) == []
    for bad in ("nonsense", "org/one*x", "org/one**2", "*2"):
        with pytest.raises(ValueError, match="model.lora"):
            adapters.parse(bad)


def test_pick():
    pick = adapters.pick
    assert pick(["README.md", *PEFT]) == PEFT[::-1]
    several = [f"{d}/{f}" for d in ("a", "b") for f in PEFT]
    assert pick([*PEFT, *several]) == PEFT[::-1]  # (the root's before the checkpoints')
    assert pick(several, "b") == pick(several, "b/adapter_model.safetensors")
    assert pick(several, "b") == ["b/adapter_model.safetensors", "b/adapter_config.json"]
    with pytest.raises(ValueError, match="a, b"):
        pick(several)
    ggufs = ["x-lora-F16.gguf", "x-lora-Q8_0.gguf", "mmproj-F16.gguf"]
    assert pick(ggufs, "Q8_0") == pick(ggufs, "x-lora-Q8_0.gguf") == ["x-lora-Q8_0.gguf"]
    assert pick(["x-Q4_K_M.gguf", "x-LoRA.gguf"]) == ["x-LoRA.gguf"]
    with pytest.raises(ggufmeta.NotThere, match="F16"):
        pick(ggufs, "Q4_0")
    with pytest.raises(ggufmeta.NotThere, match="adapter_model.bin"):
        pick(["adapter_config.json", "adapter_model.bin"])


def test_checks():
    good = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "bias": "none", "use_dora": False, "modules_to_save": None}
    assert adapters.check_config(json.dumps(good)) is None
    for change, why in (({"use_dora": True}, "DoRA"), ({"peft_type": "IA3"}, "IA3"), ({"bias": "all"}, "biases"),
                        ({"modules_to_save": ["lm_head"]}, "modules_to_save")):
        assert why in adapters.check_config(json.dumps(good | change))
    kv = {"general.architecture": "qwen35", "general.type": "adapter", "adapter.type": "lora"}
    assert adapters.check_gguf(kv, "qwen3_5") is None and "another model" in adapters.check_gguf(kv, "qwen4_moe")
    assert "not a LoRA" in adapters.check_gguf({"general.architecture": "qwen35"}, "qwen3_5")
    assert "model.lora" in ggufmeta.check(kv, {})


def test_engine_spec(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "HF_HUB", tmp_path)
    commit = "a" * 40
    base = tmp_path / "models--org--one"
    snap = base / "snapshots" / commit
    with pytest.raises(FileNotFoundError, match="not downloaded"):
        adapters.engine_spec("org/one")
    (base / "refs").mkdir(parents=True)
    (base / "refs/main").write_text(commit)
    with pytest.raises(FileNotFoundError, match="not downloaded"):
        adapters.engine_spec("org/one")
    for d in (snap, snap / "b"):
        d.mkdir(parents=True, exist_ok=True)
        for f in PEFT:
            (d / f).write_text("{}")
    assert adapters.engine_spec("org/one*0.5,org/one:b") == f"{snap}*0.5;{snap / 'b'}"
    assert adapters.engine_spec(f"{snap / 'b'}*2,{snap / PEFT[1]}") == f"{snap / 'b'}*2;{snap}"
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        adapters.engine_spec(str(tmp_path))


def test_launch(tmp_path, monkeypatch):
    """The engine starts with the files' paths; NemoChonk refuses the setting."""
    for f in PEFT:
        (tmp_path / f).write_text("{}")
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": 1}')
    monkeypatch.setattr(launch, "model_dir", lambda w: tmp_path)
    monkeypatch.setattr(launch, "gguf_path", lambda w: None)
    s = {"weights": "w", "vision": "off", "max_seqs": 1, "vram_budget_gib": None, "act_a4x2": "off", "spec": "none",
         "max_tokens": 2048, "kv_dtype": "fp8"}
    self = object.__new__(launch.Launch)
    self.base = {}
    for m in models.ALL:
        monkeypatch.setattr(type(m), "engine_files", lambda *a: ("model", None))
        monkeypatch.setattr(launch, "model_of", lambda w, m=m: m)
        monkeypatch.delenv("QJET_LORA", raising=False)
        assert "QJET_LORA" not in self.config(s)["env"]
        monkeypatch.setenv("QJET_LORA", str(tmp_path))
        if m.family == "nemochonk":
            with pytest.raises(ValueError, match="not supported with NemoChonk"):
                self.config(s)
        else:
            assert self.config(s)["env"]["QJET_LORA"] == str(tmp_path)


@pytest.fixture
def repo(monkeypatch, tmp_path):
    """download_weights.py on a Hub of one repository: repo(files: {name: (bytes, content)}), the content of a .gguf file its
    (metadata, tensors)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import download_weights as dw
    monkeypatch.setattr(paths, "HF_HUB", tmp_path / "hub")

    def make(files):
        monkeypatch.setattr(dw, "listing_of", lambda repo, rev, *which: ("c" * 40, [(n, b, None) for n, (b, _) in files.items()], False))
        monkeypatch.setattr(dw, "gguf_header", lambda repo, commit, name, local: files[name][1])
        monkeypatch.setattr(dw, "small_file", lambda repo, commit, name, snap: json.dumps(files[name][1]).encode())
        return dw.extra_compat
    return make


def test_check_an_adapter(repo, tmp_path):
    # download_weights.py --check-lora (the configurator's list of adapters): what a name stands for, and the others there.
    config = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "base_model_name_or_path": "Qwen/Qwen3.8-27B"}
    kv = {"general.architecture": "qwen35", "general.type": "adapter", "adapter.type": "lora"}
    tensors = {"blk.0.attn_q.weight.lora_a": (0, (5120, 16))}
    look = repo({"adapter_config.json": (1, config), "adapter_model.safetensors": (100, None), "x/adapter_config.json": (1, config | {"use_dora": True}),
                 "x/adapter_model.safetensors": (50, None), "a.gguf": (70, (kv, tensors)), "merged-Q4_K_M.gguf": (2e10, None)})
    c = look("lora", "org/one", "qwen3_5")
    assert c["ok"] and c["which"] == "" and c["repo"] == "org/one"
    by = {x["which"]: x for x in c["choices"]}
    assert by[""]["rank"] == 8 and by[""]["bytes"] == by[""]["download"] == 101 and by["a.gguf"]["rank"] == 16
    assert "DoRA" in by["x"]["why"] and "merged" in by["merged-Q4_K_M.gguf"]["why"]
    assert not look("lora", "org/one:x", "qwen3_5")["ok"]
    assert "another model" in look("lora", "org/one:a.gguf", "qwen4_moe")["why"]
    assert "not supported" in look("lora", "org/one", "nemochonk")["why"]
    assert look("lora", str(tmp_path / "none"), "qwen3_5")["missing"]
    assert "model.lora" not in look("lora", "nonsense", "qwen3_5")["why"]
    several = repo({f"{d}/{f}": (1, config) for d in "ab" for f in PEFT})("lora", "org/two", "qwen3_5")
    assert several["ok"] is None and several["which"] is None and [x["which"] for x in several["choices"]] == ["a", "b"]


def test_check_a_table(repo, monkeypatch):
    monkeypatch.setattr(ggufmeta, "check_table", lambda tensors: tensors)
    look = repo({"m-PLE-Q8_0.gguf": (9, ({}, None)), "m-PLE-F32.gguf": (20, ({}, "type F32"))})
    c = look("table", "org/t", "qwen4_moe")
    assert c["ok"] is None and [(x["which"], x["ok"]) for x in c["choices"]] == [("Q8_0", True), ("F32", False)]
    assert look("table", "org/t:Q8_0", "qwen4_moe")["ok"] and look("table", "org/t:F32", "qwen4_moe")["why"] == "type F32"
