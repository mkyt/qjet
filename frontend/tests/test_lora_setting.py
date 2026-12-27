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


def test_names():
    a, b, c = adapters.parse("org/one@v1:ckpt/500 *0.5, org/two*-1 ,org/three")
    assert (a.repo, a.revision, a.which, a.scale) == ("org/one", "v1", "ckpt/500", "0.5")
    assert (b.repo, b.revision, b.which, b.scale) == ("org/two", None, None, "-1")
    assert (c.repo, c.scale) == ("org/three", "")
    assert adapters.parse("/a/b.gguf*2")[0].path.name == "b.gguf"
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
