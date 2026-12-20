"""frontend/plan.py, the tray app's estimates without a server: the settings its plans start from."""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))

import plan  # noqa: E402

FAMILIES = {"glimmer": "muse_glimmer", "gdnfp4": "qwen3_5", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL": "qwen4_moe"}


def start(monkeypatch, env_weights, requested):
    monkeypatch.setattr(plan, "family", lambda w: FAMILIES.get(w, "qwen3_5"))
    monkeypatch.setenv("WEIGHTS", env_weights)
    for name in ("KV_DTYPE", "SPEC", "MAX_SEQS", "MAX_TOKENS", "VRAM_BUDGET_GIB", "Q27_ACT_A4X2", "VISION"):
        monkeypatch.delenv(name, raising=False)
    return plan.start_settings(requested)


def test_another_models_profile_starts_from_its_weights(monkeypatch):
    # qjet.toml's profile is Qwen4's, the window shows Muse Glimmer's: glimmer must count as this folder's weights
    # (it said "glimmer is not here: the server would download it" with the checkpoint downloaded).
    s = start(monkeypatch, "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL",
              {"weights": "glimmer", "spec": "dflash2", "kv_dtype": "fp8", "max_seqs": 8, "max_tokens": 1048576})
    assert (s["weights"], s["spec"], s["kv_dtype"], s["max_seqs"], s["max_tokens"]) == ("glimmer", "dflash2", "fp8", 8, 1048576)


def test_same_models_weights_keep_the_variables(monkeypatch):
    s = start(monkeypatch, "gdnfp4", {"weights": "nvidia", "max_tokens": 131072})
    assert s["weights"] == "gdnfp4" and s["max_tokens"] == 262144


def test_no_weights_requested(monkeypatch):
    assert start(monkeypatch, "glimmer", {})["weights"] == "glimmer"
