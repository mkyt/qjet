"""frontend/plan.py, the tray app's estimates without a server: the settings its plans start from."""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))

import launch  # noqa: E402
import plan  # noqa: E402

FAMILIES = {"glimmer": "muse_glimmer", "gdnfp4": "qwen3_5", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL": "qwen4_moe"}


def start(monkeypatch, env_weights, requested):
    monkeypatch.setattr(launch, "family", lambda w: FAMILIES.get(w, "qwen3_5"))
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


# ------------------------------------------------------------ what you want → settings (the configurator)

import catalog  # noqa: E402
import tomllib  # noqa: E402

MODELS = catalog.models()
Q4, Q27, GLIMMER = MODELS["qwen4_moe"], MODELS["qwen3_5"], MODELS["muse_glimmer"]


def test_want_both_ways():
    w = plan.want_of(Q4, {"engine.max_tokens": 262144, "engine.max_seqs": 4, "model.vision": None})
    assert w == {"ctx": 262144, "seqs": 4, "images": True, "quality": False}
    assert plan.want_values(Q4, w, "fp8")["engine.kv_ram_gib"] is None
    assert plan.want_values(Q27, {**w, "images": False, "quality": True}) == {
        "engine.max_tokens": 262144, "engine.max_seqs": 4, "model.vision": "off", "engine.act_a4x2": "all"}
    assert "engine.act_a4x2" not in plan.want_values(Q4, w, "fp8")
    assert plan.want_of(Q27, {"engine.act_a4x2": "off"})["quality"] is False


def test_the_shipped_1m_preset_is_what_you_want_of_1m():
    # qwen4-35b-gguf-1m's host RAM values come out of the context and the KV's bytes per token.
    with open(ROOT / "frontend/profiles/qwen4-35b-gguf-1m.toml", "rb") as f:
        shipped = tomllib.load(f)["engine"]
    values = {"engine.max_tokens": 262144, "engine.max_seqs": 4, "engine.kv_dtype": "fp8"}
    changes = plan.want_change(Q4, values, "ctx", 1048576)
    assert changes == {"engine.max_tokens": 1048576, "engine.kv_ram_gib": shipped["kv_ram_gib"],
                       "engine.experts_ram_gib": shipped["experts_ram_gib"]}
    assert plan.want_change(Q4, {**values, "engine.kv_dtype": "nvfp4"}, "ctx", 1048576)["engine.kv_ram_gib"] == 8
    back = plan.want_change(Q4, {**values, **changes}, "ctx", 262144)
    assert back == {"engine.max_tokens": 262144, "engine.kv_ram_gib": None, "engine.experts_ram_gib": None}


def test_a_value_set_by_hand_stays_when_another_choice_changes():
    saved = {"engine.max_tokens": 100000, "engine.max_seqs": 3, "engine.act_a4x2": "decode"}
    assert plan.want_of(Q27, saved) == {"ctx": 100000, "seqs": 3, "images": True, "quality": "decode"}
    assert plan.want_change(Q27, saved, "images", False) == {"model.vision": "off"}
    assert plan.want_change(Q27, saved, "quality", True) == {"engine.act_a4x2": "all"}
    o = plan.want_options(Q27, saved)
    assert 100000 in [c["value"] for c in o["ctx"]] and 3 in [s["value"] for s in o["seqs"]]  # (Custom)


def test_choices_that_cannot_be_taken_say_why(monkeypatch):
    monkeypatch.setattr(plan.moe_plan, "platform", lambda: "linux")
    o = plan.want_options(Q27, {"engine.max_tokens": 262144, "engine.max_seqs": 8, "model.weights": "gdnfp4"})
    reason = {c["value"]: c["reason"] for c in o["ctx"]}
    assert reason[262144] is None and "at most 262,144" in reason[524288] and "at most 262,144" in reason[1048576]
    assert {c["value"]: c["reason"] for c in plan.want_options(GLIMMER, {})["ctx"]}[524288] is None
    seqs = {s["value"]: s["reason"] for s in o["seqs"]}
    assert seqs[8] is None and seqs[16] is None and "1 to 16" in seqs[32]
    assert o["quality"] is None
    assert "not a GGUF" in plan.want_options(Q27, {"model.weights": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL"})["quality"]
    assert "no quality mode" in plan.want_options(Q4, {})["quality"]
    # Qwen4's 1M: host RAM, which a 16 GB PC does not have; unknown RAM is no reason
    values = {"engine.max_tokens": 262144, "engine.max_seqs": 4, "engine.kv_dtype": "fp8"}
    one_m = lambda o: next(c for c in o["ctx"] if c["value"] == 1048576)  # noqa: E731
    assert one_m(plan.want_options(Q4, values))["reason"] is None
    assert "12 GiB" in one_m(plan.want_options(Q4, values))["note"]
    assert "this PC has 16 GiB" in one_m(plan.want_options(Q4, values, {"ram_total": 16 << 30}))["reason"]
    assert one_m(plan.want_options(Q4, values, {"ram_total": 64 << 30}))["reason"] is None
    assert one_m(plan.want_options(GLIMMER, {"engine.max_tokens": 1048576}))["note"] is None  # (in VRAM)


def test_qwen4_quantizations_size_the_vram_context(monkeypatch):
    """Larger quantizations than UD-Q4_K_XL hold less context in VRAM: 262K x 4 then needs host RAM, and weights
    past the default's move more experts there."""
    monkeypatch.setattr(plan.moe_plan, "platform", lambda: "linux")
    def need(quant, ctx=262144):
        return plan.host_ram(Q4, ctx, "fp8", f"unsloth/Qwen4-35B-A3B-GGUF:{quant}")

    assert need("UD-Q4_K_XL") == (None, None) and need("UD-IQ2_XXS") == (None, None)
    assert plan.vram_tokens(Q4, "fp8", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS") > 1_000_000
    assert need("UD-IQ2_XXS", 1048576) == (None, None)  # (1M in VRAM: the weights leave 15 GiB)
    assert 150_000 < plan.vram_tokens(Q4, "fp8", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q5_K_S") < 200_000
    assert need("UD-Q5_K_S", 131072) == (None, None) and need("UD-Q5_K_S") == (3, 3 + 2)
    assert need("UD-Q6_K_XL") == (3, 3 + 6)
    assert need("someone/Other-GGUF:Q4") == (None, None)  # (unknown weights: as the default checkpoint)
    values = {"engine.max_tokens": 262144, "engine.max_seqs": 4, "engine.kv_dtype": "fp8",
              "model.weights": "unsloth/Qwen4-35B-A3B-GGUF:Q8_0"}
    ctx = {c["value"]: c for c in plan.want_options(Q4, values, {"ram_total": 32 << 30})["ctx"]}
    assert "16 GiB of experts" in ctx[32768]["note"] and ctx[262144]["reason"] is None  # (19 pinned + 12)
    assert "this PC has 32 GiB" in ctx[1048576]["reason"]
    assert plan.want_change(Q4, values, "ctx", 131072) == {"engine.max_tokens": 131072, "engine.kv_ram_gib": 2}


def test_every_model_with_host_ram_has_kv_sizes():
    for m in MODELS.values():
        if m.get("host_ram") and m.get("vram_max_tokens"):
            assert set(m["kv_dtypes"]) <= set(m.get("kv_bytes_per_token", {})), m["family"]


def test_the_configurator_needs_only_the_standard_library():
    # The configurator and plan.py run with any Python (the Linux host's): tokenizer.py's jinja2 and tokenizers are
    # imported only where a server renders prompts.
    import subprocess
    code = ("import sys; sys.modules.update(jinja2=None, tokenizers=None, numpy=None, torch=None); "
            f"sys.path[:0] = [{str(ROOT / 'frontend')!r}, {str(ROOT / 'reference')!r}, {str(ROOT / 'engine/python')!r}]; "
            "import configurator, plan, launch, stats, q27lib")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_the_planner_says_when_there_is_no_engine_library(monkeypatch, tmp_path):
    import multiprocessing as mp
    import threading
    parent, child = mp.Pipe()
    monkeypatch.setenv("QJET_LIB", str(tmp_path))  # (no library there)
    monkeypatch.syspath_prepend(str(ROOT / "engine/python"))
    import q27lib
    monkeypatch.setattr(q27lib, "_lib", None)  # (another test of this process may have loaded it)
    monkeypatch.setattr(q27lib, "LIB_PATH", q27lib.LIB_PATH)
    (tmp_path / "model").mkdir()
    (tmp_path / "model/config.json").write_text('{"model_type": "qwen3_5"}')
    t = threading.Thread(target=launch.planner, args=(child, str(ROOT / "engine/python")), daemon=True)
    saved = __import__("os").dup(2)
    try:
        t.start()
        parent.send([{"env": {}, "model": str(tmp_path / "model"), "free": 1 << 34, "total": 1 << 35, "max_tokens": 4096,
                      "prefill_chunk": 2048, "kv_dtype": 0, "draft": None}])
        answer = parent.recv()
    finally:
        parent.close()
        __import__("os").dup2(saved, 2)
    assert "no engine library here" in answer[0]["error"] and "scripts/configurator.sh" in answer[0]["error"]
