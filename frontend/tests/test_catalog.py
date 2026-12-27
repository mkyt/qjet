"""The configurator's catalog (catalog.py): every setting has a way to be shown, and the models' files agree with the
schema, the shipped profiles and the code's limits."""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "reference"))

import catalog  # noqa: E402
import config  # noqa: E402
import launch  # noqa: E402


def test_every_setting_has_ui():
    assert set(catalog.UI) == set(config.BY_KEY)
    for key in catalog.UI:
        ui = catalog.setting_ui(key)
        assert ui["group"] in catalog.GROUPS and ui["level"] in catalog.LEVELS, key
        for other in (ui["requires"] or {}):
            assert other in config.BY_KEY, (key, other)


def test_models_match_the_code():
    models = catalog.models()
    assert list(models) == list(config.FAMILIES)
    caps = {"qwen3_5": (launch.MAX_CONTEXT, launch.MAX_SEQS), "qwen4_moe": (launch.QWEN4_MAX_CONTEXT, launch.QWEN4_MAX_SEQS),
            "muse_glimmer": (launch.QWEN4_MAX_CONTEXT, launch.MAX_SEQS), "nemochonk": (launch.QWEN4_MAX_CONTEXT, launch.MAX_SEQS)}
    shipped = {p.stem for p in config.PROFILE_DIR.glob("*.toml")}
    for fam, m in models.items():
        assert (m["max_tokens"], m["max_seqs"][1]) == caps[fam], fam
        assert set(m["kv_dtypes"]) == set(launch.choices_of(fam)["kv_dtype"]), fam
        assert set(m["specs"]) <= set(config.BY_KEY["model.spec"].choices), fam
        assert m["default_profile"] in shipped, fam
        assert config.FAMILY_NAMES[fam] == m["name"]
        defaults = [c for c in m["checkpoints"] if c.get("default")]
        assert len(defaults) == 1, fam
        for c in m["checkpoints"]:
            assert c.get("profile") is None or c["profile"] in shipped, c
            assert c["format"] in ("nvfp4", "mxfp4", "gguf"), c
        assert "recommended" not in m, fam  # (the user chooses: no model is put before the others)


def test_schema_json_for_a_model():
    rows = {r["key"]: r for r in catalog.schema_json("qwen4_moe")}
    assert "engine.kv_ram_gib" in rows and "engine.act_a4x2" not in rows
    assert rows["engine.max_seqs"]["default"] == 4 and rows["engine.max_seqs"]["level"] == "basic"
    rows = {r["key"]: r for r in catalog.schema_json("qwen3_5")}
    assert "engine.kv_ram_gib" not in rows and rows["engine.act_a4x2"]["group"] == "quality"
    assert rows["model.spec"]["choices"] == ["dspine", "dflash2", "none"]
    assert {r["key"]: r for r in catalog.schema_json("nemochonk")}["model.spec"]["choices"] == ["mtp", "none"]
    rows = {r["key"]: r for r in catalog.schema_json("nemochonk")}  # (no BF16 KV; images, no videos)
    assert rows["engine.kv_dtype"]["choices"] == ["nvfp4", "fp8k_nvfp4v", "fp8"] and rows["model.vision"]["choices"] == ["disk", "host", "off"]
    assert rows["model.vision"]["label"] == "Images" and not any(k.startswith("engine.video_") for k in rows)
    for fam in ("qwen4_moe", "muse_glimmer"):  # (DSpine is a drafter of Qwen3.8-27B only)
        assert {r["key"]: r for r in catalog.schema_json(fam)}["model.spec"]["choices"] == ["dflash2", "none"]
    assert {r["key"]: r for r in catalog.schema_json("qwen4_moe")}["model.drafter"]["choices"] == ["dflash:7", "mtp:3", "none"]
