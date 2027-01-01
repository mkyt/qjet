"""The configurator's catalog (catalog.py): every setting has a way to be shown, and the models' files agree with the
schema, the shipped profiles and the code's limits."""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "reference"))

import catalog  # noqa: E402
import config  # noqa: E402
import launch  # noqa: E402


def test_every_setting_has_ui():
    assert set(catalog.UI) == set(config.BY_KEY) and set(catalog.HELP) <= set(config.BY_KEY)
    for key in catalog.UI:
        ui = catalog.setting_ui(key)
        assert ui["group"] in catalog.GROUPS and ui["level"] in catalog.LEVELS, key
        for other in (ui["requires"] or {}):
            assert other in config.BY_KEY, (key, other)


def test_every_variable_is_a_setting_or_named_as_none():
    """A variable of compose.yaml's serve or of docs/configuration.md is a setting (then the configurator has it), or is
    in catalog.ENV_ONLY with why it is not one. The development switches are not looked at."""
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8").split("\n  serve:\n")[1]
    names = set(re.findall(r"^      ([A-Z][A-Z0-9_]+):", compose, re.M))
    docs = (ROOT / "docs/configuration.md").read_text(encoding="utf-8")
    others = docs.split("\n## Other variables\n")[1].split("\n## ")[0]
    rows = set(re.findall(r"^\| `([A-Z][A-Z0-9_]+)` \|", others, re.M))
    assert len(names) > 40 and len(rows) > 15  # (the files read as expected)
    settings = {s.env for s in config.SCHEMA if s.env}
    env_only = [v for vs in catalog.ENV_ONLY.values() for v in vs]
    assert len(env_only) == len(set(env_only)) and not settings & set(env_only)
    missing = (names | rows) - settings - set(env_only)
    assert not missing, f"add them to config.SCHEMA and catalog.UI, or to catalog.ENV_ONLY: {sorted(missing)}"
    assert set(env_only) <= names | rows, "gone from compose.yaml and the documentation"


def test_models_match_the_code():
    models = catalog.models()
    assert list(models) == list(config.FAMILIES)
    caps = {"qwen3_5": (262144, 16), "qwen4_moe": (1048576, 32), "muse_glimmer": (1048576, 16), "nemochonk": (1048576, 8)}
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
    assert {r["key"]: r for r in catalog.schema_json("nemochonk")}["model.spec"]["choices"] == ["dflash2", "mtp", "none"]
    rows = {r["key"]: r for r in catalog.schema_json("nemochonk")}  # (no BF16 KV; images, no videos)
    assert rows["engine.kv_dtype"]["choices"] == ["nvfp4", "fp8k_nvfp4v", "fp8"] and rows["model.vision"]["choices"] == ["disk", "host", "off"]
    assert rows["engine.kv_dtype"]["labels"]["fp8"] == "FP8, 5.67 KiB per token"
    assert rows["model.vision"]["label"] == "Images" and not any(k.startswith("engine.video_") for k in rows)
    for fam in ("qwen4_moe", "muse_glimmer"):  # (DSpine is a drafter of Qwen3.8-27B only)
        assert {r["key"]: r for r in catalog.schema_json(fam)}["model.spec"]["choices"] == ["dflash2", "none"]
    assert {r["key"]: r for r in catalog.schema_json("qwen4_moe")}["model.drafter"]["choices"] == ["dflash:7", "mtp:5", "none"]


def test_the_documented_reasoning_efforts_are_the_servers():
    """The table of docs/api.md ("Reasoning effort"): what each model makes of a request's value."""
    import models as adapters
    from chat import EFFORT_NAMES, template_kwargs
    text = (ROOT / "docs/api.md").read_text(encoding="utf-8").split("## Reasoning effort")[1]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in text.split("\n\n")[2].splitlines()]
    models = [next(m for m in adapters.ALL if m.name == name) for name in rows[0][1:]]
    assert len(models) == len(adapters.ALL)
    seen = set()
    for value, *cells in rows[2:]:
        names = [v.strip("`") for v in value.split(", ")]
        value = names[0]
        seen.update(names)
        for model, cell in zip(models, cells):
            kw = template_kwargs({} if value == "not set" else {"reasoning_effort": value}, efforts=model.efforts)
            if value == "none":
                assert kw == {"enable_thinking": False}
            elif value != "not set":  # (then the template's own default)
                assert kw == {"enable_thinking": True, "reasoning_effort": cell.strip("`")}, (model.name, value)
    assert seen == {"not set", *EFFORT_NAMES}
    assert all(set(EFFORT_NAMES) - {"none", "off"} <= set(m.efforts) for m in models)


def test_kv_types_of_each_model():
    """The page offers a model's own KV types only, each with its name and size, and says what they mean for it."""
    got = {}
    for fam, m in catalog.models().items():
        row = {r["key"]: r for r in catalog.schema_json(fam)}["engine.kv_dtype"]
        assert set(row["labels"]) == set(row["choices"]) == set(m["kv_dtypes"]) == set(m["kv_bytes_per_token"]), fam
        assert row["default"] == m["kv_dtypes"][0] and row["help"] == m["kv_note"], fam
        got[fam] = set(row["choices"])
    assert [fam for fam, types in got.items() if "int8" in types] == ["muse_glimmer"]
    assert [fam for fam, types in got.items() if "fp16" in types] == ["qwen4_moe"]
