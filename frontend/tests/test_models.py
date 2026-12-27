"""The adapters of the models (frontend/models/): what each must answer, and that nothing outside asks which model it is."""

import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "reference"))
sys.path.insert(0, str(ROOT / "engine/python"))

import config  # noqa: E402
import launch  # noqa: E402
import models  # noqa: E402
import q27lib  # noqa: E402

ALWAYS = ("model.spec", "model.vision", "model.served_model_name", "engine.kv_dtype", "engine.max_tokens", "engine.max_seqs")


def test_every_engine_library_has_an_adapter():
    assert set(models.BY_FAMILY) == set(q27lib.MODEL_LIBS)
    assert models.of(None) is models.of("another") is models.of("qwen3_5") is models.DEFAULT
    for m in models.ALL:
        assert (ROOT / f"frontend/models/{m.family}.toml").is_file() and m.facts["family"] == m.family


@pytest.mark.parametrize("m", models.ALL, ids=lambda m: m.family)
def test_defaults_are_settings_the_model_takes(m):
    assert set(ALWAYS) <= set(m.defaults) and set(m.defaults) <= set(config.BY_KEY)
    choices = launch.choices_of(m.family)
    for have in ({pin: True for pin in range(9)}, {}):  # (drafters downloaded or not)
        assert m.default_spec(lambda pin: bool(have)) in choices["spec"]
    assert m.defaults["engine.kv_dtype"] in choices["kv_dtype"] and m.defaults["model.vision"] in choices["vision"]
    assert set(choices["vision"]) <= set(launch.CHOICES["vision"])
    assert m.defaults["engine.max_tokens"] <= m.max_context and m.defaults["engine.max_seqs"] <= m.max_seqs
    assert set(m.renamed_kv.values()) <= set(choices["kv_dtype"]) and not set(m.renamed_kv) & set(choices["kv_dtype"])
    shipped = {p.stem for p in config.PROFILE_DIR.glob("*.toml")}
    assert {m.profile(False), m.profile(True)} <= shipped
    assert m.planner in ("engine", "split", None) and ("split" in m.facts) == (m.planner == "split")
    assert m.prefill_chunk("dir") == config.BY_KEY["engine.prefill_chunk"].default_for(m.family)


@pytest.mark.parametrize("m", models.ALL, ids=lambda m: m.family)
def test_chat_format(m):
    tok = {}

    def token_id(t):
        return tok.setdefault(t, len(tok))

    assert len(set(m.marks.values())) == len(m.marks) and set(m.own_reasoning or ()) <= set(m.marks)
    for thinking in (True, False):
        parser = m.parser(thinking, [])
        assert hasattr(parser, "feed")
        assert m.force(("auto", None), thinking, token_id, list) is None
        assert m.grammar(None, ("auto", None), [], thinking, token_id) is None
        for choice in (("required", None), ("named", "f")):  # (forced by its start or by a grammar, never both)
            tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
            ways = [m.force(choice, thinking, token_id, list), m.grammar(None, choice, tools, thinking, token_id)]
            assert sum(w is not None for w in ways) == 1, (choice, thinking)


def test_weights_not_downloaded_go_by_their_name():
    for weights, family in (("unsloth/Qwen4-35B-A3B-GGUF:Q4", "qwen4_moe"), ("glimmer", "muse_glimmer"),
                            ("unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL", "muse_glimmer"),
                            ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "nemochonk"), ("gdnfp4", "qwen3_5"), (None, "qwen3_5")):
        assert models.named(weights).family == family


def test_no_branches_by_model_outside_the_adapters():
    """The server, the scheduler and the start settings ask the adapter (or q27_info), not the family."""
    pattern = re.compile(r"""[=!]= *["'](qwen3_5|qwen4_moe|muse_glimmer|nemochonk)["']|\bis_(qwen4|glimmer|nemochonk)\b""")
    for name in ("server.py", "worker.py", "launch.py", "plan.py", "config.py", "catalog.py", "imageproc.py", "videoproc.py",
                 "configurator.py"):
        found = pattern.findall((ROOT / "frontend" / name).read_text(encoding="utf-8"))
        assert not found, (name, found)
