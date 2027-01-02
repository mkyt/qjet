"""NemoChonk's prompt template and output parser."""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "frontend"), str(ROOT)]
import models  # noqa: E402
from models import nemochonk_grammar  # noqa: E402
from models.nemochonk_chat import NEMOCHONK_MARKS, NemoChonkParser  # noqa: E402
from tokenizer import raise_exception, tojson  # noqa: E402

TOOL = {"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}


def render(messages, **kw):
    import jinja2
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    t = env.from_string((ROOT / "frontend/templates/nemochonk.jinja").read_text())
    return t.render(messages=messages, bos_token="<s>", eos_token="</s>", add_generation_prompt=True, **kw)


SET = '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'


def test_prompt():
    u = {"role": "user", "content": "hi"}
    assert render([u]) == f"<s>{SET}[INST]hi[/INST]"
    assert render([{"role": "system", "content": "S"}, u], enable_thinking=False) == \
        "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]" + SET.replace("high", "low") + "[INST]hi[/INST]"
    chat = [u, {"role": "assistant", "content": "a", "reasoning_content": "r",
                "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": {"x": "é"}}}]},
            {"role": "tool", "tool_call_id": "1", "content": "R"}, {"role": "assistant", "content": "b"}, u, u]
    assert render(chat, tools=[TOOL]) == (
        '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": '
        '{"type": "object"}}}][/AVAILABLE_TOOLS]' + SET + '[INST]hi[/INST][THINK]r[/THINK]a[TOOL_CALLS]f[ARGS]{"x": "é"}</s>'
        "[TOOL_RESULTS]R[/TOOL_RESULTS]b</s>[INST]hi\n\nhi[/INST]")
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    assert render([{"role": "user", "content": parts}]).endswith("[INST]ab[/INST]")


CASES = [
    ("[THINK]\nr\n[/THINK]\nanswer\n", True, ("r", "answer", [])),
    ("plain", True, ("", "plain", [])),
    ('[THINK]r[/THINK][TOOL_CALLS]f[ARGS]{"a": "[TOOL_CALLS]x"}[TOOL_CALLS]g[ARGS]{}', True,
     ("r", "", [("f", {"a": "[TOOL_CALLS]x"}), ("g", {})])),
    ("x[TOOL_CALLS]f[ARGS]{broken", True, ("", "x[TOOL_CALLS]f[ARGS]{broken", [])),
    ("[THINK]r[/THINK]a", False, ("", "a", [])),
    ("[TOOL_CALLS]f[ARGS]{}[THINK]r[/THINK]42", True, ("", "", [("f", {})])),  # (forced to call: the turn was over)
]


@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize("step", [1, 3, 1000])
@pytest.mark.parametrize("text,thinking,want", CASES)
def test_parser(text, thinking, want, step, marked):
    if marked:
        for k, v in NEMOCHONK_MARKS.items():
            text = text.replace(k, v)
    p = NemoChonkParser(thinking, [TOOL], marked=marked)
    ev = []
    for i in range(0, len(text), step):
        ev += p.feed(text[i:i + step])
    ev += p.finish()
    got = ("".join(v for k, v in ev if k == "reasoning"), "".join(v for k, v in ev if k == "content"),
           [(v["name"], v["arguments"]) for k, v in ev if k == "tool_call"])
    assert got == want


# ------------------------------------------------------------ structured output (llguidance on the model's own marks)

SMALL = {"[THINK]": 34, "[/THINK]": 35, "[TOOL_CALLS]": 9, "[ARGS]": 32, "</s>": 2}


@pytest.fixture(scope="module")
def matcher():
    llguidance = pytest.importorskip("llguidance")
    tokenizers = pytest.importorskip("tokenizers")
    import json

    from qjet import tekken

    names = {v: k for k, v in SMALL.items()}
    chars = [tekken.byte_chars()[b] for b in range(256)]
    tok = tokenizers.Tokenizer.from_str(json.dumps(tekken.tokenizer_json(
        [names.get(i, f"<SPECIAL_{i}>") for i in range(40)], chars, [], ".+|\\s+")))
    lltok = llguidance.LLTokenizer(tok.to_str(), eos_token=[2])

    def takes(grammar, text):
        """Whether the grammar takes the text and may end there."""
        m = llguidance.LLMatcher(lltok, grammar)
        ids = tok.encode(text).ids
        return m.validate_tokens(ids) == len(ids) and m.consume_tokens(ids) and m.is_accepting()

    return takes


def test_grammar(matcher):
    marks = [SMALL[t] for t in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]")]
    spec = ("json", {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]})
    g = nemochonk_grammar.answer_grammar(spec, marks, [("f", None)])
    assert matcher(g, '{"a": 1}') and matcher(g, '[THINK]so\n{[/THINK]{"a": 1}')
    assert matcher(g, '[THINK]x[/THINK][TOOL_CALLS]f[ARGS]{"b": 2}')
    assert not matcher(g, "text") and not matcher(g, '[TOOL_CALLS]g[ARGS]{}') and not matcher(g, "[THINK]x")
    g = nemochonk_grammar.answer_grammar(None, marks, [("f", None), ("g", None)])  # (tool_choice required)
    assert matcher(g, '[THINK]x[/THINK][TOOL_CALLS]g[ARGS]{}[TOOL_CALLS]f[ARGS]{"x": [1]}') and not matcher(g, "{}")
    g = nemochonk_grammar.answer_grammar(("choice", ["yes", "no"]), marks, [])
    assert matcher(g, "yes") and matcher(g, "[THINK]x[/THINK]yes") and not matcher(g, "[THINK]yes")


def test_thinking_off_reasons_unseen(matcher):
    """The model has no answer without reasoning: with thinking off a format or a forced call allows it, and the parser
    leaves it out."""
    m = models.of("nemochonk")
    for spec, choice, answer in ((("json", None), ("auto", None), '{"a": 1}'), (None, ("required", None), "[TOOL_CALLS]f[ARGS]{}"),
                                 (None, ("named", "f"), "[TOOL_CALLS]f[ARGS]{}")):
        g, after = m.grammar(spec, choice, [TOOL], False, SMALL.__getitem__)
        assert after is None and matcher(g, answer) and matcher(g, "[THINK]so[/THINK]" + answer)
        assert m.force(choice, False, SMALL.__getitem__, list) is None
    p = NemoChonkParser(False, [TOOL])
    assert p.feed('[THINK]so[/THINK]{"a": 1}') + p.finish() == [("content", '{"a": 1}')]


# ------------------------------------------------------------ the release's directory


def test_release_directory(tmp_path, monkeypatch):
    import base64
    import json

    from qjet import checkpoints, paths

    monkeypatch.setattr(paths, "HF_HUB", tmp_path / "hub")
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    snap = tmp_path / "hub" / ("models--" + checkpoints.NEMOCHONK[0].replace("/", "--")) / "snapshots" / checkpoints.NEMOCHONK[1]
    snap.mkdir(parents=True)
    (snap / "params.json").write_text(json.dumps({"hybrid_layer_pattern": "M-", "gdp": {}}))
    vocab = [{"token_bytes": base64.b64encode(bytes([b])).decode()} for b in range(256)]
    (snap / "tekken.json").write_text(json.dumps({
        "config": {"pattern": ".+", "default_vocab_size": 276, "default_num_special_tokens": 20}, "vocab": vocab,
        "special_tokens": [{"rank": 1, "token_str": "<s>"}, {"rank": 2, "token_str": "</s>"}]}))
    (snap / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "c-1.safetensors"}}))
    with pytest.raises(FileNotFoundError, match="completely"):
        paths.engine_target("nemochonk")
    (snap / "c-1.safetensors").write_bytes(b"")
    out = paths.engine_target("nemochonk")
    assert out == paths.engine_target(str(snap)) and out.parent == tmp_path / "qjet/nemochonk"  # (made once)
    assert paths.model_type("nemochonk") == paths.model_type(str(snap)) == "nemochonk"
    assert paths.engine_source("nemochonk") == str(snap)
    cfg = json.loads((out / "tokenizer_config.json").read_text())
    assert cfg["bos_token"] == "<s>" and "[MODEL_SETTINGS]" in cfg["chat_template"]
    assert json.loads((out / "generation_config.json").read_text())["eos_token_id"] == 2
