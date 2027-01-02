"""Strict tools (`strict: true`): the grammars that hold a call to its tool's schema, in the call format of each model
(structured.py, models/*.py), checked with llguidance on a byte-level tokenizer: no GPU."""

import json
import pathlib
import sys

import llguidance
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models as hf_models, pre_tokenizers

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import models  # noqa: E402
import structured  # noqa: E402
from chat import parse_output, tool_schemas  # noqa: E402
from models.muse_glimmer_chat import parse_output as parse_glimmer  # noqa: E402

SPECIAL = ["<eos>", "<think>", "</think>", "<tool_call>", "</tool_call>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]",
           "<|start|>", "<|message|>", "<|eom|>"]
EDIT = {"type": "object", "properties": {
    "path": {"type": "string"}, "line": {"type": "integer"}, "mode": {"type": "string", "enum": ["insert", "replace"]},
    "tags": {"type": "array", "items": {"$ref": "#/$defs/tag"}}, "note": {"type": ["string", "null"]},
    "rev": {"type": "string", "pattern": "^[0-9a-f]+$"}, "kind": {"$ref": "#/$defs/tag"}},
    "required": ["path", "line"], "additionalProperties": False, "$defs": {"tag": {"type": "string", "enum": ["a", "7"]}}}
TOOLS = [{"type": "function", "function": {"name": "edit", "strict": True, "parameters": EDIT}},
         {"type": "function", "function": {"name": "ls", "parameters": {"type": "object", "properties": {}}}}]


def make_tokenizer():
    t = Tokenizer(hf_models.BPE({c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, []))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in SPECIAL])
    return t


TOK = make_tokenizer()
LL = llguidance.LLTokenizer(TOK.to_str(), eos_token=TOK.token_to_id("<eos>"))


def accepts(grammar, text):
    """Whether text is a whole output of the grammar."""
    ids = TOK.encode(text, add_special_tokens=False).ids
    m = llguidance.LLMatcher(LL, grammar)
    assert not m.is_error(), m.get_error()
    return m.validate_tokens(ids) == len(ids) and m.consume_tokens(ids) and m.is_accepting()


def grammar(arch, choice=("auto", None), spec=None, thinking=False, strict=("edit",), single=False, tools=TOOLS):
    return models.of(arch).grammar(spec, choice, tools, thinking, TOK.token_to_id, set(strict), single)


def qwen(name, *params):
    return f"\n<function={name}>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params) + "</function>\n</tool_call>"


GOOD = [("path", "a.py"), ("line", "3")]


def test_strict_names():
    assert structured.strict_names(TOOLS) == {"edit"}
    assert structured.strict_names([{"name": "a", "strict": True, "input_schema": {}}, {"name": "b", "strict": "yes"}]) == {"a"}
    assert structured.strict_names([{"type": "namespace", "name": "n", "tools": [
        {"type": "function", "name": "c", "strict": True}]}]) == {"c"}
    assert structured.strict_names(None) == set()


def test_no_strict_tool_no_grammar():
    for arch in ("qwen3_5", "qwen4_moe", "nemochonk", "muse_glimmer"):
        assert grammar(arch, strict=()) is None
    assert grammar("qwen3_5", ("named", "ls")) is None  # (a tool that is not strict: force()'s)


def test_auto_starts_at_the_call():
    call, end = TOK.token_to_id("<tool_call>"), TOK.token_to_id("</think>")
    assert grammar("qwen3_5")[1] == [call] and grammar("qwen3_5", thinking=True)[1] == [end, call]
    assert grammar("nemochonk", thinking=True)[1] == [TOK.token_to_id("[TOOL_CALLS]")]


@pytest.mark.parametrize("params, ok", [
    (GOOD, True),
    ([("path", "größe\n</function>\n <b>x</b>"), ("line", "-3")], True),
    ([("path", ""), ("line", "3")], True),
    (GOOD + [("mode", "insert"), ("tags", '["a", "7"]'), ("note", "null"), ("rev", "0af"), ("kind", "7")], True),
    (GOOD + [("rev", "0af")], True),
    ([("path", "a.py")], False),                      # a required parameter is missing
    ([("path", "a.py"), ("line", "three")], False),
    ([("path", "a.py"), ("line", '"3"')], False),
    (GOOD + [("mode", "append")], False),
    (GOOD + [("tags", '["b"]')], False),
    (GOOD + [("rev", "xyz")], False),
    (GOOD + [("other", "1")], False),
    (GOOD + [("line", "4")], False),                  # twice
])
def test_qwen_arguments(params, ok):
    g, _ = grammar("qwen3_5")
    text = qwen("edit", *params)
    assert accepts(g, text) == ok
    if ok:
        _, _, calls = parse_output("<tool_call>" + text, False, TOOLS)
        args = calls[0]["arguments"]
        assert list(args) == [k for k, _ in params] and args["path"] == params[0][1] and isinstance(args["line"], int)
        assert args.get("kind", "7") == "7"  # (a string by its reference, though it reads as a number)


def test_qwen_calls():
    g, _ = grammar("qwen3_5")
    good, free = qwen("edit", *GOOD), qwen("ls", ("anything", "x"))
    assert accepts(g, good + "\n<tool_call>" + free) and accepts(g, free)
    assert not accepts(g, qwen("rm")) and not accepts(g, good + "Done.")
    assert not accepts(grammar("qwen3_5", single=True)[0], good + "\n<tool_call>" + good)
    g, after = grammar("qwen3_5", ("required", None), thinking=True)
    assert after == [TOK.token_to_id("</think>")]
    assert accepts(g, "\n\n<tool_call>" + good + "\n<tool_call>" + free) and not accepts(g, "Sure.<tool_call>" + good)
    g, after = grammar("qwen3_5", ("named", "edit"))
    assert after is None and accepts(g, "<tool_call>" + good) and not accepts(g, "<tool_call>" + free)
    assert not accepts(g, "<tool_call>" + good + "\n<tool_call>" + good)


def test_qwen_with_a_format():
    g, after = grammar("qwen3_5", spec=("json", None))
    assert after is None and accepts(g, '{"a": 1}') and accepts(g, "<tool_call>" + qwen("edit", *GOOD))
    assert not accepts(g, "<tool_call>" + qwen("edit"))


def test_nemochonk():
    g, _ = grammar("nemochonk")
    good, bad = json.dumps({"path": "a", "line": 3, "kind": "7"}), json.dumps({"path": "a"})
    assert accepts(g, f"edit[ARGS]{good}[TOOL_CALLS]ls[ARGS]" + "{}") and not accepts(g, f"edit[ARGS]{bad}")
    assert not accepts(grammar("nemochonk", single=True)[0], f"edit[ARGS]{good}[TOOL_CALLS]edit[ARGS]{good}")
    g, after = grammar("nemochonk", ("named", "edit"), thinking=True)
    assert after is None and accepts(g, f"[THINK]hm[/THINK][TOOL_CALLS]edit[ARGS]{good}")
    assert not accepts(g, f"[TOOL_CALLS]edit[ARGS]{bad}")
    assert accepts(grammar("nemochonk", ("required", None))[0], f"[TOOL_CALLS]edit[ARGS]{good}")


def glimmer(name, *params):
    return (f'<|start|>assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
            + "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params) + "</atem:invoke>\n</atem:function_calls>")


def test_glimmer():
    good, note = glimmer("edit", *GOOD), "<|start|>assistant to=commentary<|message|>Editing.<|eom|>"
    g, after = grammar("muse_glimmer", thinking=True)
    assert after == [TOK.token_to_id("<|eom|>")]
    for text in (good, note + good, good + "<|eom|>" + glimmer("ls", ("x", "1")), "<|start|>assistant to=user<|message|>Hi",
                 note + "<|start|>assistant to=user<|message|>Hi"):
        assert accepts(g, text)
    assert not accepts(g, glimmer("edit")) and not accepts(g, glimmer("rm"))
    _, _, calls = parse_glimmer(good, True, TOOLS)
    assert calls == [{"name": "edit", "arguments": {"path": "a.py", "line": 3}}]
    g, _ = grammar("muse_glimmer", ("required", None))
    assert accepts(g, good) and accepts(g, good + "<|eom|>" + good) and not accepts(g, "<|start|>assistant to=user<|message|>Hi")
    assert not accepts(g, note + good)  # (a model that would rather refuse repeats its note until max_tokens)
    g, _ = grammar("muse_glimmer", ("named", "edit"))
    assert accepts(g, good) and not accepts(g, good + "<|eom|>" + good) and not accepts(g, note + good)
    g, _ = grammar("muse_glimmer", spec=("json", None))
    assert accepts(g, good) and accepts(g, note + good) and accepts(g, '<|start|>assistant to=user<|message|>{"a": 1}') and not accepts(g, glimmer("edit"))


@pytest.mark.parametrize("schema", [
    {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["b"]},
    {"type": "object", "properties": {"a": {"type": "nonsense"}}}, "object",
    {"type": "object", "properties": {"a": {"type": "string", "pattern": "(["}}}])
def test_bad_schemas(schema):
    tools = [{"type": "function", "function": {"name": "edit", "strict": True, "parameters": schema}}]
    with pytest.raises(ValueError):
        grammar("qwen3_5", tools=tools)


@pytest.mark.parametrize("pattern, good, bad", [("^[a-z]+$", "abc", "ab1"), ("[0-9]", "a1b", "abc"), ("^a/b", "a/bc", "xa/b"),
                                               (r"\$$", "x$", "$x")])
def test_patterns(pattern, good, bad):
    tools = [{"type": "function", "function": {"name": "edit", "parameters": {
        "type": "object", "properties": {"a": {"type": "string", "pattern": pattern}}}}}]
    g, _ = grammar("qwen3_5", tools=tools)
    assert accepts(g, qwen("edit", ("a", good))) and not accepts(g, qwen("edit", ("a", bad)))


def test_references_resolve():
    assert tool_schemas(TOOLS)["edit"]["kind"] == {"type": "string", "enum": ["a", "7"]}
