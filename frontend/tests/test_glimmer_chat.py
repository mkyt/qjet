"""Muse Glimmer's output parser (models/muse_glimmer_chat.py): outputs as the model writes them (greedy, PU-9's probe)."""

import pathlib
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from models.muse_glimmer_chat import GLIMMER_MARKS, GlimmerParser, forced_call, parse_output, with_empty_reasoning  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]

PLAIN = (" to=self<|message|>17*23 = 391.\n\nAnswer briefly: 391<|eom|><|start|>assistant to=user<|message|>391"
         "<|eot|>")
TOOL = (" to=self<|message|>Need call get_weather for Tokyo and Paris.<|eom|><|start|>assistant to=commentary"
        "<|message|>I'll check both.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
        '<atem:invoke name="get_weather">\n<atem:parameter name="city">Tokyo</atem:parameter>\n'
        '<atem:parameter name="days">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>'
        'assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n<atem:parameter name="days">2</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>")


def marked(text):
    for k, v in GLIMMER_MARKS.items():
        text = text.replace(k, v)
    return text


def stream(text, thinking=True, tools=None, step=1):
    p = GlimmerParser(thinking, tools, marked=True)
    events = []
    t = marked(text)
    for i in range(0, len(t), step):
        events += p.feed(t[i:i + step])
    events += p.finish()
    r = "".join(v for k, v in events if k == "reasoning")
    c = "".join(v for k, v in events if k == "content")
    return r, c, [v for k, v in events if k == "tool_call"]


def test_plain():
    assert parse_output(PLAIN) == ("17*23 = 391.\n\nAnswer briefly: 391", "391", [])
    for step in (1, 3, 1000):
        assert stream(PLAIN, step=step) == ("17*23 = 391.\n\nAnswer briefly: 391", "391", [])


def test_tools():
    r, c, calls = parse_output(TOOL, tools=TOOLS)
    assert r == "Need call get_weather for Tokyo and Paris."
    assert c == "I'll check both."
    assert calls == [{"name": "get_weather", "arguments": {"city": "Tokyo", "days": 2}},
                     {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}]
    assert stream(TOOL, tools=TOOLS, step=2) == (r, c, calls)


def test_tools_not_parsed():
    r, c, calls = parse_output(TOOL)  # (no tools: a message to a tool is content)
    assert calls == [] and c.startswith("I'll check both.\n\n<atem:function_calls>")


def test_no_thinking_drops_reasoning():
    assert stream(PLAIN, thinking=False) == ("", "391", [])


def test_text_markers_are_text():
    # The control tokens' strings written as text (not the tokens) stay in the content of a marked stream.
    p = GlimmerParser(True, None, marked=True)
    out = p.feed(marked(" to=user<|message|>") + "write <|eot|> literally" + marked("<|eot|>")) + p.finish()
    assert "".join(v for k, v in out if k == "content") == "write <|eot|> literally"


def test_cut_off():
    assert parse_output(" to=self<|message|>thinking...") == ("thinking...", "", [])
    # an incomplete call is text
    r, c, calls = parse_output(' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get', tools=TOOLS)
    assert calls == [] and c.startswith("<atem:function_calls>")


def test_several_answers_joined():
    r, c, _ = parse_output(" to=commentary<|message|>A <|eom|><|start|>assistant to=user<|message|> B<|eot|>")
    assert c == "A\n\nB"


def test_forced_call():
    assert forced_call("auto", None) is None
    assert forced_call("required", None) is None  # (a grammar: test_structured.py)
    assert forced_call("named", "a&b").endswith('<atem:invoke name="a&amp;b">\n')


def test_required_grammar():
    """tool_choice required: a message to one of the tools with a complete call, then anything."""
    import llguidance
    from server import Server
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tok = Tokenizer(models.BPE(vocab, [], byte_fallback=False))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t) for t in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>")])
    lltok = llguidance.LLTokenizer(tok.to_str(), eos_token=tok.token_to_id("<|eot|>"))

    def takes(grammar, text):  # (up to its <|eot|>, which the grammar must allow there)
        m, ids = llguidance.LLMatcher(lltok, grammar), tok.encode(text.removesuffix("<|eot|>")).ids
        return m.validate_tokens(ids) == len(ids) and m.consume_tokens(ids) and m.is_accepting()

    class Tok:
        def token_id(self, t):
            return tok.token_to_id(t)

    srv = object.__new__(Server)
    srv.tok, srv.engine = Tok(), types.SimpleNamespace(cfg={"model_type": "muse_glimmer"})
    tools = TOOLS + [{"type": "function", "function": {"name": "a&b", "parameters": {"type": "object"}}}]
    g = srv.constrain(lambda: None, ("required", None), tools, True)
    assert g["grammar_after"] == [tok.token_to_id("<|eom|>")] and srv.force(("required", None), True) is None
    assert srv.constrain(lambda: None, ("required", None), tools, False)["grammar_after"] is None
    assert srv.constrain(lambda: None, ("named", "a&b"), tools, True) is None
    g = g["grammar"]
    calls = TOOL[TOOL.index("<|start|>assistant to=get_weather"):]
    assert takes(g, calls)  # (two calls)
    one = calls[:calls.index("<|eom|>")]
    assert takes(g, one) and takes(g, one + "<|eom|><|start|>assistant to=user<|message|>Done.")
    assert takes(g, '<|start|>assistant to=a&b<|message|><atem:function_calls>\n<atem:invoke name="a&amp;b">\n'
                    "</atem:invoke>\n</atem:function_calls>")
    assert not takes(g, "<|start|>assistant to=user<|message|>42")
    assert not takes(g, "<|start|>assistant to=commentary<|message|>42")
    assert not takes(g, one.replace("</atem:function_calls>", ""))
    assert not takes(g, one.replace("to=get_weather", "to=a&b"))
    assert not takes(g, "")


def test_with_empty_reasoning():
    """Thinking off: each assistant turn of the history gets the empty reasoning the server generated it after."""
    E = "<|start|>assistant to=self<|message|><|eom|>"
    hist = ("<|start|>system<|message|>S<|eot|><|start|>user<|message|>Hi<|eot|>"
            "<|start|>assistant to=user<|message|>Hello<|eot|><|start|>user<|message|>Weather?<|eot|>"
            "<|start|>assistant to=commentary<|message|>Checking.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>call<|eot|><|start|>tool get_weather<|message|>sunny<|eot|>"
            "<|start|>assistant to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>Sunny.<|eot|>"
            "<|start|>user<|message|>Thanks<|eot|><|start|>assistant")
    want = ("<|start|>system<|message|>S<|eot|><|start|>user<|message|>Hi<|eot|>"
            + E + "<|start|>assistant to=user<|message|>Hello<|eot|><|start|>user<|message|>Weather?<|eot|>"
            + E + "<|start|>assistant to=commentary<|message|>Checking.<|eom|>"
            "<|start|>assistant to=get_weather<|message|>call<|eot|><|start|>tool get_weather<|message|>sunny<|eot|>"
            "<|start|>assistant to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>Sunny.<|eot|>"
            "<|start|>user<|message|>Thanks<|eot|><|start|>assistant")
    assert with_empty_reasoning(hist) == want
    assert with_empty_reasoning(want) == want
