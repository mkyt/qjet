"""Structured output (docs/architecture.md §12): a request's output format as an llguidance grammar.

The API server reads the format (OpenAI's response_format, the Responses API's text.format, vLLM's structured_outputs,
Anthropic's output_format / output_config.format) into a spec, makes the grammar and checks it (an error is the
client's: 400). The engine process (worker.py) matches the output against it and masks the logits of each verify row
with what the grammar allows there.

Specs: ("json", schema or None for any JSON object), ("regex", pattern), ("choice", [strings]), ("grammar", Lark or
GBNF text).
"""

import html
import json
import re

import llguidance
from llguidance.gbnf_to_lark import gbnf_to_lark

# JSON: any whitespace between the tokens (the model's own layout, as vLLM's guidance backend), at most this much in a
# row (a model that only writes newlines would fill max_tokens with them).
JSON_OPTIONS = {"whitespace_flexible": True, "whitespace_pattern": r"[ \t\n\r]{0,32}"}
LEAD_WS_MAX = 32  # whitespace before the format (after the reasoning): bounded for the same reason


def _json_spec(schema, what):
    if schema is None:
        return ("json", None)
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except ValueError:
            raise ValueError(f"{what}: the schema is not valid JSON") from None
    if not isinstance(schema, dict):
        raise ValueError(f"{what}: the schema must be a JSON object")
    return ("json", schema)


def _openai_format(fmt, what, nested):
    """response_format (chat: {"type", "json_schema": {"name", "schema", "strict"}}) or text.format (Responses:
    {"type", "name", "schema", "strict"}; nested=False)."""
    if fmt is None:
        return None
    if not isinstance(fmt, dict):
        raise ValueError(f"{what}: an object is required")
    kind = fmt.get("type")
    if kind in (None, "text"):
        return None
    if kind == "json_object":
        return ("json", None)
    if kind == "json_schema":
        js = fmt.get("json_schema") if nested else fmt
        if not isinstance(js, dict):
            raise ValueError(f"{what}: json_schema is required")
        return _json_spec(js.get("schema"), what)
    raise ValueError(f"{what}: unknown type {kind!r}")


def _vllm_format(so):
    """vLLM's structured_outputs: one of json, regex, choice, grammar, json_object."""
    if so is None:
        return None
    if not isinstance(so, dict):
        raise ValueError("structured_outputs: an object is required")
    given = [k for k in ("json", "regex", "choice", "grammar", "json_object") if so.get(k) not in (None, False)]
    unknown = [k for k in ("structural_tag",) if so.get(k) is not None]
    if unknown:
        raise ValueError(f"structured_outputs: {unknown[0]} is not supported")
    if not given:
        return None
    if len(given) > 1:
        raise ValueError(f"structured_outputs: only one of {', '.join(given)} may be given")
    k = given[0]
    v = so[k]
    if k == "json":
        return _json_spec(v, "structured_outputs.json")
    if k == "json_object":
        return ("json", None)
    if k == "choice":
        if not isinstance(v, list) or not v or not all(isinstance(c, str) and c for c in v):
            raise ValueError("structured_outputs.choice: a list of non-empty strings is required")
        return ("choice", v)
    if not isinstance(v, str) or not v:
        raise ValueError(f"structured_outputs.{k}: a string is required")
    return (k, v)


def chat_format(body):
    """The output format of a chat or completions request (OpenAI response_format or vLLM structured_outputs)."""
    a = _openai_format(body.get("response_format"), "response_format", nested=True)
    b = _vllm_format(body.get("structured_outputs"))
    if a and b:
        raise ValueError("give either response_format or structured_outputs, not both")
    return a or b


def responses_format(body):
    text = body.get("text")
    if text is None:
        return None
    if not isinstance(text, dict):
        raise ValueError("text: an object is required")
    return _openai_format(text.get("format"), "text.format", nested=False)


def anthropic_format(body):
    """Anthropic's structured outputs: output_config.format, or output_format (the beta's name)
    ({"type": "json_schema", "schema": {...}})."""
    cfg = body.get("output_config")
    fmt = cfg.get("format") if isinstance(cfg, dict) else None
    if fmt is None:
        fmt = body.get("output_format")
    if fmt is None:
        return None
    if not isinstance(fmt, dict) or fmt.get("type") != "json_schema" or not isinstance(fmt.get("schema"), dict):
        raise ValueError("output_config.format: {\"type\": \"json_schema\", \"schema\": {...}} is required")
    return ("json", fmt["schema"])


def checked(lark):
    """The llguidance grammar of a Lark text; ValueError when llguidance cannot take it."""
    g = llguidance.LLMatcher.grammar_from_lark(lark)
    failed, msgs = llguidance.LLMatcher.validate_grammar_with_warnings(g)
    if failed:
        raise ValueError(f"the output format cannot be used: {msgs[0]}")
    return g


def nemochonk_grammar(spec, marks, thinking, names):
    """The grammar of a NemoChonk answer from its first token: (thinking) the reasoning if the model opens one, then the
    format or calls of the tools `names`; spec None: calls only. marks: the ids of [THINK], [/THINK], [TOOL_CALLS],
    [ARGS]."""
    think, end, call, args = marks
    out, rules = format_rule(spec) if spec else (None, "")
    ways = (["out"] if spec else []) + (["call+"] if names else [])
    lark = f"start: {'think? ' if thinking else ''}/[ \\t\\r\\n]{{0,{LEAD_WS_MAX}}}/ ({' | '.join(ways)})\n"
    if thinking:
        lark += f"think: <[{think}]> /(.|\\n)*/ <[{end}]>\n"
    if names:
        lark += (f"call: <[{call}]> ({' | '.join(json.dumps(n, ensure_ascii=False) for n in names)}) <[{args}]> args\n"
                 + 'args: %json {"type": "object"}\n')
    if spec:
        lark += "out: " + out + "\n"
    return checked(lark + rules)


def glimmer_calls_grammar(marks, names):
    """The grammar of Muse Glimmer's messages after the reasoning when a call is required: a message to one of the tools
    `names` with a complete call of it, then anything (more calls: the output parser takes them). marks: the ids of
    <|start|>, <|message|>, <|eom|>."""
    start, message, eom = marks
    ways = []
    for n in names:
        to = json.dumps("assistant to=" + n, ensure_ascii=False)
        head = json.dumps(f'<atem:function_calls>\n<atem:invoke name="{html.escape(n, quote=True)}">\n',
                          ensure_ascii=False)
        ways.append(f"{to} <[{message}]> {head}")
    return checked(f"start: <[{start}]> ({' | '.join(ways)}) rest (<[{eom}]> more*)?\n"
                   + "rest: /(.|\\n)*<\\/atem:invoke>\\n<\\/atem:function_calls>/\n"
                   + f"more: <[{start}]> | <[{message}]> | <[{eom}]> | /(.|\\n)+/\n")


def grammar(spec, lead_ws=False, calls=None, glimmer=None):
    """The llguidance grammar of a spec. lead_ws: whitespace may come first (after the reasoning, the template's blank
    line). calls: (id of <tool_call>, id of </tool_call>) when the model may call tools instead (tool_choice auto):
    the output is then the format or tool calls. glimmer: ((ids of <|start|>, <|message|>, <|eom|>), calls) for Muse
    Glimmer's messages after the reasoning: a message to the user with the format, or (calls) messages to tools.
    Raises ValueError for a format llguidance cannot take."""
    out, rules = format_rule(spec)
    lead = f"/[ \\t\\r\\n]{{0,{LEAD_WS_MAX}}}/ " if lead_ws else ""
    if glimmer:
        (start, message, eom), may_call = glimmer
        lark = ("start: answer" + (" | calls" if may_call else "") + "\n"
                + f'answer: <[{start}]> "assistant to=user" <[{message}]> out\n'
                + "out: " + out + "\n")
        if may_call:  # (a message to another recipient, then anything: the output parser takes the calls)
            lark += f'calls: <[{start}]> "assistant to=" (<[{start}]> | <[{message}]> | <[{eom}]> | /(.|\\n)+/)*\n'
    else:
        lark = ("start: " + lead + "body\n"
                + "body: out" + (" | calls" if calls else "") + "\n"
                + "out: " + out + "\n")
        if calls:
            a, b = calls
            lark += f"calls: <[{a}]> (<[{a}]> | <[{b}]> | /(.|\\n)+/)*\n"
    lark += rules
    return checked(lark)


def format_rule(spec):
    """(the right side of a Lark rule for a spec, the rules it uses)."""
    kind, v = spec
    rules = ""
    if kind == "json":
        schema = {"type": "object"} if v is None else dict(v)
        schema["x-guidance"] = dict(JSON_OPTIONS, **(schema.get("x-guidance") or {}))
        out = "%json " + json.dumps(schema, ensure_ascii=False)
    elif kind == "regex":
        out = "/" + v.replace("/", "\\/") + "/"
    elif kind == "choice":
        out = " | ".join(json.dumps(c, ensure_ascii=False) for c in v)
    else:  # Lark as llguidance reads it, or GBNF (xgrammar's grammars): its start rule becomes user_start
        text = gbnf_to_lark(v) if "::=" in v else v
        text = re.sub(r"(?m)^%llguidance \{\}$", "", text)  # (gbnf_to_lark's header: no options)
        rules, n = re.subn(r"(?m)^(\s*)start(\s*):", r"\1user_start\2:", text)
        if n != 1:
            raise ValueError("structured_outputs.grammar: one start rule is required")
        out = "user_start"
    return out, rules
