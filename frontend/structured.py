"""Structured output (docs/architecture.md §12): a request's output format as an llguidance grammar.

The API server reads the format (OpenAI's response_format, the Responses API's text.format, vLLM's structured_outputs,
Anthropic's output_format / output_config.format) into a spec, makes the grammar and checks it (an error is the
client's: 400). The engine process (worker.py) matches the output against it and masks the logits of each verify row
with what the grammar allows there.

The grammars here are those of an output format and of Qwen's tool calls (the models' default chat format, models/base.py);
Muse Glimmer's and NemoChonk's are in models/FAMILY_grammar.py.

Specs: ("json", schema or None for any JSON object), ("regex", pattern), ("choice", [strings]), ("grammar", Lark or
GBNF text).
"""

import json
import re

import llguidance
from llguidance.gbnf_to_lark import gbnf_to_lark

from chat import resolve_ref, schema_types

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


# ---------------------------------------------------------------- tool calls (strict: arguments that follow the schema)


def strict_names(tools):
    """The names of a request's tools with `strict: true` (OpenAI chat: in "function"; Responses, its namespaces and
    Anthropic: in the tool)."""
    out = set()
    for t in tools if isinstance(tools, list) else []:
        if not isinstance(t, dict):
            continue
        fn = t["function"] if isinstance(t.get("function"), dict) else t
        if fn.get("strict") is True and isinstance(fn.get("name"), str):
            out.add(fn["name"])
        if t.get("type") == "namespace":
            out |= strict_names(t.get("tools"))
    return out


def tool_list(tools, strict, name=None):
    """[(name, JSON schema of its arguments, or None: free)] of OpenAI-style tools (name: that tool only)."""
    out = []
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if isinstance(fn, dict) and fn.get("name") and name in (None, fn["name"]):
            out.append((fn["name"], (fn.get("parameters") or {"type": "object"}) if fn["name"] in strict else None))
    return out


def lit(text):
    return json.dumps(text, ensure_ascii=False)


def json_rule(schema, root=None):
    """%json of a schema; root: the schema whose definitions its references mean."""
    schema = {k: v for k, v in (root or {}).items() if k in ("$defs", "definitions")} | dict(schema)
    schema["x-guidance"] = dict(JSON_OPTIONS, **(schema.get("x-guidance") or {}))
    return "%json " + json.dumps(schema, ensure_ascii=False)


def tagged_args(tool, schema, prefix, opening, closing):
    """(the right side of a rule for a call's arguments, the rules it uses) in a format with a tag around each value
    (opening(name), closing): the parameters in the schema's order, the optional ones left out or not. Strings are written
    as they are (one of `enum`, matching `pattern`, else any text), other types as JSON of the parameter's schema."""
    if not isinstance(schema, dict):
        raise ValueError(f"tool {tool!r}: parameters must be a JSON schema object")
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    if missing := [r for r in required if r not in props]:
        raise ValueError(f"tool {tool!r}: strict needs the required parameter {missing[0]!r} in properties")
    parts, rules = [], ""
    for j, (name, sub) in enumerate(props.items()):
        r = f"{prefix}_{j}"
        sub = resolve_ref(sub, schema) if isinstance(sub, dict) else {}
        types = schema_types(sub)
        values = [sub["const"]] if "const" in sub else sub.get("enum")
        if values and all(isinstance(v, str) for v in values):
            rules += f"{r}: ({' | '.join(lit(v) for v in values)}) {lit(closing)}\n"
        elif not types or "string" in types:  # (a union with strings: any text is one)
            pattern = sub.get("pattern") if types == {"string"} else None
            text = pattern_regex(pattern) if isinstance(pattern, str) else "(.|\\n)*"
            rules += f"{r}[suffix={lit(closing)}]: /{text}/\n"
        else:
            rules += f"{r}: {r}_v {lit(closing)}\n{r}_v: {json_rule(sub, schema)}\n"
        part = f"{lit(opening(name))} {r}"
        parts.append(part if name in required else f"({part})?")
    return " ".join(parts), rules


def pattern_regex(pattern):
    """A JSON schema's pattern (found anywhere in the string) as a regex of the whole string, in a Lark /.../."""
    body = pattern.replace("\\/", "/").replace("/", "\\/")
    head, body = ("", body[1:]) if body.startswith("^") else ("(.|\\n)*", body)
    ends = re.search(r"(?<!\\)(\\\\)*\$$", body)
    return f"{head}({body[:-1] if ends else body}){'' if ends else '(.|\\n)*'}"


def call_rules(tools, opening, args_end, param_open, param_close):
    """(the rule names of the tools' calls, the rules): opening(name), the arguments and args_end; a tool without a schema
    takes any text."""
    rules = ""
    for i, (name, schema) in enumerate(tools):
        if schema is None:
            rules += f"call_{i}: {lit(opening(name))} /(.|\\n)*/\n"
            continue
        args, more = tagged_args(name, schema, f"arg_{i}", param_open, param_close)
        rules += f"call_{i}: {lit(opening(name))} {args} {lit(args_end)}\n{more}"
    return " | ".join(f"call_{i}" for i in range(len(tools))), rules


def qwen_calls(marks, tools, single=False, opened=False):
    """(the right side of a rule, its rules) for Qwen's tool calls of `tools` (tool_list): one or more (single: one).
    marks: the ids of <tool_call>, </tool_call>. opened: the first <tool_call> is out already."""
    a, b = marks
    ways, rules = call_rules(tools, lambda n: f"\n<function={n}>\n", "</function>\n",
                             lambda n: f"<parameter={n}>\n", "\n</parameter>\n")
    rules += f"one_call: ({ways}) <[{b}]>\n"
    more = "" if single else f' ("\\n" <[{a}]> one_call)*'
    return ("" if opened else f"<[{a}]> ") + "one_call" + more, rules


def qwen_calls_grammar(marks, tools, single=False, opened=False, lead_ws=False):
    """The grammar of an answer that is tool calls (qwen_calls)."""
    out, rules = qwen_calls(marks, tools, single, opened)
    lead = f"/[ \\t\\r\\n]{{0,{LEAD_WS_MAX}}}/ " if lead_ws else ""
    return checked(f"start: {lead}{out}\n{rules}")


def grammar(spec, lead_ws=False, calls=None, tools=None, single=False):
    """The llguidance grammar of a spec. lead_ws: whitespace may come first (after the reasoning, the template's blank
    line). calls: (id of <tool_call>, id of </tool_call>) when the model may call tools instead (tool_choice auto):
    the output is then the format or tool calls. tools (tool_list) and single: the calls follow those tools' schemas
    (strict). Raises ValueError for a format llguidance cannot take."""
    out, rules = format_rule(spec)
    lead = f"/[ \\t\\r\\n]{{0,{LEAD_WS_MAX}}}/ " if lead_ws else ""
    lark = ("start: " + lead + "body\n"
            + "body: out" + (" | calls" if calls else "") + "\n"
            + "out: " + out + "\n")
    if calls and tools:
        may, more = qwen_calls(calls, tools, single)
        lark += f"calls: {may}\n{more}"
    elif calls:
        a, b = calls
        lark += f"calls: <[{a}]> (<[{a}]> | <[{b}]> | /(.|\\n)+/)*\n"
    return checked(lark + rules)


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
