"""Muse Glimmer's output as llguidance grammars (structured.py): its messages after the reasoning, with an output format or
calls of the tools. marks: the ids of <|start|>, <|message|>, <|eom|>."""

import html
import json

import structured


def calls(marks, tools, single=False, notes=True):
    """(the right side of a rule, its rules) for Muse Glimmer's messages to tools: (notes) notes to the user or itself
    first, then one or more calls (single: one). marks: the ids of <|start|>, <|message|>, <|eom|>."""
    start, message, eom = marks
    ways, rules = structured.call_rules(
        tools, lambda n: f'<atem:function_calls>\n<atem:invoke name="{html.escape(n, quote=True)}">\n',
        "</atem:invoke>\n</atem:function_calls>", lambda n: f'<atem:parameter name="{html.escape(n, quote=True)}">',
        "</atem:parameter>\n")
    to = " | ".join(f"{structured.lit('assistant to=' + n)} <[{message}]> call_{i}" for i, (n, _) in enumerate(tools))
    rules += f"one_call: <[{start}]> ({to})\n"
    if notes:
        rules += f'note: <[{start}]> ("assistant to=commentary" | "assistant to=self") <[{message}]> /(.|\\n)*/ <[{eom}]>\n'
    return ("note* " if notes else "") + "one_call" + ("" if single else f" (<[{eom}]> one_call)*"), rules


def strict_grammar(marks, tools, single=False, may_answer=False):
    """The grammar of Muse Glimmer's messages after the reasoning with strict tools: calls, or (may_answer) notes, then
    calls or an answer. A required call comes at once, as in required_grammar: a model that would rather refuse
    repeats its note until max_tokens."""
    start, message, _ = marks
    out, rules = calls(marks, tools, single, notes=may_answer)
    if may_answer:
        rules += f'calls: {out}\nanswer: <[{start}]> "assistant to=user" <[{message}]> /(.|\\n)*/\n'
        out = "calls | note* answer"
    return structured.checked(f"start: {out}\n{rules}")


def required_grammar(marks, names):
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
    return structured.checked(f"start: <[{start}]> ({' | '.join(ways)}) rest (<[{eom}]> more*)?\n"
                   + "rest: /(.|\\n)*<\\/atem:invoke>\\n<\\/atem:function_calls>/\n"
                   + f"more: <[{start}]> | <[{message}]> | <[{eom}]> | /(.|\\n)+/\n")


def answer_grammar(spec, marks, may_call=False, tools=None, single=False):
    """The grammar of the messages after the reasoning with an output format (structured.py's spec): a message to the user
    in it, or (may_call) messages to tools. tools (structured.tool_list) and single: the calls follow those tools' schemas
    (strict)."""
    start, message, eom = marks
    out, rules = structured.format_rule(spec)
    lark = ("start: answer" + (" | calls" if may_call else "") + "\n"
            + f'answer: <[{start}]> "assistant to=user" <[{message}]> out\n'
            + "out: " + out + "\n")
    if may_call and tools:
        may, more = calls(marks, tools, single)
        lark += f"calls: {may}\n{more}"
    elif may_call:  # (a message to another recipient, then anything: the output parser takes the calls)
        lark += f'calls: <[{start}]> "assistant to=" (<[{start}]> | <[{message}]> | <[{eom}]> | /(.|\\n)+/)*\n'
    return structured.checked(lark + rules)
