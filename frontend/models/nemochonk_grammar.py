"""NemoChonk's output as llguidance grammars (structured.py): the reasoning if the model opens one, then an output format or
calls of the tools."""

import structured


def calls_grammar(marks, tools, single=False):
    """The grammar of a NemoChonk answer after its first [TOOL_CALLS]. marks as in answer_grammar."""
    call, args = marks[2:]
    ways, rules = _calls(tools, args)
    return structured.checked(f"start: one_call{'' if single else f' (<[{call}]> one_call)*'}\none_call: {ways}\n{rules}")


def _calls(tools, args):
    ways = " | ".join(f"{structured.lit(n)} <[{args}]> args_{i}" for i, (n, _) in enumerate(tools))
    return ways, "".join(f"args_{i}: {structured.json_rule(s or {'type': 'object'})}\n" for i, (_, s) in enumerate(tools))


def answer_grammar(spec, marks, tools):
    """The grammar of a NemoChonk answer from its first token: the reasoning if the model opens one, then the format or
    calls of `tools` (tool_list); spec None: calls only. marks: the ids of [THINK], [/THINK], [TOOL_CALLS], [ARGS]."""
    think, end, call, args = marks
    out, rules = structured.format_rule(spec) if spec else (None, "")
    ways = (["out"] if spec else []) + (["call+"] if tools else [])
    lark = (f"start: think? /[ \\t\\r\\n]{{0,{structured.LEAD_WS_MAX}}}/ ({' | '.join(ways)})\n"
            + f"think: <[{think}]> /(.|\\n)*/ <[{end}]>\n")
    if tools:
        one, more = _calls(tools, args)
        lark += f"call: <[{call}]> ({one})\n" + more
    if spec:
        lark += "out: " + out + "\n"
    return structured.checked(lark + rules)
