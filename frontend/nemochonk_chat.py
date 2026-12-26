"""NemoChonk's (Mistral 5 Nano's) chat format on the server's side: the output parser, the forced start of a tool call,
the reasoning efforts. The prompt side is reference/qwen27b/templates/nemochonk.jinja.

The output is text with control tokens: the model opens its reasoning itself, `[THINK]...[/THINK]` (it may answer
without one), and writes a call as `[TOOL_CALLS]NAME[ARGS]{json}`, up to the next control token or the end of the turn.
A turn ends with its calls. Forced to call without reasoning (tool_choice), the model may open its reasoning after the
call and then answer: that is dropped.
"""

import json
import re

from chat import _partial_suffix

THINK, THINK_END, CALL, ARGS = "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
# The control tokens as one private-use character each in the server's detokenized text (chat.MARKS' role).
NEMOCHONK_MARKS = {THINK: "\U0010ffe3", THINK_END: "\U0010ffe4", CALL: "\U0010ffe5", ARGS: "\U0010ffe6"}
_UNMARK = {v: k for k, v in NEMOCHONK_MARKS.items()}
_MARKED = re.compile("|".join(_UNMARK))
# reasoning_effort of a request -> the model's (low, high, max; the release's default is high).
NEMOCHONK_EFFORT = {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}


def unmark(text):
    return _MARKED.sub(lambda m: _UNMARK[m.group()], text) if text else text


def forced_call(mode, name):
    """The start of the call a tool_choice forces (None: none)."""
    return CALL if mode == "required" else f"{CALL}{name}{ARGS}" if mode == "named" else None


class NemoChonkParser:
    """chat.OutputParser's events: ("reasoning", text), ("content", text), ("tool_call", {"name", "arguments"}). tools
    None: calls are text. thinking False: the reasoning is not reported. A call that is not a name and one JSON object is
    text as written. marked: the control tokens are NEMOCHONK_MARKS, else their strings (tests)."""

    def __init__(self, thinking, tools=None, marked=False):
        m = NEMOCHONK_MARKS if marked else {k: k for k in NEMOCHONK_MARKS}
        self.think, self.end, self.call, self.args = m[THINK], m[THINK_END], m[CALL], m[ARGS]
        self.out = unmark if marked else (lambda t: t)
        self.thinking, self.tools = thinking, tools is not None
        self.buf, self.mode = "", "content"   # content, reasoning, call
        self.held = {}                        # trailing whitespace of a kind, kept until more text comes
        self.ncalls = 0
        self.over = False                     # reasoning after a call: the turn was over

    def _emit(self, kind, text, events):
        """Text without the kind's leading and trailing whitespace."""
        if self.over or (kind == "reasoning" and not self.thinking):
            return
        text = self.out(text)
        if kind not in self.held:
            text = text.lstrip()
            if not text:
                return
        else:
            text = self.held[kind] + text
        cut = len(text.rstrip())
        self.held[kind] = text[cut:]
        if cut:
            events.append((kind, text[:cut]))

    def _next(self, marks):
        """(position, mark) of the first of marks in buf, or None."""
        return min(((self.buf.find(k), k) for k in marks if k in self.buf), default=None)

    def feed(self, text):
        self.buf += text
        events = []
        while self.buf:
            if self.mode == "call":  # (whole calls only: they are checked at their end)
                hit = self._next_call()
                if hit is None:
                    break
                self._end_call(self.buf[:hit], events)
                self.buf, self.mode = self.buf[hit:], "content"
                continue
            marks = (self.end,) if self.mode == "reasoning" else (self.think, self.end) + ((self.call,) if self.tools else ())
            hit = self._next(marks)
            if hit is None:
                n = len(self.buf) - max(_partial_suffix(self.buf, k) for k in marks)
                self._emit(self.mode, self.buf[:n], events)
                self.buf = self.buf[n:]
                break
            i, k = hit
            self._emit(self.mode, self.buf[:i], events)
            self.buf = self.buf[i + len(k):]
            self.mode = {self.think: "reasoning", self.end: "content", self.call: "call"}[k]
            self.over |= k == self.think and self.ncalls > 0
        return events

    def _next_call(self):
        """Where the call in buf ends: the next [TOOL_CALLS] or [THINK] outside its JSON strings (None: not yet)."""
        text, i = self.buf, self.buf.find(self.args)
        if i < 0:
            return None
        quoted = False
        i += len(self.args)
        while i < len(text):
            if quoted and text[i] == "\\":
                i += 1
            elif text[i] == '"':
                quoted = not quoted
            elif not quoted and (text.startswith(self.call, i) or text.startswith(self.think, i)):
                return i
            i += 1
        return None

    def _end_call(self, body, events):
        name, sep, raw = body.partition(self.args)
        try:
            args = json.loads(self.out(raw).strip() or "{}") if sep and name.strip() else None
        except ValueError:
            args = None
        if isinstance(args, dict) and self.over:
            return
        if isinstance(args, dict):
            self.ncalls += 1
            events.append(("tool_call", {"name": name.strip(), "arguments": args}))
        else:
            self._emit("content", self.call + body, events)

    def finish(self):
        """Events for what is left at the end of the generation."""
        events = []
        if self.mode == "call":
            self._end_call(self.buf, events)
        elif self.buf:
            self._emit(self.mode, self.buf, events)
        self.buf, self.mode = "", "content"
        return events
