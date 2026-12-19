"""Muse Glimmer's chat format (the checkpoint's chat_template.jinja) on the server's side: the output parser, the
forced start of a tool call, the reasoning efforts.

An assistant turn is a run of messages, each `<|start|>assistant to=RECIPIENT<|message|>BODY` ended by `<|eom|>`
(more follow) or `<|eot|>` (the end of the turn, an end-of-sequence id). The generation prompt ends in
`<|start|>assistant`, so the output starts with the first message's ` to=...` header. Recipients: `self` (the
reasoning), `commentary` (text for the user while the turn goes on), `user` (the answer), or a tool's name with an
`<atem:function_calls>` block as the body (one call per message; parallel calls are consecutive messages).
"""

import html
import re

from chat import _convert, _partial_suffix, tool_schemas

START, MESSAGE, EOM, EOT = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"
# The control tokens as one private-use character each in the server's detokenized text (chat.MARKS' role): only
# the tokens split messages, never the same strings written as text.
GLIMMER_MARKS = {START: "\U0010fff3", MESSAGE: "\U0010fff4", EOM: "\U0010fff5", EOT: "\U0010fff6"}
_UNMARK = {v: k for k, v in GLIMMER_MARKS.items()}
_MARKED = re.compile("|".join(_UNMARK))
# reasoning_effort of a request -> the template's (low / medium / high / xhigh: 8 / 32 / 256 / 512 "Reasoning
# strength"; the template's default is xhigh).
GLIMMER_EFFORT = {"low": "low", "minimal": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"}

_RECIPIENT = re.compile(r"to=(\S+)")
_INVOKE = re.compile(r'<atem:invoke name="([^"]*)">(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', re.S)


def unmark(text):
    return _MARKED.sub(lambda m: _UNMARK[m.group()], text) if text else text


def parse_atem(block, schemas):
    """The calls of an `<atem:function_calls>` block: [{"name", "arguments" (dict)}] (values by the tool's schema:
    strings as written, other types as JSON)."""
    calls = []
    for m in _INVOKE.finditer(block):
        name = html.unescape(m.group(1)).strip()
        props = schemas.get(name, {})
        args = {}
        for p in _PARAM.finditer(m.group(2)):
            pname = html.unescape(p.group(1))
            args[pname] = _convert(p.group(2), props.get(pname) or {})
        calls.append({"name": name, "arguments": args})
    return calls


def recipient_of(header):
    """The recipient of a message header (" to=self", "assistant to=user"); None without one."""
    m = _RECIPIENT.search(header)
    return m.group(1) if m else None


def with_empty_reasoning(text):
    """A rendered conversation (thinking off) with an empty reasoning message at the start of each assistant turn that
    has none, as the server generated it (Server.no_reasoning): the history's ids then match the earlier outputs and the
    prefix cache keeps them. A turn starts at an assistant message after a message of another role; the generation
    prompt at the end (`<|start|>assistant`) is left to the server."""
    head, empty = START + "assistant to=", START + "assistant to=self" + MESSAGE + EOM
    out, i = [], 0
    while (j := text.find(head, i)) >= 0:
        prev = text.rfind(START, 0, j)
        after_assistant = prev >= 0 and text.startswith(START + "assistant", prev)
        if not after_assistant and not text.startswith(head + "self", j):
            out.append(text[i:j] + empty)
            i = j
        out.append(text[i:j + len(head)])
        i = j + len(head)
    return "".join(out) + text[i:]


def forced_call(mode, name):
    """The messages a tool_choice forces after the reasoning (None: none): a message to the tool with the start of
    its call (named), or a message header the model names a tool in (required)."""
    if mode == "required":
        return START + "assistant to="
    if mode == "named":
        attr = html.escape(name, quote=True)
        return f'{START}assistant to={name}{MESSAGE}<atem:function_calls>\n<atem:invoke name="{attr}">\n'
    return None


class GlimmerParser:
    """chat.OutputParser's events from Glimmer's messages: ("reasoning", text) of `self` messages, ("content", text)
    of `commentary` and `user` messages (and of any message when tools are not parsed), ("tool_call", {"name",
    "arguments"}) of a message to a tool. Separate messages of one kind are joined by a blank line; leading and
    trailing whitespace of a message is dropped. thinking False: the reasoning is not reported (the server
    renders an empty reasoning message then, Server.no_reasoning). marked: the control tokens are GLIMMER_MARKS (the server's
    detokenizer), else their strings (tests, whole texts)."""

    def __init__(self, thinking, tools=None, marked=False):
        m = GLIMMER_MARKS if marked else {k: k for k in GLIMMER_MARKS}
        self.start, self.message, self.eom, self.eot = m[START], m[MESSAGE], m[EOM], m[EOT]
        self.marks = (self.start, self.message, self.eom, self.eot)
        self.out = unmark if marked else (lambda t: t)
        self.thinking = thinking
        self.tools = tools is not None
        self.schemas = tool_schemas(tools)
        self.buf = ""
        self.mode = "header"   # header (up to <|message|>), body, between (after <|eom|>), done (after <|eot|>)
        self.kind = None       # the message's: reasoning, content, tool
        self.lead = True
        self.said = set()      # kinds a message has emitted text of (a separator before the next one)
        self.sep = False
        self.ncalls = 0

    def _hold(self):
        """Characters at the end of buf that may be the start of a control token."""
        return max(_partial_suffix(self.buf, k) for k in self.marks)

    def _emit(self, text, events, final=False):
        """Text of the current message (its trailing whitespace held back until more comes, unless final)."""
        if self.lead:
            text = text.lstrip()
            if not text:
                return ""
            self.lead = False
        keep = text[len(text.rstrip()):]
        text = text[:len(text) - len(keep)]
        if final:
            keep = ""
        if text and not (self.kind == "reasoning" and not self.thinking):
            if self.sep:
                events.append((self.kind, "\n\n"))
                self.sep = False
            events.append((self.kind, self.out(text)))
            self.said.add(self.kind)
        return keep

    def _begin(self, header):
        r = recipient_of(self.out(header))
        self.kind = ("reasoning" if r == "self" else "content" if r in (None, "commentary", "user") or not self.tools
                     else "tool")
        self.mode, self.lead = "body", True
        self.sep = self.kind in self.said and self.kind != "tool"

    def feed(self, text):
        self.buf += text
        events = []
        while self.buf:
            if self.mode == "header":
                i = self.buf.find(self.message)
                if i < 0:
                    return events
                header, self.buf = self.buf[:i], self.buf[i + len(self.message):]
                self._begin(header)
            elif self.mode == "body":
                ends = [(self.buf.find(k), k) for k in (self.eom, self.eot, self.start) if k in self.buf]
                if not ends:
                    if self.kind != "tool":
                        n = len(self.buf) - self._hold()
                        self.buf = self._emit(self.buf[:n], events) + self.buf[n:]
                    return events
                i, k = min(ends)
                self._end(self.buf[:i], events)
                self.buf = self.buf[i + (0 if k == self.start else len(k)):]
                self.mode = "done" if k == self.eot else "between"
            elif self.mode == "between":
                if self.buf.startswith(self.start):
                    self.buf, self.mode = self.buf[len(self.start):], "header"
                elif self.start.startswith(self.buf):
                    return events
                else:  # (text outside a message: a header without <|start|>)
                    self.mode = "header"
            else:  # done: nothing follows <|eot|>
                self.buf = ""
        return events

    def _end(self, body, events):
        if self.kind == "tool":
            calls = parse_atem(self.out(body), self.schemas)
            for c in calls:
                self.ncalls += 1
                events.append(("tool_call", c))
            if calls or not body.strip():
                return
            self.kind = "content"  # (not a call after all: the text is content)
            self.sep = "content" in self.said
        self._emit(body, events, final=True)

    def finish(self):
        """Events for what is left at the end of the generation (cut by max_tokens or a stop: a message's text so far;
        a call only when its block is complete)."""
        events = []
        if self.mode == "body" and self.buf:
            if self.kind == "tool" and "</atem:invoke>" not in self.buf:
                self.kind, self.sep = "content", "content" in self.said
            self._end(self.buf, events)
        self.buf, self.mode = "", "done"
        return events


def parse_output(text, thinking=True, tools=None):
    """(reasoning, content, [calls]) of a whole output (tests)."""
    p = GlimmerParser(thinking, tools)
    r, c, calls = [], [], []
    for kind, v in p.feed(text) + p.finish():
        (r if kind == "reasoning" else c if kind == "content" else calls).append(v)
    return "".join(r), "".join(c), calls
