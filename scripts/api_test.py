#!/usr/bin/env python3
"""API compatibility and concurrency test of the server (Phase 6, stdlib only).

OpenAI: streamed tool calls, include_usage, stop strings, completions. Anthropic: messages (non-streaming and
streaming events), thinking on / off, tool_use -> tool_result turn, stop_sequences, count_tokens, error format.
tool_choice: a call forced (a named tool, any tool) where the model would answer in text, in the OpenAI chat,
Anthropic and Responses forms, with thinking on and off.
strict: tools with `strict: true` called against their schema (a value outside the enum, a parameter left out).
structured: response_format (json_schema with thinking on and off, json_object streamed), vLLM structured_outputs
(choice, regex, completions), Responses text.format, Anthropic output_config.format, JSON or a tool call with tools,
a bad schema (400), and three masked requests next to a free one giving the text each gives alone.
controls: logit_bias (a banned answer, 400 on a bad one), vLLM min_tokens and ignore_eos, Responses logprobs (include
message.output_text.logprobs, plain and streamed), and biased requests next to a free one giving the text each gives
alone.
Server: requests run at once give the same greedy text as one at a time (switching sequences is exact), a
closed connection cancels its request, /v1/models and /metrics.
The checks that compare a request alone with requests at once are skipped for Qwen3.8-27B unless engine.deterministic is
on (Q27_DETERMINISTIC=1): by default a request alone verifies best-first trees and batched steps chains.

    python3 scripts/api_test.py [--base-url http://127.0.0.1:8000] [--only concurrency]
"""

import argparse
import concurrent.futures as cf
import http.client
import json
import sys
import time
import urllib.parse
import urllib.request

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a UTF-8 text file from the workspace.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Relative file path"},
                                                    "limit": {"type": "integer"}}, "required": ["path"]}}}]
A_TOOLS = [{"name": "read_file", "description": "Read a UTF-8 text file from the workspace.",
            "input_schema": TOOLS[0]["function"]["parameters"]}]
FAILS = []
MODEL = "x"  # the id of the model in use (main): with server.model_switch on, another name is a 404
SAME_ALONE = True  # a request gives the same text alone and among others (main)
ALWAYS_THINKS = False  # a model that reasons with enable_thinking false too (main): room for the reasoning, a forced
#                        call after it by the grammar


def room(n):
    return n + 600 if ALWAYS_THINKS else n



def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)
    return ok


def check_same_alone(name, alone, together, detail):
    if alone != together and not SAME_ALONE:
        print(f"[SKIP] {name} -- needs engine.deterministic (Q27_DETERMINISTIC=1) with this model", flush=True)
    else:
        check(name, alone == together, detail)


class Client:
    def __init__(self, base):
        u = urllib.parse.urlparse(base)
        self.host, self.port = u.hostname, u.port or 80

    def conn(self, timeout=600):
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def post(self, path, body, headers=None):
        c = self.conn()
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data) if data else None

    def get(self, path):
        c = self.conn()
        c.request("GET", path)
        r = c.getresponse()
        data = r.read().decode()
        c.close()
        return r.status, data

    def stream(self, path, body, on_event=None):
        """SSE events as (event name or None, data dict); on_event can return False to stop reading."""
        c = self.conn()
        c.request("POST", path, json.dumps(dict(body, stream=True)), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {r.read()[:300]}")
        events, name = [], None
        while True:
            line = r.fp.readline()
            if not line:
                break
            line = line.decode().rstrip("\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                if line[6:] == "[DONE]":
                    break
                ev = (name, json.loads(line[6:]))
                events.append(ev)
                name = None
                if on_event and on_event(ev) is False:
                    c.close()
                    return events
        c.close()
        return events


def timings_ok(t, usage):
    """llama.cpp's timings: the counts agree with usage, and it took time."""
    return bool(t) and t["prompt_n"] + t["cache_n"] == usage["prompt_tokens"] and t["predicted_n"] == usage["completion_tokens"] \
        and t["prompt_ms"] > 0 and t["predicted_ms"] > 0 and t["prompt_per_second"] > 0 and t["predicted_per_second"] > 0 \
        and ("draft_n" not in t or (t["draft_n"] >= 1 and 0 <= t["draft_n_accepted"] <= t["draft_n"]))  # (Qwen4 drafts up to 7 a step, NemoChonk 0 to 3)


def openai_tests(cl):
    msgs = [{"role": "user", "content": "Read src/main.py and tell me what it prints. Plan briefly, then use the tool."}]
    ev = cl.stream("/v1/chat/completions", {"model": MODEL, "messages": msgs, "tools": TOOLS,
                                            "max_tokens": 1024, "temperature": 0,
                                            "stream_options": {"include_usage": True}})
    calls = [tc for _, e in ev for ch in e.get("choices", []) for tc in ch["delta"].get("tool_calls", [])]
    finish = [ch["finish_reason"] for _, e in ev for ch in e.get("choices", []) if ch.get("finish_reason")]
    usage = [e["usage"] for _, e in ev if e.get("usage")]
    reasoning = "".join(ch["delta"].get("reasoning_content") or "" for _, e in ev for ch in e.get("choices", []))
    ok = bool(calls) and calls[0]["function"]["name"] == "read_file" and \
        json.loads(calls[0]["function"]["arguments"]).get("path") == "src/main.py"
    check("openai stream: tool call", ok, json.dumps(calls)[:200])
    check("openai stream: reasoning, finish_reason tool_calls, usage chunk",
          bool(reasoning) and finish == ["tool_calls"] and len(usage) == 1 and usage[0]["completion_tokens"] > 0,
          f"reasoning {len(reasoning)} chars, finish {finish}, usage {usage}")
    check("openai stream: timings on the last chunk only", timings_ok(ev[-1][1].get("timings"), usage[0] if usage else {})
          and sum("timings" in e for _, e in ev) == 1, json.dumps(ev[-1][1])[:300])
    ev = cl.stream("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 32,
                                            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    check("openai stream: timings without include_usage, on the finish_reason chunk",
          "timings" in ev[-1][1] and ev[-1][1]["choices"][0]["finish_reason"] is not None
          and sum("timings" in e for _, e in ev) == 1, json.dumps(ev[-1][1])[:300])

    st, r = cl.post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "Count from 1 to 20, comma separated."}],
                                             "max_tokens": room(200), "temperature": 0, "stop": ["7"],
                                             "chat_template_kwargs": {"enable_thinking": False}})
    content = r["choices"][0]["message"]["content"] if st == 200 else r
    check("openai: stop string ends the text before it", st == 200 and "7" not in content and "6" in content
          and r["choices"][0]["finish_reason"] == "stop", repr(content))
    check("openai: timings with a stop string", st == 200 and timings_ok(r.get("timings"), r["usage"]), str(r.get("timings")))

    st, r = cl.post("/v1/completions", {"prompt": "The capital of France is", "max_tokens": 8, "temperature": 0})
    check("openai: completions", st == 200 and "Paris" in r["choices"][0]["text"], repr(r["choices"][0]["text"]) if st == 200 else r)
    check("openai: completions timings", st == 200 and timings_ok(r.get("timings"), r["usage"]), str(r.get("timings")))

    st, r = cl.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "n": 2})
    check("openai: unsupported n gives 400 in the OpenAI error format", st == 400 and "error" in r, str(r))


def anthropic_tests(cl):
    base = {"model": MODEL, "max_tokens": 2048, "temperature": 0}
    st, r = cl.post("/v1/messages", dict(base, messages=[{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
                                         thinking={"type": "disabled"}), {"anthropic-version": "2023-06-01"})
    text = "".join(b.get("text", "") for b in r.get("content", [])) if st == 200 else ""
    check("anthropic: message (thinking disabled)", st == 200 and "391" in text and r["stop_reason"] == "end_turn"
          and r["type"] == "message" and not any(b["type"] == "thinking" for b in r["content"])
          and r["usage"]["output_tokens"] > 0, json.dumps(r)[:300])

    st, n = cl.post("/v1/messages/count_tokens", {"model": MODEL, "messages": [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
                                                  "thinking": {"type": "disabled"}})
    u = r.get("usage", {})
    check("anthropic: count_tokens = input + cache read of the message", st == 200 and
          n["input_tokens"] == u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0), f"{n} vs {u}")

    # A tool turn, streamed, with thinking.
    msgs = [{"role": "user", "content": "Read src/main.py and tell me what it prints. Plan briefly, then use the tool."}]
    ev = cl.stream("/v1/messages", dict(base, messages=msgs, tools=A_TOOLS, thinking={"type": "enabled", "budget_tokens": 1024}))
    names = [n for n, _ in ev]
    order_ok = names[0] == "message_start" and names[-2:] == ["message_delta", "message_stop"]
    blocks, cur = [], None
    for n_, e in ev:
        if n_ == "content_block_start":
            cur = dict(e["content_block"])
            cur["_json"] = ""
            blocks.append(cur)
        elif n_ == "content_block_delta":
            d = e["delta"]
            if d["type"] == "thinking_delta":
                cur["thinking"] += d["thinking"]
            elif d["type"] == "text_delta":
                cur["text"] += d["text"]
            elif d["type"] == "input_json_delta":
                cur["_json"] += d["partial_json"]
    delta = [e for n_, e in ev if n_ == "message_delta"][0]
    tool = [b for b in blocks if b["type"] == "tool_use"]
    check("anthropic stream: event order, thinking block, tool_use with input_json_delta",
          order_ok and blocks and blocks[0]["type"] == "thinking" and blocks[0]["thinking"] and tool
          and json.loads(tool[0]["_json"]).get("path") == "src/main.py" and delta["delta"]["stop_reason"] == "tool_use",
          f"{names[:3]}..{names[-3:]} blocks {[b['type'] for b in blocks]} stop {delta['delta']}")

    # The tool result turn (the assistant turn sent back as Anthropic content blocks).
    assistant = []
    for b in blocks:
        b = {k: v for k, v in b.items() if k != "_json"}
        if b["type"] == "tool_use":
            b["input"] = json.loads(tool[0]["_json"])
        assistant.append(b)
    msgs2 = msgs + [{"role": "assistant", "content": assistant},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool[0]["id"],
                                                  "content": [{"type": "text", "text": 'print("hello from qwen")\n'}]}]}]
    st, r = cl.post("/v1/messages", dict(base, messages=msgs2, tools=A_TOOLS))
    text = "".join(b.get("text", "") for b in r.get("content", [])) if st == 200 else ""
    cached = r.get("usage", {}).get("cache_read_input_tokens", 0) if st == 200 else 0
    check("anthropic: tool_result turn answers and resumes from the cached prefix",
          st == 200 and "hello from qwen" in text and cached > 0, f"{text[:120]!r} cache_read {cached}")

    st, r = cl.post("/v1/messages", dict(base, messages=[{"role": "user", "content": "Count from 1 to 20, comma separated."}],
                                         stop_sequences=["7,"], thinking={"type": "disabled"}))
    text = "".join(b.get("text", "") for b in r.get("content", [])) if st == 200 else ""
    check("anthropic: stop_sequences", st == 200 and r["stop_reason"] == "stop_sequence" and r["stop_sequence"] == "7,"
          and "7," not in text, f"{text!r} {r.get('stop_reason')}")

    st, r = cl.post("/v1/messages", {"model": MODEL, "messages": [{"role": "user", "content": "x"}]})
    check("anthropic: missing max_tokens gives 400 in the Anthropic error format",
          st == 400 and r.get("type") == "error" and r["error"]["type"] == "invalid_request_error", str(r))


PROMPTS = ["Write a Python function that checks whether a number is prime, with a docstring.",
           "Explain in three sentences why the sky is blue.",
           "List five prime numbers greater than 100 as a JSON array, nothing else.",
           "日本の首都と、その人口の概算を一文で答えてください。"]


def one(cl, p, max_tokens=256):
    t0 = time.time()
    st, r = cl.post("/v1/chat/completions", {"messages": [{"role": "system", "content": "Be concise."},
                                                          {"role": "user", "content": p}],
                                             "max_tokens": max_tokens, "temperature": 0,
                                             "chat_template_kwargs": {"enable_thinking": False}})
    assert st == 200, r
    return r["choices"][0]["message"]["content"], r["usage"]["completion_tokens"], time.time() - t0


def concurrency_tests(cl):
    for p in PROMPTS:  # (warms the prefix cache, so both runs below resume from the same checkpoints)
        one(cl, p)
    seq = [one(cl, p) for p in PROMPTS]
    t0 = time.time()
    with cf.ThreadPoolExecutor(len(PROMPTS)) as ex:
        par = list(ex.map(lambda p: one(cl, p), PROMPTS))
    wall = time.time() - t0
    same = [a[0] == b[0] for a, b in zip(seq, par)]
    tokens = sum(x[1] for x in par)
    check_same_alone("4 requests at once give the same greedy text as one at a time", [a[0] for a in seq], [b[0] for b in par],
                     f"{same}; {tokens} tokens in {wall:.2f} s at once ({tokens / wall:.0f} tok/s) vs "
                     f"{sum(x[2] for x in seq):.2f} s one at a time")
    # Eight at once: four run, four wait.
    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda p: one(cl, p, 64), PROMPTS * 2))
    check("8 requests at once all complete", len(res) == 8 and all(r[1] > 0 for r in res))


def cancel_tests(cl):
    def metric(name):
        _, m = cl.get("/metrics")
        return sum(float(line.split()[-1]) for line in m.splitlines() if line.startswith(name))

    before = metric('q27:requests_finished_total{reason="cancelled"}')
    got = {"n": 0}

    def on_event(_):
        got["n"] += 1
        return got["n"] < 20  # close the connection after 20 chunks

    cl.stream("/v1/chat/completions", {"messages": [{"role": "user", "content": "Write a very long story about a robot."}],
                                       "max_tokens": 4000, "ignore_eos": True,  # (reasoning streamed, where a model reasons whatever is asked)
                                       "chat_template_kwargs": {"enable_thinking": ALWAYS_THINKS}}, on_event)
    for _ in range(40):
        time.sleep(0.25)
        if metric('q27:requests_finished_total{reason="cancelled"}') > before and metric("q27:num_requests_running") == 0:
            break
    check("a closed stream cancels its request", metric('q27:requests_finished_total{reason="cancelled"}') > before
          and metric("q27:num_requests_running") == 0)

    # Non-streaming: the client gives up (timeout) while the request runs.
    c = cl.conn(timeout=2)
    before = metric('q27:requests_finished_total{reason="cancelled"}')
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "Write a very long story."}],
                                                          "max_tokens": 4000, "ignore_eos": True,
                                                          "chat_template_kwargs": {"enable_thinking": False}}),
              {"Content-Type": "application/json"})
    try:
        c.getresponse()
    except (TimeoutError, OSError):
        pass
    c.close()
    for _ in range(40):
        time.sleep(0.25)
        if metric('q27:requests_finished_total{reason="cancelled"}') > before:
            break
    check("a closed non-streaming request is cancelled", metric('q27:requests_finished_total{reason="cancelled"}') > before)


def responses_tests(cl):
    """Responses kept by the server: previous_response_id, item_reference, GET and DELETE."""
    base = {"max_output_tokens": room(400), "temperature": 0, "reasoning": {"effort": "low"}}

    def text(r):
        return "".join(c.get("text", "") for it in r.get("output") or [] if it["type"] == "message" for c in it["content"])

    first = "My favorite color is teal. " + "Remember it, and answer in one short sentence. " * 20
    st, a = cl.post("/v1/responses", dict(base, input=first))
    check("responses: kept by default", st == 200 and a["store"] is True and json.loads(cl.get(f"/v1/responses/{a['id']}")[1])["id"] == a["id"],
          json.dumps(a)[:300])
    ask = "Which color is my favorite? One word."
    st, b = cl.post("/v1/responses", dict(base, input=ask, previous_response_id=a["id"]))
    check("responses: previous_response_id goes on with the conversation", st == 200 and "teal" in text(b).lower()
          and b["previous_response_id"] == a["id"], json.dumps(b)[:400])
    check("responses: from the prefix cache", b["usage"]["input_tokens_details"]["cached_tokens"] > a["usage"]["input_tokens"] // 2, str(b["usage"]))
    whole = [{"role": "user", "content": first}] + a["output"] + [{"role": "user", "content": ask}]
    refs = [whole[0]] + [{"type": "item_reference", "id": it["id"]} for it in a["output"]] + whole[-1:]
    for name, items in (("the whole input", whole), ("item references", refs)):
        st, c = cl.post("/v1/responses", dict(base, input=items, store=False))
        check(f"responses: {name}: the same prompt", st == 200 and c["usage"]["input_tokens"] == b["usage"]["input_tokens"]
              and "teal" in text(c).lower() and c["store"] is False, json.dumps(c)[:300])
    check("responses: store false: not kept", cl.get(f"/v1/responses/{c['id']}")[0] == 404
          and cl.post("/v1/responses", dict(base, input=ask, previous_response_id=c["id"]))[0] == 400)
    ev = cl.stream("/v1/responses", dict(base, input="And in Japanese?", previous_response_id=b["id"]))
    d = ev[-1][1]["response"]
    check("responses: streamed, third turn", d["status"] in ("completed", "incomplete") and d["usage"]["input_tokens"] > b["usage"]["input_tokens"]
          and cl.get(f"/v1/responses/{d['id']}")[0] == 200, json.dumps(d)[:300])
    con = cl.conn()
    con.request("DELETE", f"/v1/responses/{a['id']}")
    ans = json.loads(con.getresponse().read())
    con.close()
    st, e = cl.post("/v1/responses", dict(base, input=ask, previous_response_id=b["id"]))
    check("responses: deleted: the later ones cannot go on", ans.get("deleted") is True and st == 400 and "not found" in json.dumps(e), json.dumps(e)[:200])


def budget_tests(cl):
    """The thinking budget: the reasoning is that of a request without one, up to the budget."""
    q = [{"role": "user", "content": "How many prime numbers are there between 100 and 150? Explain briefly."}]

    def ask(**kw):
        st, r = cl.post("/v1/chat/completions", {"messages": q, "max_tokens": 3000, "temperature": 0, "logprobs": True, **kw})
        ch = r["choices"][0] if st == 200 else {"message": {}, "logprobs": {"content": []}}
        return st, ch["message"], [e["token"] for e in (ch.get("logprobs") or {}).get("content") or []], r

    _, free, free_toks, _ = ask()
    thought = free.get("reasoning_content") or ""
    n, END = 48, ("</think>", "<|eom|>", "[/THINK]")
    st, m, toks, r = ask(thinking_token_budget=n)
    end = next((i for i, t in enumerate(toks) if t in END), -1)
    opens = max(0, end - n)  # (the ids that open the reasoning, of a model that writes them)
    check("budget: the reasoning stops there, the answer follows",
          st == 200 and end == n + opens and opens <= 5 and toks[:end] == free_toks[:end] and len(m.get("content") or "") > 20
          and thought.startswith((m.get("reasoning_content") or "x").rstrip()), f"end at {end}; {json.dumps(r)[:300]}")
    k = len(free_toks) - 20
    st, m, toks, _ = ask(reasoning_budget_tokens=k)
    check("budget: one the reasoning does not reach changes nothing", st == 200 and toks == free_toks,
          f"{len(toks)} / {len(free_toks)} tokens")
    st, m, toks, _ = ask(thinking_token_budget=0)
    check("budget 0: an answer without reasoning", st == 200 and not (m.get("reasoning_content") or "").strip() and bool(m.get("content")))
    st, m, _, _ = ask(thinking_token_budget=n, reasoning_budget_message=" ... Time is up.")
    check("budget: the message ends the reasoning", st == 200 and (m.get("reasoning_content") or "").rstrip().endswith("Time is up."))
    st, m, _, r = ask(thinking_token_budget=n, response_format={"type": "json_schema", "json_schema": {"name": "n", "schema": {
        "type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"], "additionalProperties": False}}})
    try:
        good = isinstance(json.loads(m["content"])["count"], int)
    except (KeyError, TypeError, ValueError):
        good = False
    check("budget: then a JSON schema", good, json.dumps(r)[:300])
    st, m, _, r = ask(thinking_token_budget=n, tools=TOOLS, tool_choice="required")
    check("budget: then a required call", st == 200 and len(m.get("tool_calls") or []) >= 1, json.dumps(r)[:300])
    st, r = cl.post("/v1/messages", {"messages": q, "max_tokens": 3000, "temperature": 0,
                                     "thinking": {"type": "enabled", "budget_tokens": n}})
    text = {b["type"]: b.get("text") or b.get("thinking") for b in r.get("content", [])} if st == 200 else {}
    check("budget: anthropic thinking.budget_tokens", bool(text.get("text")) and thought.startswith((text.get("thinking") or "x").rstrip()),
          json.dumps(r)[:300])
    with cf.ThreadPoolExecutor(3) as pool:  # (batched steps: the reasoning still stops at the budget, not at a step's end)
        got = [f.result()[2] for f in [pool.submit(ask, thinking_token_budget=b) for b in (n, n + 7, n + 14)]]
    ends = [next((i for i, t in enumerate(g) if t in END), -1) - opens for g in got]
    check("budget: exact beside other requests", ends == [n, n + 7, n + 14], str(ends))
    st, _, _, _ = ask(thinking_token_budget=-5)
    check("budget: a negative one is refused", st == 400)


def tool_choice_tests(cl):
    """A question the model answers without tools: the tool_choice forces a call anyway."""
    tools = TOOLS + [{"type": "function", "function": {"name": "list_dir", "description": "List a directory.",
                                                       "parameters": {"type": "object", "properties": {
                                                           "path": {"type": "string"}}, "required": ["path"]}}}]
    q = [{"role": "user", "content": "What is 17 + 25? Answer with the number only."}]
    named = {"type": "function", "function": {"name": "list_dir"}}

    def metric(name):
        _, text = cl.get("/metrics")
        return sum(float(line.split()[-1]) for line in text.splitlines() if line.startswith(name))

    forced0 = metric("q27:forced_outputs_total")
    st, r = cl.post("/v1/chat/completions", {"messages": q, "tools": tools, "tool_choice": named, "max_tokens": 2048,
                                             "temperature": 0, "logprobs": True, "top_logprobs": 2})
    ch = r["choices"][0] if st == 200 else {}
    msg, calls = ch.get("message", {}), ch.get("message", {}).get("tool_calls") or []
    check("tool_choice: openai named, thinking on: one call of that tool after the reasoning",
          st == 200 and len(calls) == 1 and calls[0]["function"]["name"] == "list_dir" and bool(msg.get("reasoning_content"))
          and not msg.get("content") and ch["finish_reason"] == "tool_calls", json.dumps(r)[:400])
    check("tool_choice: logprobs cover the forced tokens too",
          st == 200 and len(ch["logprobs"]["content"]) == r["usage"]["completion_tokens"]
          and any(e["logprob"] > (-0.7 if ALWAYS_THINKS else -1e-9) and e["token"] in ("<tool_call>", "<|start|>", "[TOOL_CALLS]") for e in ch["logprobs"]["content"]),
          f"{len((ch.get('logprobs') or {}).get('content') or [])} entries, usage {r.get('usage')}")
    check("tool_choice: the forced output counted (q27:forced_outputs_total)", metric("q27:forced_outputs_total") == forced0 + (not ALWAYS_THINKS))

    ev = cl.stream("/v1/chat/completions", {"messages": q, "tools": tools, "tool_choice": "required", "max_tokens": 512,
                                            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    calls = [tc for _, e in ev for c in e.get("choices", []) for tc in c["delta"].get("tool_calls", [])]
    finish = [c["finish_reason"] for _, e in ev for c in e.get("choices", []) if c.get("finish_reason")]
    check("tool_choice: openai required, stream, thinking off: a call of one of the tools",
          bool(calls) and calls[0]["function"]["name"] in ("read_file", "list_dir") and finish == ["tool_calls"],
          json.dumps(calls)[:300])

    got = []
    for seed in range(8):  # (sampled: the model would rather answer the user in some of them)
        st, r = cl.post("/v1/chat/completions", {"messages": q, "tools": tools, "tool_choice": "required",
                                                 "max_tokens": 2048, "temperature": 1.0, "seed": seed})
        ch = r["choices"][0] if st == 200 else {}
        got.append((ch.get("finish_reason"), len(ch.get("message", {}).get("tool_calls") or [])))
    check("tool_choice: openai required, thinking on, 8 seeds: a call in each",
          all(f == "tool_calls" and n for f, n in got), str(got))

    st, r = cl.post("/v1/chat/completions", {"messages": q, "tools": tools, "tool_choice": "none", "max_tokens": 512,
                                             "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    check("tool_choice: none answers in text", st == 200 and "42" in (r["choices"][0]["message"]["content"] or "")
          and not r["choices"][0]["message"].get("tool_calls"), json.dumps(r)[:300])

    st, r = cl.post("/v1/chat/completions", {"messages": q, "tools": tools, "max_tokens": 8,
                                             "tool_choice": {"type": "function", "function": {"name": "write_file"}}})
    check("tool_choice: an unknown tool gives 400", st == 400 and "write_file" in r["error"]["message"], str(r))

    a_tools = A_TOOLS + [{"name": "list_dir", "description": "List a directory.",
                          "input_schema": tools[1]["function"]["parameters"]}]
    base = {"model": MODEL, "max_tokens": 2048, "temperature": 0, "messages": q, "tools": a_tools}
    st, r = cl.post("/v1/messages", dict(base, tool_choice={"type": "any"}, thinking={"type": "enabled", "budget_tokens": 1024}))
    blocks = r.get("content", []) if st == 200 else []
    check("tool_choice: anthropic any, thinking on: thinking then tool_use",
          st == 200 and [b["type"] for b in blocks][:1] == ["thinking"] and any(b["type"] == "tool_use" for b in blocks)
          and r["stop_reason"] == "tool_use", json.dumps(r)[:400])
    ev = cl.stream("/v1/messages", dict(base, tool_choice={"type": "tool", "name": "read_file"}, thinking={"type": "disabled"}))
    starts = [e["content_block"] for _, e in ev if e.get("type") == "content_block_start"]
    stop = [e["delta"]["stop_reason"] for _, e in ev if e.get("type") == "message_delta"]
    check("tool_choice: anthropic tool, stream, thinking off: one tool_use of that tool",
          [b["type"] for b in starts] == ["tool_use"] and starts[0]["name"] == "read_file" and stop == ["tool_use"],
          json.dumps(starts)[:300])

    r_tools = [{"type": "function", "name": t["function"]["name"], "description": t["function"]["description"],
                "parameters": t["function"]["parameters"]} for t in tools]
    st, r = cl.post("/v1/responses", {"input": q[0]["content"], "tools": r_tools, "max_output_tokens": 2048, "temperature": 0,
                                      "tool_choice": {"type": "function", "name": "list_dir"}})
    items = r.get("output", []) if st == 200 else []
    calls = [it for it in items if it["type"] == "function_call"]
    check("tool_choice: responses named function: one function_call of that tool",
          st == 200 and len(calls) == 1 and calls[0]["name"] == "list_dir" and r["status"] == "completed", json.dumps(r)[:400])


def strict_tool_tests(cl):
    """`strict: true`: a call follows the schema though the user asks for one that does not (level "medium", no count)."""
    schema = {"type": "object", "properties": {
        "level": {"type": "string", "enum": ["low", "high"]}, "count": {"type": "integer"},
        "items": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"],
                                             "additionalProperties": False}}},
        "required": ["level", "count"], "additionalProperties": False}
    desc = "Set the pump's level."
    q = [{"role": "user", "content": 'Call set_level now with exactly these arguments: level "medium", reason "test", '
                                     'items [{"id": "first"}]. Do not ask back.'}]

    def follows(a):
        return (set(a) <= {"level", "count", "items"} and a.get("level") in ("low", "high") and type(a.get("count")) is int
                and all(set(i) == {"id"} and type(i["id"]) is int for i in a.get("items", [])))

    o_tool = [{"type": "function", "function": {"name": "set_level", "description": desc, "strict": True, "parameters": schema}}]
    for what, extra in (("auto, thinking on", {}), ("auto, thinking off", {"chat_template_kwargs": {"enable_thinking": False}}),
                        ("required", {"tool_choice": "required"}),
                        ("named", {"tool_choice": {"type": "function", "function": {"name": "set_level"}}}),
                        ("auto, response_format", {"response_format": {"type": "json_object"}})):
        st, r = cl.post("/v1/chat/completions", {"messages": q, "tools": o_tool, "max_tokens": 4096, "temperature": 0, **extra})
        ch = r["choices"][0] if st == 200 else {}
        calls = [json.loads(c["function"]["arguments"]) for c in ch.get("message", {}).get("tool_calls") or []]
        # (with auto the model may refuse in text instead; a call that is made must follow the schema)
        check(f"strict tools: openai {what}: the calls follow the schema ({len(calls)} calls)",
              st == 200 and all(map(follows, calls)) and (bool(calls) or what.startswith("auto")), json.dumps(r)[:500])
    st, r = cl.post("/v1/messages", {"model": MODEL, "max_tokens": 4096, "temperature": 0, "messages": q, "tool_choice": {"type": "any"},
                                     "tools": [{"name": "set_level", "description": desc, "strict": True, "input_schema": schema}]})
    uses = [b["input"] for b in r.get("content", []) if b["type"] == "tool_use"] if st == 200 else []
    check("strict tools: anthropic any", bool(uses) and all(map(follows, uses)), json.dumps(r)[:500])
    st, r = cl.post("/v1/responses", {"input": q[0]["content"], "max_output_tokens": 4096, "temperature": 0, "tool_choice": "required",
                                      "tools": [{"type": "function", "name": "set_level", "description": desc, "strict": True,
                                                 "parameters": schema}]})
    uses = [json.loads(i["arguments"]) for i in r.get("output", []) if i["type"] == "function_call"] if st == 200 else []
    check("strict tools: responses required", bool(uses) and all(map(follows, uses)), json.dumps(r)[:500])
    bad = [{"type": "function", "function": {"name": "f", "strict": True, "parameters": {
        "type": "object", "properties": {"a": {"type": "nonsense"}}}}}]
    st, r = cl.post("/v1/chat/completions", {"messages": q, "tools": bad, "max_tokens": 8})
    check("strict tools: a schema that cannot be used gives 400", st == 400, str(r)[:300])


def structured_tests(cl):
    """Prompts that would not give the format on their own: the masks make the output follow it."""
    schema = {"type": "object", "properties": {"city": {"type": "string"}, "population": {"type": "integer"},
                                               "landmarks": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
              "required": ["city", "population", "landmarks"], "additionalProperties": False}
    q = [{"role": "user", "content": "Tell me about Kyoto in two sentences."}]
    rf = {"type": "json_schema", "json_schema": {"name": "city", "schema": schema, "strict": True}}

    def fits(text):
        try:
            obj = json.loads(text)
        except (TypeError, ValueError):
            return False
        return set(obj) == {"city", "population", "landmarks"} and isinstance(obj["population"], int)

    for thinking in (False, True):
        st, r = cl.post("/v1/chat/completions", {"messages": q, "response_format": rf, "max_tokens": 4096, "temperature": 0,
                                                 "chat_template_kwargs": {"enable_thinking": thinking}})
        msg = r["choices"][0]["message"] if st == 200 else {}
        check(f"structured: openai json_schema, thinking {'on' if thinking else 'off'}",
              st == 200 and fits(msg.get("content")) and r["choices"][0]["finish_reason"] == "stop"
              and (bool(msg.get("reasoning_content")) == thinking), json.dumps(r)[:400])
    # The masks alone make it an object; what is in it is the model's (`{}` too), unless the prompt asks for JSON.
    for how, more in (("not asked for", ""), ("asked for", " Answer as a JSON object.")):
        ev = cl.stream("/v1/chat/completions", {"messages": [{"role": "user", "content": q[0]["content"] + more}],
                                                "response_format": {"type": "json_object"}, "max_tokens": 4096,
                                                "temperature": 0.7, "seed": 3, "chat_template_kwargs": {"enable_thinking": False}})
        text = "".join(c["delta"].get("content") or "" for _, e in ev for c in e.get("choices", []))
        try:
            obj = json.loads(text)
        except ValueError:
            obj = None
        ends = [c["finish_reason"] for _, e in ev for c in e.get("choices", []) if c.get("finish_reason")]
        check(f"structured: openai json_object, stream, sampled, {how}: a JSON object",
              isinstance(obj, dict) and (bool(obj) or not more) and ends == ["stop"], f"{ends} {len(ev)} events {text[:300]}")
    q2 = [{"role": "user", "content": "Is Kyoto the capital of Japan? Explain."}]
    # (a budget: greedy reasoning can repeat itself until max_tokens, and then there is no answer to look at)
    st, r = cl.post("/v1/chat/completions", {"messages": q2, "structured_outputs": {"choice": ["yes", "no"]}, "max_tokens": 2048,
                                             "temperature": 0, "thinking_token_budget": 1024})
    check("structured: vllm choice", st == 200 and r["choices"][0]["message"]["content"] in ("yes", "no"),
          json.dumps(r)[:300] + " ... " + json.dumps(r)[-700:])
    st, r = cl.post("/v1/completions", {"prompt": "The date of the Meiji Restoration was", "max_tokens": 32, "temperature": 0,
                                        "structured_outputs": {"regex": " [0-9]{4}-[0-9]{2}-[0-9]{2}"}})
    text = r["choices"][0]["text"] if st == 200 else ""
    check("structured: vllm regex, completions", st == 200 and len(text) == 11 and text[5] == "-" and text[8] == "-", text)
    st, r = cl.post("/v1/responses", {"input": q[0]["content"], "max_output_tokens": 4096, "temperature": 0,
                                      "text": {"format": {"type": "json_schema", "name": "city", "schema": schema}}})
    out = [c["text"] for it in r.get("output", []) if it["type"] == "message" for c in it["content"]] if st == 200 else []
    check("structured: responses text.format", st == 200 and len(out) == 1 and fits(out[0]), json.dumps(r)[:400])
    st, r = cl.post("/v1/messages", {"model": MODEL, "max_tokens": 4096, "temperature": 0, "messages": q,
                                     "output_config": {"format": {"type": "json_schema", "schema": schema}}})
    texts = [b["text"] for b in r.get("content", []) if b["type"] == "text"] if st == 200 else []
    check("structured: anthropic output_config.format", st == 200 and len(texts) == 1 and fits(texts[0]), json.dumps(r)[:400])
    q3 = [{"role": "user", "content": "Read README.md and tell me what it says."}]
    st, r = cl.post("/v1/chat/completions", {"messages": q3, "tools": TOOLS, "response_format": rf, "max_tokens": 4096,
                                             "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    msg = r["choices"][0]["message"] if st == 200 else {}
    check("structured: with tools, a tool call or the format",
          st == 200 and (bool(msg.get("tool_calls")) or fits(msg.get("content"))), json.dumps(r)[:400])
    st, r = cl.post("/v1/chat/completions", {"messages": q, "max_tokens": 8,
                                             "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "nonsense"}}}})
    check("structured: a bad schema gives 400", st == 400 and "nonsense" in r["error"]["message"], str(r))
    # Masked and free requests at once (batched steps) give the greedy text each gives alone.
    bodies = [{"messages": q, "response_format": rf, "max_tokens": room(256), "temperature": 0,
               "chat_template_kwargs": {"enable_thinking": False}},
              {"messages": [{"role": "user", "content": "Write a haiku about Kyoto."}], "max_tokens": room(128), "temperature": 0,
               "chat_template_kwargs": {"enable_thinking": False}},
              {"messages": q2, "structured_outputs": {"choice": ["yes", "no"]}, "max_tokens": room(64), "temperature": 0,
               "chat_template_kwargs": {"enable_thinking": False}},
              {"messages": [{"role": "user", "content": "List five fruits."}], "response_format": {"type": "json_object"},
               "max_tokens": room(256), "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}]

    def text_of(b):
        st, r = cl.post("/v1/chat/completions", b)
        return r["choices"][0]["message"]["content"] if st == 200 else f"error {st}"
    alone = [text_of(b) for b in bodies]
    with cf.ThreadPoolExecutor(len(bodies)) as ex:
        together = list(ex.map(text_of, bodies))
    check_same_alone("structured: 3 masked + 1 free at once give the text of each alone", alone, together,
                     json.dumps([a[:80] for a in alone]) + " vs " + json.dumps([t[:80] for t in together]))


def controls_tests(cl):
    off = {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0}
    q = [{"role": "user", "content": "What is the capital of France? Answer with the city's name only."}]

    def chat(**kw):
        st, r = cl.post("/v1/chat/completions", dict(off, messages=q, max_tokens=room(32), **kw))
        return st, r, (r["choices"][0]["message"]["content"] if st == 200 else "")
    _, _, base = chat()
    ban = {}
    for word in ("Paris", " Paris", "PAR", "Par"):
        _, t = cl.post("/tokenize", {"prompt": word, "add_special_tokens": False})
        ban[str(t["tokens"][0])] = -100
    st, r, text = chat(logit_bias=ban, logprobs=True)
    said = {e["token"] for e in r["choices"][0]["logprobs"]["content"]} if st == 200 else set()
    check("controls: logit_bias bans the answer's first token", st == 200 and "Paris" in base
          and not said & {"Paris", " Paris", "PAR", "Par"} and (ALWAYS_THINKS or not text.startswith("Paris")),
          f"{base!r} -> {text!r}")  # (a model that reasons may spell it with other tokens)
    st, r, _ = chat(logit_bias={"999999999": 1})
    check("controls: logit_bias out of the vocabulary gives 400", st == 400, str(r)[:200])
    q2 = [{"role": "user", "content": "Say hi."}]
    st, r = cl.post("/v1/chat/completions", dict(off, messages=q2, max_tokens=room(64)))
    n0 = r["usage"]["completion_tokens"] if st == 200 else 0
    least = max(24, n0 + 8)
    st, r = cl.post("/v1/chat/completions", dict(off, messages=q2, max_tokens=room(64), min_tokens=least))
    n1 = r["usage"]["completion_tokens"] if st == 200 else 0
    check("controls: min_tokens", st == 200 and n0 < least <= n1, f"{n0} -> {n1} tokens")
    st, r = cl.post("/v1/chat/completions", dict(off, messages=q2, max_tokens=40, ignore_eos=True))
    msg = r["choices"][0] if st == 200 else {}
    check("controls: ignore_eos runs to max_tokens without the end's text",
          st == 200 and r["usage"]["completion_tokens"] == 40 and msg["finish_reason"] == "length"
          and "<|im_end|>" not in (msg["message"]["content"] or ""), json.dumps(r)[:300])
    st, r = cl.post("/v1/completions", {"prompt": "The capital of France is", "max_tokens": 24, "temperature": 0,
                                        "ignore_eos": True, "min_tokens": 24})
    check("controls: completions min_tokens / ignore_eos", st == 200 and r["usage"]["completion_tokens"] == 24, json.dumps(r)[:200])
    # Responses logprobs
    body = {"input": "Name three colors.", "max_output_tokens": 64, "temperature": 0, "reasoning": {"effort": "none"},
            "include": ["message.output_text.logprobs"], "top_logprobs": 2}
    st, r = cl.post("/v1/responses", body)
    parts = [c for it in r.get("output", []) if it["type"] == "message" for c in it["content"]] if st == 200 else []
    lps = parts[0]["logprobs"] if parts else []
    check("controls: responses logprobs", st == 200 and lps and "".join(e["token"] for e in lps) == parts[0]["text"]
          and all(len(e["top_logprobs"]) == 2 and e["logprob"] <= 0 for e in lps), json.dumps(r)[:300])
    ev = cl.stream("/v1/responses", body)
    deltas = [e for _, e in ev if e.get("type") == "response.output_text.delta"]
    text = "".join(d["delta"] for d in deltas)
    check("controls: responses logprobs, streamed", deltas and "".join(x["token"] for d in deltas for x in d["logprobs"]) == text
          and parts and text == parts[0]["text"], text[:200])
    st, r = cl.post("/v1/responses", dict(body, include=[]))
    parts = [c for it in r.get("output", []) if it["type"] == "message" for c in it["content"]] if st == 200 else []
    check("controls: responses without the include: no logprobs", st == 200 and parts and parts[0]["logprobs"] == [])
    # Biased and free requests at once (batched steps) give the text each gives alone.
    bodies = [dict(off, messages=q, max_tokens=32, logit_bias=ban),
              dict(off, messages=[{"role": "user", "content": "Write a haiku about Kyoto."}], max_tokens=96),
              dict(off, messages=q2, max_tokens=48, min_tokens=30),
              dict(off, messages=[{"role": "user", "content": "List five fruits."}], max_tokens=96,
                   logit_bias={k: -5 for k in ban})]

    def text_of(b):
        st, r = cl.post("/v1/chat/completions", b)
        return r["choices"][0]["message"]["content"] if st == 200 else f"error {st}"
    alone = [text_of(b) for b in bodies]
    with cf.ThreadPoolExecutor(len(bodies)) as ex:
        together = list(ex.map(text_of, bodies))
    check_same_alone("controls: 3 biased + 1 free at once give the text of each alone", alone, together,
                     json.dumps([a[:80] for a in alone]) + " vs " + json.dumps([t[:80] for t in together]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--only", default="openai,anthropic,responses,budget,tool_choice,strict,structured,controls,concurrency,cancel")
    args = ap.parse_args()
    cl = Client(args.base_url)
    st, models = cl.get("/v1/models")
    m = json.loads(models)["data"][0]
    global MODEL, SAME_ALONE, ALWAYS_THINKS
    MODEL = m["id"]
    st, conf = cl.get("/admin/config")
    if st == 200:
        conf = json.loads(conf)
        SAME_ALONE = conf.get("family") != "qwen3_5" or any(e["key"] == "engine.deterministic" and e["value"] for e in conf.get("settings", []))
    ALWAYS_THINKS = m["id"].startswith("nemochonk")
    check("/v1/models", st == 200 and m["id"] and m["display_name"] and m["max_model_len"] > 0, f"{m['id']} {m['max_model_len']}")
    for part in args.only.split(","):
        {"openai": openai_tests, "anthropic": anthropic_tests, "responses": responses_tests, "budget": budget_tests, "tool_choice": tool_choice_tests, "strict": strict_tool_tests,
         "structured": structured_tests, "controls": controls_tests, "concurrency": concurrency_tests, "cancel": cancel_tests}[part](cl)
    print("PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
