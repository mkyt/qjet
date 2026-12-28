"""The responses kept for previous_response_id (responses_store.py)."""

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from chat import responses_messages  # noqa: E402
from responses_store import Store  # noqa: E402


def user(text):
    return {"type": "message", "role": "user", "content": text}


def turn(store, n, given, previous=None, pad=0):
    """A request and its response resp_<n>: (its whole input)."""
    items, new = store.input(given, previous)
    out = [{"type": "reasoning", "id": f"rs_{n}", "summary": [], "content": [{"type": "reasoning_text", "text": f"why{n}"}]},
           {"type": "message", "id": f"msg_{n}", "role": "assistant", "content": [{"type": "output_text", "text": f"a{n}" + "x" * pad}]}]
    store.add({"id": f"resp_{n}", "output": out}, new, previous)
    return items


def texts(items):
    msgs = responses_messages({"input": items})[0]
    return [m.get("reasoning_content", "") + "|" + m["content"] for m in msgs]


def test_a_conversation_goes_on_from_any_of_its_responses():
    s = Store()
    turn(s, 1, "q1")
    turn(s, 2, [user("q2")], "resp_1")
    assert texts(s.input("q3", "resp_2")[0]) == ["|q1", "why1|a1", "|q2", "why2|a2", "|q3"]
    assert texts(s.input("other", "resp_1")[0]) == ["|q1", "why1|a1", "|other"]
    assert s.input("alone")[0] == [user("alone")]
    assert s.input(None)[0] is None  # (responses_messages reports it)


def test_item_references():
    s = Store()
    turn(s, 1, "q1")
    items, new = s.input([user("q1"), {"type": "item_reference", "id": "rs_1"}, {"type": "item_reference", "id": "msg_1"}, user("q2")])
    assert texts(items) == ["|q1", "why1|a1", "|q2"] and new == items
    with pytest.raises(ValueError, match="input.0: item 'msg_9' not found"):
        s.input([{"type": "item_reference", "id": "msg_9"}])


def test_unknown_deleted_and_broken():
    s = Store()
    with pytest.raises(ValueError, match="previous response with id 'resp_0' not found"):
        s.input("q", "resp_0")
    turn(s, 1, "q1")
    turn(s, 2, "q2", "resp_1")
    assert s.get("resp_1")["id"] == "resp_1" and s.delete("resp_1") and not s.delete("resp_1") and s.get("resp_1") is None
    with pytest.raises(ValueError, match="an earlier one"):
        s.input("q", "resp_2")
    assert s.delete("resp_2") and s.size == 0


def test_the_limit_keeps_the_conversations_in_use_whole():
    s = Store(limit=20000)
    turn(s, "a1", "q", pad=2000)
    turn(s, "a2", "q", "resp_a1", pad=2000)
    for i in range(12):
        turn(s, f"b{i}", "q", pad=1000)
        s.input("q", "resp_a2")
    assert s.size <= 20000 and s.get("resp_b0") is None and s.get("resp_a1") and s.get("resp_a2")
    assert s.size == sum(r.size for r in s.responses.values())
    # Unused, a conversation goes from its end: what is left can still be continued.
    left = Store(limit=14000)
    turn(left, 1, "q", pad=2000)
    turn(left, 2, "q", "resp_1", pad=2000)
    turn(left, 3, "q", pad=1500)
    turn(left, 4, "q", pad=1500)
    assert left.get("resp_2") is None and left.input("q", "resp_1")
    turn(s, "big", "q", pad=30000)
    assert s.size == 0 and json.dumps(list(s.responses)) == "[]"
