"""The thinking budget: what the server takes from a request, and how the scheduler closes the reasoning. No GPU."""

import collections
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import server  # noqa: E402
import worker  # noqa: E402

EOS, END, OPEN, MARK = 99, 63, 61, 50


class Matcher:
    def __init__(self):
        self.toks = []

    def consume_token(self, t):
        self.toks.append(t)

    def validate_tokens(self, ts):
        return len(ts)

    def is_accepting(self):
        return False


class Engine:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append(name)


def scheduler():
    s = object.__new__(worker.Scheduler)
    s.engine, s.eos, s.m, s.spec, s.sent = Engine(), {EOS}, collections.Counter(), True, []
    s.conn = type("Conn", (), {"send": lambda _, m: s.sent.append(m)})()
    s.alive, s.waiting, s.by_id, s.cur = [], collections.deque(), {}, None
    s.finish = lambda q, reason: setattr(q, "dead", reason)
    return s


def seq(budget, opens=(), max_new=100, stop=True, **req):
    q = worker.Seq("r", {"ids": [1, 2, 3], "max_new": max_new, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
                         "think": (list(opens), END, [MARK, END], budget), **req}, 0.0)
    q.started, q.fed, q.phase = True, 3, worker.DECODE
    q.stop_at = q.think_end()  # (as prefill_turn, whose spec_begin gets it as max_new)
    return q


def run(q, *steps):
    sch = scheduler()
    sch.alive, sch.cur = [q], q
    for s in steps:
        sch.emit(q, list(s))
    return sch


def test_an_open_reasoning_is_closed_where_the_budget_ends():
    q = seq(4)
    assert q.stop_at == 4
    sch = run(q, [10, 11], [12, 13])
    assert q.out == [10, 11, 12, 13, MARK, END] and q.eng_ids == [1, 2, 3] + q.out
    assert q.unsent == [MARK, END] and q.phase == worker.PREFILL and q.think_end() is None
    assert sch.engine.calls == ["checkpoint", "reset"] and sch.m["q27:thinking_budget_closed_total"] == 1


def test_an_answer_goes_on_past_the_budget():
    q = seq(4)
    sch = run(q, [10, END, 11, 12])  # (the engine stopped at 4 tokens: s runs on from its checkpoint)
    assert q.out == [10, END, 11, 12] and q.phase == worker.PREFILL and q.est_cached == 6 and not q.unsent
    assert sch.m["q27:thinking_budget_closed_total"] == 0 and q.think_end() is None


def test_the_end_of_the_output_comes_first():
    q = seq(4)
    run(q, [10, END, 11, EOS])
    assert q.dead == "stop" and q.out == [10, END, 11]
    q = seq(4, max_new=4)
    run(q, [10, 11, 12, 13])
    assert q.dead == "length" and q.out == [10, 11, 12, 13]


def test_a_budget_of_zero_starts_with_the_end():
    q = seq(0)
    assert q.out == [MARK, END] == q.unsent and q.eng_ids == [1, 2, 3, MARK, END]
    q = seq(0, force=(END, [70, 71]))
    assert q.out == [MARK, END, 70, 71] and q.force is None


def test_a_forced_call_follows():
    q = seq(2, force=(END, [70, 71]))
    run(q, [10, 11])
    assert q.out == [10, 11, MARK, END, 70, 71] and q.force is None


def test_a_grammar_follows():
    q = seq(2, grammar="g", grammar_after=[END])
    q.matcher = Matcher()
    run(q, [10, 11])
    assert q.gm is q.matcher and q.gm.toks == [] and q.out == [10, 11, MARK, END]
    q = seq(2, grammar="g", grammar_after=[END, 80])  # (free text, then the start of a call)
    q.matcher = Matcher()
    run(q, [10, 11])
    assert q.gm is None and q.grammar_after == [80]
    q = seq(2, opens=[OPEN], grammar="g")  # (one grammar with the reasoning in it)
    q.gm = q.matcher = Matcher()
    run(q, [OPEN, 10, 11])
    assert q.gm.toks == [OPEN, 10, 11, MARK, END]


def test_a_model_that_opens_its_reasoning_itself():
    q = seq(2, opens=[OPEN])
    assert q.stop_at == 3
    run(q, [OPEN, 10, 11])
    assert q.out == [OPEN, 10, 11, MARK, END]
    q = seq(2, opens=[OPEN])
    run(q, [20, 21, 22])  # (it answered without reasoning)
    assert q.out == [20, 21, 22] and q.phase == worker.PREFILL and not q.unsent


def test_the_request():
    of = server.thinking_budget_of
    for key in server.BUDGET_KEYS:
        assert of({key: 5})[0] == 5 and of({key: 0})[0] == 0 and of({key: -1})[0] is None
        for bad in (-2, 1.5, "5", True):
            with pytest.raises(server.ApiError):
                of({key: bad})
    th = {"thinking": {"type": "enabled", "budget_tokens": 1024}}
    assert of({})[0] is None and of(th, True)[0] == 1024 and of(th)[0] is None
    assert of({"thinking": {"type": "adaptive"}}, True)[0] is None
    assert of({"reasoning_budget_message": "x"})[1] == "x"
    with pytest.raises(server.ApiError):
        of({"reasoning_budget_message": 1})
