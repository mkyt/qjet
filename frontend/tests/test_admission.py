"""Admission of waiting requests (P7-14, worker.Scheduler.admit) against a fake engine: no GPU."""

import collections
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import worker  # noqa: E402


class FakeEngine:
    max_lanes = 8

    def __init__(self, free, ckpt_only=0, park=171):
        self.st = {"free_pages": free, "checkpoint_only_pages": ckpt_only, "park_pages": park, "checkpoints": 0,
                   "evicted": 0}

    def cache_stats(self):
        return dict(self.st)


class Conn:
    def __init__(self):
        self.sent = []

    def send(self, msg):
        self.sent.append(msg)


def scheduler(engine, seqs=8, **cfg):
    s = object.__new__(worker.Scheduler)
    s.engine, s.conn, s.engine_seqs, s.max_seqs = engine, Conn(), seqs, seqs
    s.info = {"vocab": 248320, "lane_cost": 0.25, "prefill_chunk": 16384, "prefill_shared": 4096}
    s.admit_kv, s.kv_reserve, s.min_tps = True, 4096, 0.0
    s.rates, s.blocked, s.held_until = {}, None, (None, 0.0)
    s.ckpt_min_gap = 0
    s.alive, s.waiting, s.m = [], collections.deque(), collections.Counter()
    s.configure(cfg)
    return s


def seq(rid, n, max_new=10_000, ids=None, started=False, fed=0, area=None, out=0):
    s = worker.Seq(rid, {"ids": ids if ids is not None else [rid * 100_000 + i for i in range(n)], "max_new": max_new,
                         "temperature": 1.0, "top_k": 20, "top_p": 0.95}, 0.0)
    s.started, s.fed, s.area, s.out = started, fed, area, [0] * out
    return s


def test_first_request_always_starts():
    sch = scheduler(FakeEngine(free=0))
    assert sch.admit(seq(1, 300_000))


def test_kv_room_counts_prompts_reserve_and_parking_area():
    run = seq(1, 6400, started=True, fed=6400)  # holds its pages; needs only the output reserve (64 pages)
    new = seq(2, 6400)                          # 100 pages + 64 reserve
    need = 64 + 100 + 64
    park = 171                                  # one more request: the running one may park
    sch = scheduler(FakeEngine(free=need + park))
    sch.alive = [run]
    assert sch.kv_room(new)
    sch.engine.st["free_pages"] -= 1
    assert not sch.kv_room(new)
    sch.engine.st["checkpoint_only_pages"] = 1  # pages only checkpoints hold count as room
    assert sch.kv_room(new)


def test_parked_request_already_holds_its_area():
    run = seq(1, 64, started=True, fed=64, area=0)
    cur = seq(2, 64, started=True, fed=64)
    new = seq(3, 64)
    need = 3 * 64 + 1                           # reserve of 3 requests + the new prompt
    sch = scheduler(FakeEngine(free=need + 171))  # 3 requests park 2 at most, 1 area is taken already
    sch.alive = [run, cur]
    assert sch.kv_room(new)
    sch.engine.st["free_pages"] -= 1
    assert not sch.kv_room(new)


def test_reserve_is_capped_by_max_new_and_prefix_shared_with_a_running_request():
    shared = list(range(12_800))
    run = seq(1, 0, ids=shared + [7] * 64, started=True, fed=12_864, max_new=64)
    new = seq(2, 0, ids=shared + [9] * 640, max_new=64)  # only the 640 new tokens need pages
    sch = scheduler(FakeEngine(free=1 + 10 + 1 + 171))
    sch.alive = [run]
    assert sch.live_prefix(new) == 12_800
    assert sch.kv_room(new)
    sch.engine.st["free_pages"] -= 1
    assert not sch.kv_room(new)


def test_admit_waits_on_kv_and_counts_once():
    sch = scheduler(FakeEngine(free=10))
    sch.alive = [seq(1, 64, started=True, fed=64)]
    new = seq(2, 64_000)
    assert not sch.admit(new)
    assert sch.blocked == "kv"
    sch.held_until = (None, 0.0)
    assert not sch.admit(new)
    assert sch.m['q27:admission_waits_total{reason="kv"}'] == 1
    sch.admit_kv = False
    sch.held_until = (None, 0.0)
    assert sch.admit(new) and sch.blocked is None


def test_admit_skips_rechecks_for_a_while():
    sch = scheduler(FakeEngine(free=10))
    sch.alive = [seq(1, 64, started=True, fed=64)]
    new = seq(2, 64_000)
    assert not sch.admit(new)
    sch.engine.st["free_pages"] = 10**6
    assert not sch.admit(new)  # (within ADMIT_RECHECK)
    sch.held_until = (None, 0.0)
    assert sch.admit(new)


def test_speed_floor():
    sch = scheduler(FakeEngine(free=10**6), min_seq_tps=100)
    sch.alive = [seq(i, 64, started=True, fed=64) for i in range(3)]
    new = seq(9, 64)
    assert sch.admit(new)              # nothing measured yet
    sch.rates = {3: [120.0, 1.0]}
    pred = 120.0 * (1 + 0.25 * 3) / (1 + 0.25 * 4)
    assert abs(sch.predicted_rate(4) - pred) < 1e-9 and pred > 100
    assert sch.admit(new)
    sch.rates[4] = [95.0, 1.0]         # measured beats the scaled estimate
    assert not sch.admit(new) and sch.blocked == "speed"


def test_measure_weighs_turns_by_time():
    sch = scheduler(FakeEngine(free=0))
    sch.measure(2, 200, 1.0)
    assert sch.rate(2) == 100.0
    sch.measure(2, 2, 0.1)             # a slow turn (a graph capture) counts for its 0.1 s only
    k = 1 - 0.1 / worker.RATE_WINDOW
    assert abs(sch.rate(2) - (100 * k + 1) / (k + 0.1)) < 1e-9 and sch.rate(2) > 90
    for _ in range(100):               # the old turns fade
        sch.measure(2, 100, 1.0)
    assert abs(sch.rate(2) - 50.0) < 1.0


def test_configure_clamps():
    sch = scheduler(FakeEngine(free=0), seqs=8, target_seqs=20, kv_reserve=-5, min_seq_tps=-1)
    assert (sch.max_seqs, sch.kv_reserve, sch.min_tps) == (8, 0, 0.0)
    sch.configure({"target_seqs": 0, "admit_kv": False})
    assert sch.max_seqs == 1 and sch.admit_kv is False
    st = sch.settings()
    assert st["target_seqs"] == 1 and st["engine_seqs"] == 8


class KvFull(RuntimeError):
    pass


class EngineError(RuntimeError):
    pass


def kvfull_scheduler(n):
    """n started requests in prefill (arrival order); the turn of any request runs out of KV pages."""
    sch = scheduler(FakeEngine(free=0))
    sch.KvFull, sch.EngineError, sch.cur, sch.engine.pos = KvFull, EngineError, None, 0
    sch.engine.seq_suspend = lambda area: None
    sch.alive = [seq(i, 4096, started=True, fed=2048, area=i) for i in range(n)]
    for i, o in enumerate(sch.alive):
        o.arrival = float(i)

    def full(s):
        raise KvFull()
    sch.prefill_turn = full
    sch.finish = lambda s, reason: setattr(s, "dead", reason)
    return sch


def test_kvfull_latest_request_suspends_itself_and_waits_at_the_head():
    sch = kvfull_scheduler(3)
    first, _, last = sch.alive
    sch.waiting.append(seq(9, 64))
    sch._guarded("prefill", last)
    assert last not in sch.alive and sch.waiting[0] is last and not last.started
    assert last.preempted == 1 and first.preempted == 0


def test_kvfull_earlier_request_suspends_the_latest_and_retries():
    sch = kvfull_scheduler(2)
    first, last = sch.alive
    tries = []

    def turn(s):
        tries.append(s)
        if len(tries) == 1:
            raise KvFull()
    sch.prefill_turn = turn
    sch._guarded("prefill", first)
    assert tries == [first, first] and sch.alive == [first] and list(sch.waiting) == [last]


def test_kvfull_alone_ends_with_length():
    sch = kvfull_scheduler(1)
    only = sch.alive[0]
    sch._guarded("prefill", only)
    assert only.dead == "length"


@pytest.mark.parametrize("error, goes_on", [(EngineError, True), (RuntimeError, False)])
def test_engine_errors_fail_the_request_or_end_the_process(error, goes_on):
    # An EngineError is the request's (whatever its text says); any other one leaves the engine unusable.
    sch = kvfull_scheduler(2)
    first, last = sch.alive
    sch.finish = lambda s, reason, **kw: setattr(s, "dead", reason)
    sch.engine.reset = lambda: None

    def turn(s):
        raise error("cudaMemcpy failed")
    sch.prefill_turn = turn
    if goes_on:
        sch._guarded("prefill", first)
        assert first.dead == "error" and not last.dead
        assert ("error", first.rid, "cudaMemcpy failed") in sch.conn.sent
    else:
        with pytest.raises(RuntimeError, match="cudaMemcpy"):
            sch._guarded("prefill", first)
        assert not sch.conn.sent


def test_suspended_request_waits_for_room_without_admit_kv():
    sch = scheduler(FakeEngine(free=10), admit_kv=False)
    sch.alive = [seq(1, 64, started=True, fed=64)]
    new = seq(2, 64_000)
    assert sch.admit(new)
    new.preempted = 1
    assert not sch.admit(new) and sch.blocked == "kv"


def test_malformed_request_fails_alone():
    # (the server rejects these first; the worker must not die if one gets through)
    sch = scheduler(FakeEngine(free=10_000))
    base = {"max_new": 8, "temperature": 1.0, "top_k": 20, "top_p": 0.95}
    for rid, req in enumerate([dict(base, ids=[1, 2], seed=[1]), dict(base, ids=[1, -5]),
                               dict(base, ids=[1, sch.info["vocab"]]), dict(base, ids=[1, 2.5]), dict(base, ids=[2**40])]):
        sch.submit(rid, req)
        assert sch.conn.sent[-1][:2] == ("error", rid) and sch.conn.sent[-1][-1] == 400
    assert not sch.waiting


def test_prefill_pick_ages_waiting_requests():
    sch = scheduler(FakeEngine(free=10_000))
    sch.credit, sch.batch = 0.0, False
    now = worker.time.time()
    long_old = seq(1, 14_000)
    short_new = seq(2, 6_500)
    # When both just arrived, the shorter prompt goes first.
    long_old.arrival, short_new.arrival = now, now
    sch.alive = [long_old, short_new]
    assert sch.pick() == ("prefill", short_new)
    # After waiting enough for aging to overcome the 7.5K difference, the older prompt goes first.
    long_old.arrival = now - 5.0
    assert sch.pick() == ("prefill", long_old)


def _finish_scheduler():
    class ResetEngine(FakeEngine):
        def __init__(self):
            super().__init__(free=100)
            self.calls = []

        def checkpoint(self):
            self.calls.append("checkpoint")

        def reset(self):
            self.calls.append("reset")

    eng = ResetEngine()
    sch = scheduler(eng)
    sch.cur = None
    sch.by_id = {}
    sch.history = collections.deque(maxlen=64)
    sch.decoder = None
    sch.returns = collections.deque()
    return sch, eng


def test_finish_cur_resets_when_other_requests_alive_or_cancelled():
    # When another request stays alive (e.g. continuing in batch_turn), finishing self.cur must reset it so its KV
    # pages are freed instead of staying pinned.
    sch, eng = _finish_scheduler()
    a, b = seq(1, 64, started=True, fed=64), seq(2, 64, started=True, fed=64, area=0)
    sch.alive, sch.by_id, sch.cur = [a, b], {1: a, 2: b}, a
    sch.finish(a, "stop")
    assert eng.calls == ["checkpoint", "reset"] and sch.cur is None

    # Cancelled running request must always reset even when idle.
    sch, eng = _finish_scheduler()
    a = seq(1, 64, started=True, fed=64)
    sch.alive, sch.by_id, sch.cur = [a], {1: a}, a
    sch.finish(a, "cancelled", save=False)
    assert eng.calls == ["reset"] and sch.cur is None

    # Normal finish when idle keeps self.cur for zero-copy multi-turn continuation (prefix_begin fast path).
    sch, eng = _finish_scheduler()
    a = seq(1, 64, started=True, fed=64)
    sch.alive, sch.by_id, sch.cur = [a], {1: a}, a
    sch.finish(a, "stop")
    assert eng.calls == ["checkpoint"] and sch.cur is a


def test_idle_cache_growth_stops_when_no_slot_was_added():
    # Idle polls allocate state slots one by one until cache_grow returns 0 (all are, or host memory is short).
    class GrowEngine(FakeEngine):
        left, calls = 2, 0

        def cache_grow(self, n):
            self.calls += 1
            self.left -= 1
            return int(self.left >= 0)

    class IdleConn(Conn):
        def poll(self, timeout):
            return False

    eng = GrowEngine(free=100)
    sch = scheduler(eng)
    sch.conn, sch.cache_full, sch.returns, sch.decoder = IdleConn(), False, collections.deque(), None
    for _ in range(5):
        sch.poll(True)
    assert sch.cache_full and eng.calls == 3


def test_prefill_chunk_is_the_engines_and_shorter_beside_other_requests():
    class PrefillEngine(FakeEngine):
        def prefill(self, ids, budget, spec):
            self.budget = budget
            return budget

    sch = scheduler(PrefillEngine(free=100))
    sch.load, sch.spec, sch.share, sch.credit = lambda s: None, False, 0.5, 0.0
    a, b = seq(1, 40_000), seq(2, 40_000)
    sch.alive = [a]
    sch.prefill_turn(a)
    assert sch.engine.budget == 16384
    sch.alive = [a, b]
    sch.prefill_turn(a)
    assert sch.engine.budget == 4096 and a.fed == 16384 + 4096


def test_share_with_skips_started_leader_without_planned_cut():
    sch = scheduler(FakeEngine(free=10_000))
    sch.by_id, sch.history, sch.im_start, sch.user, sch.breaks = {}, [], -1, -2, set()
    shared = list(range(1024))
    # Leader already started prefill without planning a checkpoint at the shared boundary (1024).
    leader = seq(1, 0, ids=shared + [10] * 128, started=True, fed=512)
    leader.at = []
    sch.alive = [leader]

    # First follower skips the unplanned started leader and plans a checkpoint at 1024 itself.
    sch.submit(2, {"ids": shared + [20] * 128, "max_new": 64, "temperature": 0.0, "top_k": 20, "top_p": 0.95})
    f1 = sch.by_id[2]
    assert f1.share_with is None
    assert 1024 in f1.at

    # Second follower attaches to the first follower (not started yet) and shares the planned cut at 1024.
    sch.submit(3, {"ids": shared + [30] * 128, "max_new": 64, "temperature": 0.0, "top_k": 20, "top_p": 0.95})
    f2 = sch.by_id[3]
    assert f2.share_with is f1 and f2.share_len == 1024
    assert 1024 in f1.at


def test_share_with_a_started_leader_takes_the_checkpoint_it_planned():
    sch = scheduler(FakeEngine(free=10_000))
    sch.by_id, sch.history, sch.im_start, sch.user, sch.breaks = {}, [], -1, -2, set()
    shared = list(range(4096))
    leader = seq(1, 0, ids=shared + [10] * 128, started=True, fed=512)
    leader.at = [3990]  # (a message ends a little before the prompts part: saved at 3968)
    sch.alive = [leader]
    req = {"max_new": 64, "temperature": 0.0, "top_k": 20, "top_p": 0.95}
    sch.submit(2, {"ids": shared + [20] * 128, **req})
    assert sch.by_id[2].share_with is leader and sch.by_id[2].share_len == 3968

    # A plan far short of the shared prefix: the follower takes what there is and saves the rest for the next one.
    leader.at = [1024]
    sch.waiting.clear()
    sch.submit(3, {"ids": shared + [30] * 128, **req})
    f = sch.by_id[3]
    assert f.share_with is leader and f.share_len == f.reusable == 1024 and 4096 in f.at
    # One it has passed: nothing to wait for, and the prefix does not count as reusable.
    leader.fed = 2048
    sch.waiting.clear()
    sch.submit(4, {"ids": shared + [40] * 128, **req})
    f = sch.by_id[4]
    assert f.share_with is None and f.reusable == 0 and 4096 in f.at


def test_checkpoints_at_least_a_gap_apart():
    sch = scheduler(FakeEngine(free=10_000))
    sch.im_start, sch.user, sch.breaks = -1, -2, {-3}
    system, turn = [-1] + [5] * 2999, [-1] + [6] * 99
    # An agent's turn: the system prompt's end and the prompt's last checkpoint stay, the one 100 tokens before goes.
    p = system + turn + turn + [-1, 7]
    assert sch.checkpoints(p, 0) == [3000, 3100, 3200]
    sch.ckpt_min_gap = 1024
    assert sch.checkpoints(p, 0) == [3000, 3200]
    assert sch.checkpoints(p, 3150) == [3000, 3150, 3200]  # (a prefix shared with another request: always)
    # A document, a blank line, a question: the document's end stays, not the question's.
    p = system + [-1, -2] + [8] * 5000 + [-3] + [9] * 200 + [-1, 7]
    assert sch.checkpoints(p, 0) == [3000, 8003]
    sch.ckpt_min_gap = 0
    assert sch.checkpoints(p, 0) == [3000, 8003, 8203]


def test_a_batched_step_takes_what_the_engine_can_step_together():
    sch = scheduler(FakeEngine(free=10_000), seqs=16)
    sch.batch, sch.credit = True, 0.0
    sch.alive = [seq(i, 64, started=True, fed=64, area=i if i < 11 else None) for i in range(12)]
    for i, s in enumerate(sch.alive):
        s.phase, s.last_run = worker.DECODE, float(-i)
    kind, first = sch.pick()
    assert kind == "batch" and [s.rid for s in first] == list(range(4, 12))  # (by area, the running one last)
    for s in first:
        s.last_run = 1.0
    assert {0, 1, 2, 3} <= {s.rid for s in sch.pick()[1]}
