"""Switching models by a request (server.model_switch: switching.py, Server.switch_to, reconcile.py) with fake engine
processes and a fake model_setup: no GPU, no weights."""

import http.client
import json
import os
import pathlib
import sys
import threading
import time
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import config  # noqa: E402
import launch  # noqa: E402
import reconcile  # noqa: E402
import server  # noqa: E402
import switching  # noqa: E402
from test_idle_unload import Client, Hub, until  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- names


@pytest.mark.parametrize("model, want", [("a", "a"), ("A", "a"), ("Mine", "b"), ("mine", "b"), ("claude-local", "b"), ("Claude-Local", "b"),
                                         ("b", None), ("claude", None), ("", None)])
def test_what_a_name_means(model, want):
    assert switching.Names({"a": ("a", []), "b": ("Mine", ["claude-local"])}).profile_of(model) == want


# ---------------------------------------------------------------- the gate


class Model:
    """A gate over a model with a name; switches take until `go`, or fail."""

    def __init__(self):
        self.now, self.t, self.switches = "A", 0.0, []
        self.go, self.error = threading.Event(), None
        self.go.set()
        self.gate = switching.Gate(clock=lambda: self.t)

    def switch(self, to):
        self.switches.append(to)
        assert self.go.wait(5)
        if self.error:
            raise self.error
        self.now = to

    def enter(self, name, hold=30, force=False):
        self.gate.enter(lambda now: name, lambda: self.now, self.switch, hold, force)

    def later(self, name):
        out = {}

        def run():
            try:
                self.enter(name)
                out["model"] = self.now
            except Exception as e:  # noqa: BLE001
                out["error"] = e
        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t, out


def test_a_request_switches_an_unused_model_and_then_uses_it():
    m = Model()
    m.enter("B")
    assert m.now == "B" and m.gate.active == 1
    with pytest.raises(switching.Busy, match="B is in use .1 request running") as e:
        m.enter("A")
    assert e.value.retry_after == 30


def test_the_model_stays_for_the_hold_after_the_last_response():
    m = Model()
    m.enter("A")
    m.t = 100
    m.gate.leave()
    m.t = 112.5
    with pytest.raises(switching.Busy, match="can be loaded in 18 s") as e:
        m.enter("B")
    assert e.value.retry_after == 18 and m.switches == []
    m.t = 130
    m.enter("B")
    assert m.now == "B"


def test_without_a_hold_only_running_requests_count():
    m = Model()
    m.enter(None)
    with pytest.raises(switching.Busy) as e:
        m.enter("B", hold=0)
    assert e.value.retry_after == 1
    m.gate.leave()
    m.enter("B", hold=0)
    assert m.now == "B"


def test_without_a_hold_a_response_that_just_ends_is_waited_for():
    m = Model()
    m.enter("A")
    threading.Timer(0.05, m.gate.leave).start()
    m.enter("B", hold=0)
    assert m.now == "B" and m.gate.active == 1


def test_during_a_switch_the_same_model_waits_and_another_is_refused():
    m = Model()
    m.go.clear()
    first, a = m.later("B")
    assert until(lambda: m.gate.switching())
    rest = [m.later("B"), m.later(None)]
    with pytest.raises(switching.Busy, match="loading B"):
        m.enter("C")
    with pytest.raises(switching.Busy, match="loading B"):
        m.enter("A")
    assert not a and not any(out for _, out in rest)
    m.go.set()
    for t in (first, *(t for t, _ in rest)):
        t.join(5)
    assert [a, *(out for _, out in rest)] == [{"model": "B"}] * 3
    assert m.switches == ["B"] and m.gate.active == 3


def test_a_failed_load_is_told_to_all_that_waited_and_not_tried_again_at_once():
    m = Model()
    m.go.clear()
    m.error = server.ApiError(503, "too little VRAM")
    m.error.cooldown = True
    first, a = m.later("B")
    assert until(lambda: m.gate.switching())
    second, b = m.later("B")
    other, c = m.later(None)
    time.sleep(0.05)
    m.go.set()
    for t in (first, second, other):
        t.join(5)
    assert str(a["error"]) == str(b["error"]) == "too little VRAM" and c == {"model": "A"}
    m.gate.leave()
    with pytest.raises(server.ApiError):
        m.enter("B", hold=0)
    assert m.switches == ["B"]
    m.t += switching.Gate.FAIL_S
    m.error = None
    m.enter("B", hold=0)
    assert m.now == "B" and m.switches == ["B", "B"]


def test_a_profile_that_cannot_be_served_is_tried_again_by_the_next_request():
    m = Model()
    m.error = server.ApiError(400, "not downloaded")
    for _ in range(2):
        with pytest.raises(server.ApiError):
            m.enter("B")
    assert m.switches == ["B", "B"] and m.gate.active == 0 and not m.gate.switching()


def test_force_takes_a_model_in_use():
    m = Model()
    m.enter("A")
    m.enter("B", force=True)
    assert m.now == "B" and m.gate.active == 2


def test_many_clients_never_share_the_engine_between_models():
    gate, now, using, bad = switching.Gate(), ["A"], {"A": 0, "B": 0}, []
    lock, done = threading.Lock(), {"A": 0, "B": 0}

    def switch(to):
        with lock:
            if any(using.values()):
                bad.append(dict(using))
        time.sleep(0.001)
        now[0] = to

    def client(name):
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            try:
                gate.enter(lambda _: name, lambda: now[0], switch, hold=0)
            except switching.Busy:
                time.sleep(0.0005)
                continue
            with lock:
                using[name] += 1
                done[name] += 1
                if now[0] != name:
                    bad.append(name)
            time.sleep(0.0005)
            with lock:
                using[name] -= 1
            gate.leave()
            time.sleep(0.001)

    threads = [threading.Thread(target=client, args=(n,)) for n in "AABB"]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not bad and gate.active == 0 and min(done.values()) > 0


# ---------------------------------------------------------------- the server with fake engines


class Tok:
    template_path = path = "x"

    def __init__(self, weights):
        self.weights = weights

    def encode(self, text):
        return [len(self.weights)] * len(text)


class Engine(Client):
    """Refuses to load, or dies loading, the weights in `refuse` / `dies`."""
    refuses, dies, load_s = {}, set(), 0.0

    def start(self):
        w = self.cfg["weights"]
        self.loads = [*getattr(self, "loads", []), w]
        Client.refuse = self.refuses.get(w)
        self.load = 0.2 if w in self.dies else self.load_s  # (dead before it is ready)
        super().start()
        if w in self.dies:
            self.proc.terminate()


@pytest.fixture
def make(monkeypatch, tmp_path):
    """make(server settings) -> (Server, its engine, the settings file); two profiles, x and y (and gone: not downloaded)."""
    monkeypatch.setattr(server, "HUB", Hub())
    monkeypatch.setattr(server, "MODEL_NAME", "x-api")
    monkeypatch.setattr(server, "set_engine_env", lambda _root: [])
    monkeypatch.setattr(server.models, "of", lambda _t: types.SimpleNamespace(
        pads=lambda _tok: {}, video=False, efforts={}, renamed_kv={}, defaults={}, specs=(), name="fake"))
    monkeypatch.setattr(config, "family_of", lambda *_: "qwen3_5")
    environ = {k: v for k, v in os.environ.items() if not any(s.env == k for s in config.SCHEMA)}
    monkeypatch.setattr(os, "environ", environ)
    path = tmp_path / "qjet.toml"
    environ["QJET_CONFIG"] = str(path)
    (tmp_path / "profiles").mkdir()
    for n in ("x", "y", "gone"):
        (tmp_path / "profiles" / f"{n}.toml").write_text(f'[model]\nweights = "{n}-weights"\nserved_model_name = "{n}-api"\naliases = ["{n}"]\n')

    def model_dir(w):
        if w not in ("x-weights", "y-weights"):
            raise FileNotFoundError(f"{w}: not downloaded")

    def model_setup():
        w = environ["WEIGHTS"]
        try:
            model_dir(w)
        except FileNotFoundError as e:
            raise server.SetupError(str(e)) from None
        return types.SimpleNamespace(weights=w, tok=Tok(w), launch=types.SimpleNamespace(close=lambda: None, settings={"weights": w}),
                                     cfg={"weights": w, "model_type": "fake", "env": {}}, max_tokens=4096,
                                     note=None, derived=[])

    monkeypatch.setattr(server, "model_dir", model_dir)
    monkeypatch.setattr(server, "model_setup", model_setup)
    Engine.refuses, Engine.dies = {}, set()
    made = []

    def build(text="model_switch = true\n", autostart=True, idle=0.0, **env):
        environ.update(env)
        path.write_text(f'profile = "x"\n[server]\n{text}')
        env_ = config.Environ(environ)
        resolved = config.Config(environ=env_.own).resolve()
        env_.apply(resolved)
        m = model_setup()
        Client.load, Client.hold = 0.0, False
        eng = Engine(m.cfg, autostart=autostart, idle_unload=idle)
        srv = server.Server(eng, m.tok, m.max_tokens, m.launch)
        srv.environ, srv.resolved = env_, resolved
        made.append(eng)
        if autostart:
            assert eng.ready.wait(5)
        return srv, eng, path

    yield build
    for e in made:
        e.stopping = True
        e.stop()


def generate(srv, model):
    """A generation request's way through the server: the gate, the engine, the end of the response."""
    srv.enter(model)
    try:
        q = srv.engine.submit({}, srv.model_gen)[1]
        assert q.get(timeout=5)[0] == "done"
        return srv.resolved.profile
    finally:
        srv.gate.leave()


def test_a_request_switches_the_engine_and_the_file_stays(make):
    srv, eng, path = make("model_switch = true\nmodel_switch_idle_s = 0\n")
    text = path.read_text()
    assert generate(srv, "x-api") == "x" and generate(srv, None) == "x"
    assert generate(srv, "y") == "y" and server.MODEL_NAME == "y-api" and srv.switched == "y"
    assert generate(srv, "Y-API") == "y" and generate(srv, "") == "y"
    assert generate(srv, "x-api") == "x"
    assert eng.loads == ["x-weights", "y-weights", "x-weights"] and path.read_text() == text


def test_the_hold_is_a_setting(make):
    srv, eng, _ = make("model_switch = true\nmodel_switch_idle_s = 0.4\n")
    generate(srv, "x")
    with pytest.raises(server.ApiError) as e:
        generate(srv, "y")
    assert e.value.code == 503 and e.value.retry_after == 1 and srv.gate.active == 0
    time.sleep(0.45)
    assert generate(srv, "y") == "y"


def test_the_default_hold_is_30_s_and_the_default_is_off(make):
    srv, eng, _ = make("")
    assert srv.setting("server.model_switch_idle_s") == 30
    assert generate(srv, "y") == "x" and eng.loads == ["x-weights"] and srv.model_cards() == []


def test_an_engine_unloaded_when_idle_is_switched_at_once(make):
    srv, eng, _ = make(idle=0.3)
    generate(srv, "x")
    assert until(lambda: eng.on_demand == "unloaded" and eng.state() == "stopped")
    assert generate(srv, "y") == "y" and eng.loads == ["x-weights", "y-weights"]


def test_an_engine_stopped_by_hand_stays_stopped(make):
    srv, eng, _ = make()
    eng.control("stop")
    with pytest.raises(server.ApiError, match="the engine is stopped"):
        generate(srv, "y")
    assert eng.loads == ["x-weights"] and srv.resolved.profile == "x"
    srv.enter(None, profile="y")  # (POST /admin/engine: asked for)
    assert eng.loads[-1] == "y-weights" and eng.ready.is_set()


def test_weights_not_downloaded_unload_nothing(make):
    srv, eng, _ = make()
    with pytest.raises(server.ApiError, match="not downloaded") as e:
        generate(srv, "gone")
    assert e.value.code == 400 and eng.ready.is_set() and generate(srv, "x") == "x" and eng.loads == ["x-weights"]
    assert os.environ["WEIGHTS"] == "x-weights"


@pytest.mark.parametrize("how", ["refused", "died"])
def test_a_load_that_fails_goes_back_to_the_model_before(make, how):
    srv, eng, _ = make("model_switch = true\nmodel_switch_idle_s = 0\n")
    if how == "refused":
        Engine.refuses = {"y-weights": "not enough VRAM"}
    else:
        Engine.dies = {"y-weights"}
    with pytest.raises(server.ApiError, match="not enough VRAM" if how == "refused" else "did not start") as e:
        generate(srv, "y")
    assert e.value.code == 503 and e.value.retry_after == 60 and "x is served again" in str(e.value)
    assert eng.loads == ["x-weights", "y-weights", "x-weights"] and srv.switched is None
    assert generate(srv, "x") == "x" and server.MODEL_NAME == "x-api" and os.environ["WEIGHTS"] == "x-weights"
    with pytest.raises(server.ApiError):
        generate(srv, "y")  # (the same answer, no other try)
    assert len(eng.loads) == 3


def test_an_error_on_the_way_leaves_a_server_that_loads_again(make, monkeypatch):
    srv, eng, _ = make("model_switch = true\nmodel_switch_idle_s = 0\n")
    with monkeypatch.context() as m:
        m.setattr(srv, "set_model", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            generate(srv, "y")
    assert generate(srv, "x") == "x" and generate(srv, "y") == "y"


def test_a_name_that_is_no_models_is_not_found(make):
    srv, eng, path = make()
    for name in ("anything", "qwen3_5", "claude"):
        with pytest.raises(server.ApiError, match="Models: x-api, y-api .GET") as e:
            generate(srv, name)
        assert e.value.code == 404 and srv.gate.active == 0
    path.write_text("not toml")  # (the model in use has its name whatever the files say)
    srv._names = None
    assert generate(srv, "x-api") == "x" and eng.loads == ["x-weights"]


def test_with_weights_of_the_environment_names_mean_nothing(make):
    srv, eng, _ = make(WEIGHTS="x-weights")
    assert any("requests cannot switch" in n for n in srv.resolved.notes) and srv.model_cards() == []
    assert generate(srv, "y") == "x" and generate(srv, "anything") == "x" and eng.loads == ["x-weights"]
    with pytest.raises(server.ApiError, match="WEIGHTS in the server's environment") as e:
        srv.enter(None, profile="y", force=True)
    assert e.value.code == 400


def test_over_http_with_retry_after_and_the_models_list(make, monkeypatch):
    srv, eng, _ = make()
    monkeypatch.setattr(server, "API_KEY", None)
    monkeypatch.setattr(server.Handler, "srv", srv, raising=False)
    httpd = server.HTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def call(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        c.request(method, path, body=None if body is None else json.dumps(body), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        out = r.status, json.loads(r.read()), r.getheader("Retry-After")
        c.close()
        return out

    try:
        st, d, _ = call("GET", "/v1/models")
        assert st == 200 and [(m["id"], m["loaded"]) for m in d["data"]] == [("x-api", True), ("y-api", False)]
        assert [m["display_name"] for m in d["data"]] == ["fake (x)", "fake (y)"]
        assert [call("GET", f"/v1/models/{n}")[1]["id"] for n in ("y-api", "Y", "X")] == ["y-api", "y-api", "x-api"]
        assert call("GET", "/v1/models/gone")[0] == 404
        st, d, _ = call("POST", "/tokenize", {"model": "z", "prompt": "ab"})
        assert st == 404 and d["error"]["type"] == "model_not_found" and "x-api, y-api" in d["error"]["message"]
        st, d, _ = call("POST", "/v1/messages/count_tokens", {"model": "claude-x", "messages": []})
        assert st == 404 and d["error"]["type"] == "not_found_error"
        assert call("POST", "/tokenize", {"model": "y", "prompt": "ab"})[1]["tokens"] == [9, 9]
        assert srv.resolved.profile == "y" and until(lambda: srv.gate.active == 0)
        st, d, retry = call("POST", "/tokenize", {"model": "x", "prompt": "ab"})
        assert st == 503 and retry == "30" and d["error"]["type"] == "overloaded_error" and "in use" in d["error"]["message"]
        st, d, retry = call("POST", "/v1/messages/count_tokens", {"model": "x", "messages": []})
        assert st == 503 and retry and d["type"] == "error" and d["error"]["type"] == "overloaded_error"
        assert call("POST", "/admin/engine", {"action": "switch", "profile": "x"})[0] == 503
        st, d, _ = call("POST", "/admin/engine", {"action": "switch", "profile": "x", "force": True})
        assert st == 200 and d["profile"] == "x" and d["state"] == "ready"
        assert call("POST", "/admin/engine", {"action": "switch"})[0] == 400
        assert call("POST", "/admin/engine", {"action": "switch", "profile": "nothing", "force": True})[0] == 400
    finally:
        httpd.shutdown()


# ---------------------------------------------------------------- the settings files while a request's profile is in use


def follow(srv, path):
    args = types.SimpleNamespace(host="127.0.0.1", port=0)
    real = reconcile.Reconciler.start
    reconcile.Reconciler.start = lambda self: None  # (polled by the test)
    try:
        server.follow_settings(srv, None, args, from_copy=False)
    finally:
        reconcile.Reconciler.start = real
    return srv.settings_watch


def settle(rec):
    t = time.monotonic()
    rec.poll(now=t)
    rec.poll(now=t + reconcile.SETTLE_S + 0.1)


def test_a_change_of_the_file_keeps_the_profile_a_request_switched_to(make):
    srv, eng, path = make("model_switch = true\nmodel_switch_idle_s = 0\n")
    rec = follow(srv, path)
    generate(srv, "y")
    config.write_settings(path, {"server": {"model_switch_idle_s": 5}})
    settle(rec)
    assert srv.setting("server.model_switch_idle_s") == 5 and srv.resolved.profile == "y" and eng.loads[-1] == "y-weights"
    assert rec.state()["switched"] == "y"
    assert reconcile.last_good(path).with_name("profiles").joinpath("x.toml").is_file()  # (what a start needs)
    config.write_settings(path, {"profile": "gone"})  # (another profile chosen in the file: waits for its weights)
    settle(rec)
    assert rec.waiting and srv.resolved.profile == "y"
    config.write_settings(path, {"profile": "x"})
    settle(rec)
    assert srv.resolved.profile == "x" and srv.switched is None and until(eng.ready.is_set)
    with pytest.raises(server.ApiError, match="in use"):  # (a profile just chosen in the settings is not taken away)
        generate(srv, "y")


def test_choosing_the_files_profile_again_ends_the_switch(make):
    srv, eng, path = make("model_switch = true\nmodel_switch_idle_s = 0\n")
    rec = follow(srv, path)
    generate(srv, "y")
    settle(rec)
    assert srv.resolved.profile == "y"
    time.sleep(0.01)
    assert config.write_settings(path, {"profile": "x"})["written"] == []
    settle(rec)
    assert srv.resolved.profile == "x" and srv.switched is None and eng.loads[-1] == "x-weights"


def test_a_renamed_profile_keeps_its_model_loaded(make):
    srv, eng, path = make("model_switch = true\nmodel_switch_idle_s = 0\n")
    rec = follow(srv, path)
    for n in "xy":  # (their ids are their names)
        (path.parent / f"profiles/{n}.toml").write_text(f'[model]\nweights = "{n}-weights"\n')
    settle(rec)
    eng.ready.wait(5)
    eng.loads.clear()
    srv.enter("x")  # (also while a request runs)
    config.rename_profile(path, "x", "first")
    settle(rec)
    assert srv.resolved.profile == server.MODEL_NAME == "first" and eng.loads == [] and rec.pending is None
    srv.gate.leave()
    with pytest.raises(server.ApiError, match="no model 'x'"):
        srv.enter("x")
    assert generate(srv, "first") == "first"
    # The profile a request switched to, then the file's while that one is in use.
    assert generate(srv, "y") == "y"
    config.rename_profile(path, "y", "second")
    settle(rec)
    assert srv.resolved.profile == srv.switched == server.MODEL_NAME == "second"
    config.rename_profile(path, "first", "x")
    settle(rec)
    assert srv.resolved.profile == "second" and eng.loads == ["y-weights"]
    assert generate(srv, "x") == "x"


def test_settings_over_http_are_the_running_servers_only(make, monkeypatch):
    srv, eng, path = make("")
    rec = follow(srv, path)
    before = {f: f.read_text() for f in [path, *path.parent.glob("profiles/*.toml")]}
    monkeypatch.setattr(server, "API_KEY", None)
    monkeypatch.setattr(server.Handler, "srv", srv, raising=False)
    httpd = server.HTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(**body):
        c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        c.request("POST", "/admin/settings", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        out = r.status, json.loads(r.read())
        c.close()
        return out

    try:
        st, d = post(server={"idle_unload_s": 60, "model_switch": True, "model_switch_idle_s": 0})
        assert st == 200 and d["effect"] == "now" and eng.idle_unload == 60 and srv.switches() and eng.loads == ["x-weights"]
        assert generate(srv, "y") == "y"  # (they stay with a profile a request switches to)
        assert srv.setting("server.idle_unload_s") == 60
        st, d = post(profile="x", values={"request_defaults.temperature": 0.25})
        assert st == 200 and d["profile"] == "x" and until(eng.ready.is_set) and eng.loads[-1] == "x-weights"
        assert srv.switched is None and srv.defaults["temperature"] == 0.25
        srv.gate.leave() if srv.gate.active else None
        st, d = post(profile="y")
        assert st == 200 and d["temporary"][0] == {"key": "profile", "value": "y", "file": "x"} and srv.resolved.profile == "y"
        for bad in ({"save_as": "new"}, {"base": "1"}, {"server": {"port": 1}}, {"profile": "nothing"}):
            st, d = post(**bad)
            assert st == 400, (bad, d)
        st, d = post(reset=True)
        assert st == 200 and d["temporary"] == [] and srv.resolved.profile == "x" and eng.idle_unload == 0 and not srv.switches()
        assert {f: f.read_text() for f in before} == before and len(list(path.parent.glob("profiles/*.toml"))) == len(before) - 1
        assert not rec.waiting and not rec.pending
    finally:
        httpd.shutdown()


# ---------------------------------------------------------------- a changed setting reaches the engine


def another(s):
    """A valid value of setting s that is not its default."""
    default = s.default_for("qwen3_5")
    if s.kind == "choice":
        return next(c for c in s.choices if c != default)
    if s.kind == "bool":
        return not default
    if s.kind in ("int", "float"):
        v = (default or 0) + (64 if s.kind == "int" else 1.0)
        return max(s.lo or 0, v if s.hi is None or v <= s.hi else s.lo)
    return ["a"] if s.kind == "list" else "1"


def test_every_changed_setting_leaves_the_environment_of_a_fresh_start(make, monkeypatch):
    """Whatever the files change while the server runs, the next engine gets the environment that a server started with
    those files gives it: the changed variables and the engine's defaults."""
    srv, _, path = make(autostart=False)
    setup = server.model_setup

    def model_setup():
        m = setup()
        m.derived = launch.set_engine_env(ROOT)
        return m

    monkeypatch.setattr(server, "model_setup", model_setup)
    srv.derived = launch.set_engine_env(ROOT)
    rec = follow(srv, path)
    mine, now = path.with_name("profiles") / "x.toml", os.environ
    base = mine.read_text()

    def fresh():
        monkeypatch.setattr(os, "environ", dict(srv.environ.own))
        try:
            e = config.Environ()
            e.apply(e.config().resolve())
            launch.set_engine_env(ROOT)
            return os.environ
        finally:
            monkeypatch.setattr(os, "environ", now)

    assert now == fresh() and now["QJET_KV_RAM_GIB"] == "4"
    tried = [s for s in config.SCHEMA if s.env and s.apply != "server" and s.key not in ("profile", "model.weights")]
    assert len(tried) > 30
    for s in tried:
        for value in (another(s), None):  # (set, then taken out again)
            config.write_settings(path, {"server": {s.key: value}} if config.is_global(s) else {"profile": "x", "values": {s.key: value}})
            settle(rec)
            assert not (rec.error or rec.waiting or rec.pending), s.key
            assert now == fresh(), (s.key, value)
            assert value is None or srv.resolved[s.key] == value, s.key
    for text, want in ((base + '[env]\nQ27_TEST_SWITCH = "1"\n', "1"), (base, None)):
        mine.write_text(text)
        settle(rec)
        assert now.get("Q27_TEST_SWITCH") == want and now == fresh()


def test_a_change_of_env_restarts_the_engine(make):
    srv, eng, path = make()
    rec = follow(srv, path)
    mine = path.with_name("profiles") / "x.toml"
    mine.write_text(mine.read_text() + '[env]\nQ27_TEST_SWITCH = "secret"\n')
    settle(rec)
    assert eng.loads == ["x-weights"] * 2 and os.environ["Q27_TEST_SWITCH"] == "secret"
    assert config.masked("env.Q27_TEST_SWITCH", "secret") == "(set)"


def test_admission_settings_changed_while_the_engine_loads_reach_it(make):
    srv, eng, path = make(autostart=False)
    rec = follow(srv, path)
    eng.cfg.update(server.SCHEDULER_DEFAULTS)
    eng.load_s = 1.0
    eng.control("start")
    config.write_settings(path, {"profile": "x", "values": {"scheduler.min_seq_tps": 7.0}})
    settle(rec)
    assert not eng.ready.is_set() and eng.proc.configs == []
    assert until(lambda: eng.proc.configs == [{"min_seq_tps": 7.0}])


def test_another_setting_keeps_the_idle_unload_of_the_command_line(make):
    srv, eng, path = make(idle=600)
    rec = follow(srv, path)
    config.write_settings(path, {"server": {"model_switch_idle_s": 5}})
    settle(rec)
    assert eng.idle_unload == 600
    config.write_settings(path, {"server": {"idle_unload_s": 60}})
    settle(rec)
    assert eng.idle_unload == eng.idle_unload_at_start == 60
