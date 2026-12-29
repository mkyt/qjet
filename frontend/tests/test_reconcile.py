"""The server follows its settings files (reconcile.py): what a change takes, errors, waiting, the state file and
the last-good copy. No server or engine: the hooks are fakes."""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import reconcile  # noqa: E402


class Fake:
    def __init__(self, path, busy=False, refuse=None):
        self.path = path
        self.resolved = config.Config(environ={}, path=path).resolve()
        self.busy, self.refuse = busy, refuse
        self.calls, self.logs = [], []

    def restart(self):  # (the real one does not return: execv; the state file says so first)
        f = reconcile.state_dir(self.path) / "qjet.state.json"
        self.calls.append(("restart", json.loads(f.read_text())["state"]))

    def hooks(self):
        def apply_now(new, keys):
            self.calls.append(("now", sorted(keys)))
            self.resolved = new

        def switch(new):
            if self.refuse:
                raise ValueError(self.refuse)
            self.calls.append(("switch", new.profile))
            self.resolved = new

        return {"resolved": lambda: self.resolved, "apply_now": apply_now, "switch": switch, "idle": lambda: not self.busy,
                "restart_server": self.restart, "status": lambda: {"state": "ready", "port": 8000},
                "log": lambda text, level: self.logs.append((level, text))}


def setup(tmp_path, text='profile = "qwen3.8-27b-nvfp4"\n'):
    path = tmp_path / "qjet.toml"
    path.write_text(text, encoding="utf-8")
    fake = Fake(path)
    environ = type("E", (), {"own": {"QJET_CONFIG": str(path)}})()
    rec = reconcile.Reconciler(path, environ, fake.hooks())
    return path, fake, rec


def settle(rec, t):
    rec.poll(now=t)
    rec.poll(now=t + reconcile.SETTLE_S + 0.1)


def test_effect():
    assert reconcile.effect(["request_defaults.temperature", "server.api_key"]) == "now"
    assert reconcile.effect(["profile"]) == "engine"
    assert reconcile.effect(["engine.kv_dtype", "server.idle_unload_s"]) == "engine"
    assert reconcile.effect(["server.port"]) == "server"


def test_now_engine_server(tmp_path):
    path, fake, rec = setup(tmp_path)
    rec.poll(now=0)
    assert fake.calls == []  # (nothing changed)
    key = "qjet-0123456789abcdefXYZW"
    config.write_settings(path, {"server": {"idle_unload_s": 60, "api_key": key}})
    settle(rec, 10)
    assert fake.calls == [("now", ["server.api_key", "server.idle_unload_s"])]
    assert key not in str(fake.logs) and "...XYZW" in str(fake.logs)  # (masked)
    config.write_settings(path, {"profile": "qwen4-35b-gguf"})
    settle(rec, 20)
    assert ("switch", "qwen4-35b-gguf") in fake.calls and fake.calls[-1][0] == "now"  # (then the "now" ones of the change)
    config.write_settings(path, {"server": {"port": 8011}})
    settle(rec, 30)
    assert fake.calls[-1] == ("restart", "restarting")
    state = json.loads((reconcile.state_dir(path) / "qjet.state.json").read_text())
    assert state["port"] == 8000 and state["settings"]["error"] is None and state["pid"]


def test_restarts_wait_for_requests(tmp_path):
    path, fake, rec = setup(tmp_path)
    fake.busy = True
    config.write_settings(path, {"profile": "qwen4-35b-gguf"})
    settle(rec, 10)
    assert rec.pending == "engine" and fake.calls == []
    fake.busy = False
    rec.poll(now=12)
    assert ("switch", "qwen4-35b-gguf") in fake.calls and rec.pending is None


def test_a_bad_file_is_not_applied(tmp_path):
    path, fake, rec = setup(tmp_path)
    path.write_text('profile = "qwen3.8-27b-nvfp4"\n[server]\nport = "x"\n', encoding="utf-8")
    settle(rec, 10)
    assert fake.calls == [] and rec.error and "port" in rec.error
    path.write_text('profile = "qwen3.8-27b-nvfp4"\n[server]\nidle_unload_s = 5\n', encoding="utf-8")
    settle(rec, 20)
    assert rec.error is None and fake.calls == [("now", ["server.idle_unload_s"])]


def test_waiting_for_files(tmp_path):
    path, fake, rec = setup(tmp_path)
    fake.refuse = "WEIGHTS=x: not downloaded"
    config.write_settings(path, {"profile": "qwen4-35b-gguf"})
    settle(rec, 10)
    assert rec.waiting and rec.waiting[1] == fake.refuse and fake.calls == []
    fake.refuse = None
    rec.poll(now=12)  # (not yet: tried again after RETRY_S)
    assert fake.calls == []
    rec.poll(now=12 + reconcile.RETRY_S)
    assert ("switch", "qwen4-35b-gguf") in fake.calls and rec.waiting is None


def test_last_good_copy(tmp_path):
    path, fake, rec = setup(tmp_path)
    config.write_settings(path, {"profile": "qwen3.8-27b-nvfp4", "values": {"engine.max_seqs": 2}})
    settle(rec, 10)
    good = reconcile.last_good(path)
    assert good is not None and 'profile = "qwen3.8-27b-nvfp4-custom"' in good.read_text()
    assert (good.parent / "profiles" / "qwen3.8-27b-nvfp4-custom.toml").is_file()
    assert config.Config(environ={}, path=good).resolve().values["engine.max_seqs"] == 2


def test_a_server_restart_waits_for_files(tmp_path):
    """A change that restarts the server with weights that are not downloaded waits (the new process would start
    from the last-good copy and restart again, forever)."""
    path, fake, rec = setup(tmp_path)
    why = ["model.weights=x: not downloaded"]
    rec.h["servable"] = lambda new: why[0]
    config.write_settings(path, {"server": {"port": 8011}})
    settle(rec, 10)
    assert rec.waiting and rec.waiting[1] == why[0] and fake.calls == []
    why[0] = None
    rec.poll(now=12 + reconcile.RETRY_S)
    assert fake.calls == [("restart", "restarting")]


def test_environment_wins_over_the_file(tmp_path):
    # A variable of the server's environment fixes a setting: a change of it in the file does nothing, the log says
    # so once, and the state file lists the setting (the configurator marks its row).
    path = tmp_path / "qjet.toml"
    path.write_text('profile = "qwen3.8-27b-nvfp4"\n', encoding="utf-8")
    own = {"QJET_CONFIG": str(path), "MAX_SEQS": "8"}  # (the shipped preset's value: nothing shadowed yet)
    fake = Fake(path)
    fake.resolved = config.Config(environ=own, path=path).resolve()
    rec = reconcile.Reconciler(path, type("E", (), {"own": own})(), fake.hooks())
    rec.poll(now=0)
    state = json.loads((reconcile.state_dir(path) / "qjet.state.json").read_text())
    assert {"key": "engine.max_seqs", "env": "MAX_SEQS", "value": 8} in state["settings"]["env"]
    assert state["settings"]["shadowed"] == []
    config.write_settings(path, {"profile": "qwen3.8-27b-nvfp4", "values": {"engine.max_seqs": 4}, "save_as": "mine"})
    settle(rec, 10)
    shadowed = [t for lvl, t in fake.logs if "environment wins" in t]
    assert len(shadowed) == 1 and "MAX_SEQS=8" in shadowed[0] and "over 4" in shadowed[0]
    state = json.loads((reconcile.state_dir(path) / "qjet.state.json").read_text())
    assert state["settings"]["shadowed"] and fake.resolved.values["engine.max_seqs"] == 8
    settle(rec, 20)  # (no change: not logged again)
    assert len([t for lvl, t in fake.logs if "environment wins" in t]) == 1
