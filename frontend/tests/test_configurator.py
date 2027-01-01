"""The configurator's server (configurator.py): writing the settings as the page asks, the guard against a change made
by hand meanwhile, the token and the origin, and what a folder of weights holds."""

import http.server
import json
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "reference"))

import config  # noqa: E402
import configurator  # noqa: E402


def test_first_run_writes_the_file(tmp_path):
    path = tmp_path / "qjet.toml"
    out = configurator.save(path, {"profile": "qwen4-35b-gguf", "server": {"host": "0.0.0.0", "port": 8001,
                                                                      "hf_home": str(tmp_path / "hf"), "api_key": "k-1"}})
    cfg = config.Config(environ={}, path=path)
    r = cfg.resolve()
    assert r.profile == "qwen4-35b-gguf" and r["server.port"] == 8001 and r["server.api_key"] == "k-1"
    assert out["effect"] == "server" and out["profile"] == "qwen4-35b-gguf"


def test_a_shipped_preset_is_copied(tmp_path):
    path = tmp_path / "qjet.toml"
    out = configurator.save(path, {"profile": "qwen4-35b-gguf", "values": {"engine.max_tokens": 131072},
                                   "save_as": "qwen4-35b-gguf-mine"})
    assert out["profile"] == "qwen4-35b-gguf-mine" and out["effect"] == "engine"
    cfg = config.Config(environ={}, path=path)
    assert cfg.profile_name() == "qwen4-35b-gguf-mine" and cfg.resolve()["engine.max_tokens"] == 131072
    # (then the user's own preset is changed in place)
    configurator.save(path, {"profile": "qwen4-35b-gguf-mine", "values": {"engine.max_seqs": 2}})
    assert config.Config(environ={}, path=path).resolve()["engine.max_seqs"] == 2


def test_a_change_by_hand_is_not_overwritten(tmp_path):
    path = tmp_path / "qjet.toml"
    configurator.save(path, {"profile": "qwen3.8-27b-nvfp4"})
    base = configurator.files_hash(path, "qwen3.8-27b-nvfp4")
    path.write_text(path.read_text() + "\n[server]\nport = 8002\n")
    with pytest.raises(config.ConfigError, match="changed since"):
        configurator.save(path, {"profile": "qwen3.8-27b-nvfp4", "server": {"port": 8003}, "base": base})
    assert config.Config(environ={}, path=path).resolve()["server.port"] == 8002


def test_bad_values_write_nothing(tmp_path):
    path = tmp_path / "qjet.toml"
    with pytest.raises(config.ConfigError):
        configurator.save(path, {"profile": "qwen3.8-27b-nvfp4", "values": {"engine.max_seqs": 99}})
    assert not (tmp_path / "profiles").exists()


def test_settings_env(tmp_path):
    env = configurator.settings_env(tmp_path / "q.toml", "qwen4-35b-gguf", {"model.drafter": "mtp:3", "model.vision": "off",
                                                                     "server.port": 1}, tmp_path / "hf")
    assert env["QJET_PROFILE"] == "qwen4-35b-gguf" and env["QWEN4_SPEC"] == "mtp:3" and env["VISION"] == "off"
    assert env["HF_HOME"] == str(tmp_path / "hf") and "PORT" not in env or env.get("PORT") != "1"


def test_effect():
    assert configurator.effect(["request_defaults.temperature"]) == "now"
    assert configurator.effect(["engine.kv_dtype", "server.idle_unload_s"]) == "engine"
    assert configurator.effect(["server.port", "engine.kv_dtype"]) == "server"
    assert configurator.effect(["profile"]) == "engine"


def test_scan_an_empty_folder(tmp_path):
    out = configurator.scan(tmp_path / "nothing")
    assert out["exists"] is False and out["models"] == [] and out["free"] is not None


def test_scan_lists_other_checkpoints_under_their_model(tmp_path, monkeypatch):
    def repo(name, commit, main=True, **cfg):
        base = tmp_path / "hub" / f"models--{name.replace('/', '--')}"
        (base / "snapshots" / commit).mkdir(parents=True)
        (base / "refs").mkdir()
        (base / "refs/main").write_text(commit if main else "0" * 40)
        (base / "snapshots" / commit / "config.json").write_text(json.dumps(cfg))

    qwen = {"hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 248320, "intermediate_size": 17408}
    repo("org/qwen-tune", "a" * 40, model_type="qwen3_5", text_config=qwen, quantization_config={})
    repo("org/glimmer-tune", "b" * 40, model_type="muse_glimmer", quantization_config={})
    repo("org/glimmer-old", "c" * 40, main=False, model_type="muse_glimmer", quantization_config={})
    repo("org/glimmer-bf16", "d" * 40, model_type="muse_glimmer")  # (not quantized: nothing the engine reads)
    repo(configurator.paths.GLIMMER_DFLASH2[0], "e" * 40, model_type="muse_glimmer", quantization_config={})
    found = {m["weights"]: m["family"] for m in configurator.scan(tmp_path)["models"]
             if not m["known"]}  # (a development checkout has a copy of gdnfp4)
    assert found == {"org/qwen-tune": "qwen3_5", "org/glimmer-tune": "muse_glimmer",
                     "org/glimmer-old@" + "c" * 40: "muse_glimmer"}
    # (the estimates and the start settings take what the page lists)
    import launch

    monkeypatch.setattr(configurator.paths, "HF_HUB", tmp_path / "hub")
    settings = {"weights": "glimmer", "kv_dtype": "fp8", "spec": "none", "vision": "host", "max_seqs": 1, "max_tokens": 4096,
                "vram_budget_gib": None}
    monkeypatch.setattr(launch, "family", lambda w: "muse_glimmer" if "glimmer" in w else "qwen3_5")
    assert launch.Launch({}, settings).validate({"weights": "org/glimmer-tune"}, check_budget=False)["weights"] == "org/glimmer-tune"


def test_token_and_origin(tmp_path):
    app = configurator.App(tmp_path / "qjet.toml")
    configurator.Handler.app = app
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), configurator.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        def call(path, token=None, origin=None, body=None):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None)
            if token:
                req.add_header("X-QJet-Token", token)
            if origin:
                req.add_header("Origin", origin)
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()

        assert call("/")[0] == 200  # (the page itself has no secrets)
        assert call("/api/key", body={})[0] == 403
        assert call("/api/key", token="wrong", body={})[0] == 403
        assert call("/api/key", token=app.token, origin="http://evil.example", body={})[0] == 403
        code, data = call("/api/key", token=app.token, origin=base, body={})
        assert code == 200 and json.loads(data)["key"].startswith("qjet-")
        code, data = call("/api/state", token=app.token)
        assert code == 200 and json.loads(data)["first_run"] is True
    finally:
        srv.shutdown()


def test_page_files():
    """Every file the page loads is shipped (imports and links resolve inside UI_DIR), nothing comes from the web,
    and only the page's files are served."""
    ui = configurator.UI_DIR
    index = (ui / "index.html").read_text()
    wanted = [(ui, ref) for ref in re.findall(r'(?:src|href)="([^"]+)"', index)]
    for js in ui.rglob("*.js"):
        text = js.read_text()
        # (import statements: the vendored files are minified, so "import" need not start a line there)
        wanted += [(js.parent, ref) for ref in re.findall(r'(?:^|;)\s*import\b[^;"\']*?(?:from\s*)?["\']([^"\']+)["\']', text, re.M)]
        assert "import(" not in text.replace("importNode(", ""), js  # (no dynamic imports to check)
    assert len(wanted) > 20
    for base, ref in wanted:
        assert not ref.startswith(("http:", "https:", "//")), ref
        target = (base / ref).resolve()
        assert target.is_file() and target.is_relative_to(ui), f"{base}: {ref}"
    assert configurator.ui_file("/") == (ui / "index.html").resolve()
    assert configurator.ui_file("/views/setup.js") is not None
    for bad in ("/../configurator.py", "/%2e%2e/configurator.py", "/vendor/lit-html/LICENSE", "/missing.js", "/views"):
        assert configurator.ui_file(bad) is None, bad


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_logic():
    """The page's settings logic (frontend/ui/configurator/logic.js): configurator_logic.test.mjs with node."""
    test = pathlib.Path(__file__).with_name("configurator_logic.test.mjs")
    r = subprocess.run(["node", "--test", str(test)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr


def test_try_server_reads_the_timings(monkeypatch):
    # /api/try: the output's split, tok/s and the draft's tokens a step from the responses (a fake server).
    import io
    import json as _json

    answers = {
        "code": {"content": "def fib(n):\n    ...", "reasoning_content": None},
        "prose": {"content": "Rayleigh scattering.<|im_end|>", "reasoning_content": None},
        "reasoning": {"content": "391<|eom|>", "reasoning_content": "17*23 = 391"},
    }

    def urlopen(req, timeout=None):
        if req.full_url.endswith("/v1/models"):
            body = {"data": [{"id": "m"}]}
        else:
            prompt = _json.loads(req.data)["messages"][0]["content"]
            name = "code" if "Python" in prompt else "prose" if "sky" in prompt else "reasoning"
            body = {"choices": [{"message": answers[name], "finish_reason": "stop"}],
                    "timings": {"predicted_n": 100, "predicted_ms": 500.0, "draft_n": 300, "draft_n_accepted": 20}}

        class R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return R(_json.dumps(body).encode())

    monkeypatch.setattr(configurator.urllib.request, "urlopen", urlopen)
    out = configurator.try_server(8000)
    by = {r["name"]: r for r in out["results"]}
    assert by["reasoning"]["problems"] == ["<|eom|> left in the answer"]  # (Muse Glimmer's)
    assert by["code"]["problems"] == [] and by["reasoning"]["reasoning"] > 0 and by["code"]["tok_s"] == 200
    assert by["prose"]["problems"] == ["<|im_end|> left in the answer"]
    assert abs(out["acceptance"] - 1.25) < 1e-9 and out["tok_s"] == 200
    assert any("Speculative decoding: none" in a for a in out["advice"]) and any("not split" in a for a in out["advice"])


def test_try_server_without_a_server():
    assert "no QJet server" in configurator.try_server(1, timeout=1)["error"]


def test_a_loaded_server_does_not_count_against_the_estimate(monkeypatch, tmp_path):
    asked = {}
    monkeypatch.setattr(configurator, "plan", lambda *a: asked.update(device=a[4]) or {})
    monkeypatch.setattr(configurator, "hardware", lambda: {"vram_total": 32 << 30, "ram_total": 64 << 30})
    app = configurator.App(tmp_path / "qjet.toml")
    for loaded in (True, False):
        monkeypatch.setattr(configurator, "engine_loaded", lambda port, loaded=loaded: loaded)
        app.post("/api/plan", {"profile": "nemochonk-nano-mxfp4", "values": {}})
        assert (asked["device"] is not None and asked["device"][0] > 30 << 30) == loaded


def test_a_checkpoint_says_whether_this_pc_runs_it(monkeypatch, tmp_path):
    monkeypatch.setattr(configurator.moe_plan, "platform", lambda: "wsl")

    def fits(ram):
        monkeypatch.setattr(configurator, "hardware", lambda: {"vram_total": int(31.84 * 2**30), "ram_total": int(ram * 2**30)})
        out = configurator.App(tmp_path / "qjet.toml").get("/api/models", {})["models"]
        by = {m["family"]: {c["weights"]: c["fit"] for c in m["checkpoints"]} for m in out}
        assert by["qwen3_5"]["gdnfp4"] is None  # (sized by the engine's planner)
        return by["nemochonk"]
    assert all(f["ok"] for f in fits(39.2).values())
    small = fits(15.5)
    assert not small["nemochonk"]["ok"] and "16 GiB in all" in small["nemochonk"]["why"]
    assert small["ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS"]["ok"]


def test_search_adapters_and_tables(monkeypatch):
    # /api/search?kind=: adapters by the model tree (unsloth's copy of the model too), tables by their names.
    hub = {"base_model:adapter:Qwen/M": [{"id": "a/one", "tags": ["lora"], "downloads": 5}, {"id": "a/drafter", "tags": [], "downloads": 99}],
           "base_model:adapter:unsloth/M": [{"id": "b/two", "tags": ["peft"], "downloads": 7}, {"id": "a/one", "tags": ["lora"], "downloads": 5}],
           "base_model:Qwen/M": [{"id": "c/M-PLE-Q8_0-GGUF", "tags": ["gguf"], "downloads": 3}, {"id": "c/M-Simple-GGUF", "tags": ["gguf"], "downloads": 9}],
           None: [{"id": "d/M-ple8", "tags": ["gguf"], "downloads": 4}]}
    monkeypatch.setattr(configurator, "hub_models", lambda **q: hub[q.get("filter")])
    found = lambda kind: [r["id"] for r in configurator.search("Qwen/M", "", kind)["results"]]  # noqa: E731
    assert found("lora") == ["b/two", "a/one"]
    assert found("table") == ["d/M-ple8", "c/M-PLE-Q8_0-GGUF"]


def test_search_says_the_format(monkeypatch):
    # A Basalt pack is "other" whatever else its name and tags say; a GGUF repository that also names Basalt in its tags is not.
    repos = {"a/M-Basalt": ([], "other"), "a/M-NVFP4-Basalt": (["nvfp4"], "other"), "a/M-UD-Q6_K_XL-Basalt": (["gguf"], "other"),
             "a/M-NVFP4-pack": (["basalt"], "other"), "a/M-GGUF": (["gguf", "basalt"], "gguf"), "a/M-NVFP4": ([], "nvfp4"),
             "a/M-exl3": ([], "other"), "a/M-tuned": ([], "safetensors")}
    monkeypatch.setattr(configurator, "hub_models", lambda **q: [{"id": n, "tags": t} for n, (t, _) in repos.items()])
    assert {r["id"]: r["format"] for r in configurator.search("Qwen/M", "")["results"]} == {n: f for n, (_, f) in repos.items()}


def test_rename_a_preset(tmp_path, monkeypatch):
    monkeypatch.delenv("QJET_PROFILE", raising=False)
    path = tmp_path / "qjet.toml"
    configurator.save(path, {"profile": "qwen4-35b-gguf", "values": {"engine.max_seqs": 2}})
    app = configurator.App(path)
    assert app.post("/api/rename", {"profile": "qwen4-35b-gguf-custom", "name": "agents"}) == {"profile": "agents"}
    assert app.get("/api/settings", {})["profile"] == "agents"
    # (the running server's environment chooses it)
    monkeypatch.setattr(app, "server_state", lambda: {"settings": {"env": [{"key": "profile", "env": "QJET_PROFILE", "value": "agents"}]}})
    with pytest.raises(config.ConfigError, match="QJET_PROFILE"):
        app.post("/api/rename", {"profile": "agents", "name": "x"})


def test_a_closed_page_is_no_error():
    """The reply to a page that is gone (Windows: ConnectionAbortedError) ends the connection, without a second reply."""
    class Gone:
        def write(self, data):
            raise ConnectionAbortedError(10053, "aborted")

    h = object.__new__(configurator.Handler)
    h.wfile, h.request_version, h.requestline, h.close_connection = Gone(), "HTTP/1.1", "", False
    h.reply(200, {})
    assert h.close_connection


def test_choosing_a_folder_in_the_system_dialog(tmp_path, monkeypatch):
    import pick_folder

    have = {"zenity": "/usr/bin/zenity"}.get
    assert pick_folder.linux_command("/a", have, {}) is None and pick_folder.linux_command("/a", lambda n: None, {"DISPLAY": ":0"}) is None
    assert "--filename=/a/" in pick_folder.linux_command("/a", have, {"DISPLAY": ":0"})
    assert pick_folder.nearest(str(tmp_path / "not/here")) == str(tmp_path) and pick_folder.nearest(None) is None

    app = configurator.App(tmp_path / "qjet.toml")
    asked = []
    monkeypatch.setattr(configurator, "run_json", lambda args, env, timeout: (asked.append(args[1:]) or [{"path": "/models"}], 0, ""))
    assert app.post("/api/pick_folder", {"folder": "/a"}) == {"path": "/models"} and asked == [["/a"]]
    with configurator.PICKING:
        assert "open already" in app.post("/api/pick_folder", {})["error"]

    (tmp_path / "hf/hub/models--a--b").mkdir(parents=True)  # (hub/ itself chosen: the folder that holds it)
    assert app.get("/api/folders", {"path": str(tmp_path / "hf/hub")})["folders"][0]["path"] == str(tmp_path / "hf")
