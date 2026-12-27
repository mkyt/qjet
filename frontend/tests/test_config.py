"""The settings files (config.py): profiles, layers, the environment, writing, sharing a profile and the schema
against the code. (The settings of older versions: test_migrate_config.py.)"""

import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "reference"))

import config  # noqa: E402
from chat import QWEN4_EFFORT, REASONING_EFFORT, anthropic_template_kwargs, template_kwargs  # noqa: E402


def cfg(tmp_path, text="", environ=None, **profiles):
    """The user's file with text, and profiles/NAME.toml with the text of each keyword (a_b: the profile a-b)."""
    path = tmp_path / "qjet.toml"
    path.write_text(text, encoding="utf-8")
    for name, body in profiles.items():
        f = tmp_path / "profiles" / f"{name.replace('_', '-')}.toml"
        f.parent.mkdir(exist_ok=True)
        f.write_text(body, encoding="utf-8")
    return config.Config(environ=environ or {}, path=path)


QWEN4_MODEL = '[model]\nweights = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL"\n'



def test_shipped_profiles_resolve():
    c = config.Config(environ={}, path="/nonexistent/qjet.toml")
    names = c.names()
    assert {"qwen3.8-27b", "qwen3.8-27b-gguf", "qwen4-35b", "qwen4-35b-1m"} <= set(names)
    for e in c.profiles():
        assert "error" not in e, e
        assert e["description"]
    r = c.resolve("qwen4-35b-1m")
    assert r.family == "qwen4_moe"
    assert r["engine.max_tokens"] == 1048576 and r["engine.kv_dtype"] == "fp8" and r["engine.max_seqs"] == 4
    assert r.sources["engine.kv_dtype"] == r.sources["engine.max_tokens"] == "profile qwen4-35b-1m"
    assert r["model.served_model_name"] == "qwen4-35b-a3b"  # (the family's default)
    assert config.Config(environ={}, path="/nonexistent").resolve("qwen3.8-27b").family == "qwen3_5"


def test_qwen4s_16_bit_kv_is_fp16(tmp_path):
    """bf16, its name up to v0.15.0, is read as fp16 with a note, from a profile or the environment; other models keep it."""
    mine = QWEN4_MODEL + '[engine]\nkv_dtype = "bf16"\n'
    r = cfg(tmp_path, mine=mine).resolve("mine")
    assert r["engine.kv_dtype"] == "fp16" and r.environ()["KV_DTYPE"] == "fp16"
    assert [n for n in r.notes if "read as fp16" in n and "profile mine" in n]
    r = cfg(tmp_path, environ={"KV_DTYPE": "bf16"}, mine=QWEN4_MODEL).resolve("mine")
    assert r["engine.kv_dtype"] == "fp16" and any("in the environment" in n for n in r.notes)
    r = cfg(tmp_path, mine=mine.replace('"bf16"', '"fp16"')).resolve("mine")
    assert r["engine.kv_dtype"] == "fp16" and not r.notes
    r = cfg(tmp_path, environ={"KV_DTYPE": "bf16"}).resolve()
    assert r.family == "qwen3_5" and r["engine.kv_dtype"] == "bf16" and not r.notes


def test_no_profile_is_the_built_in_defaults(tmp_path):
    """Without a file or QJET_PROFILE nothing is set: the server runs as before profiles."""
    r = cfg(tmp_path).resolve()
    assert r.profile is None
    assert all(v is None for v in r.environ().values())


def test_layers(tmp_path):
    text = """
profile = "mine"

[server]
port = 8100
"""
    mine = QWEN4_MODEL + """
[engine]
kv_dtype = "fp8"
max_seqs = 8

[request_defaults]
temperature = 0.6
chat_template_kwargs = { enable_thinking = false }

[env]
QWEN4_EXPERTS_ADAPT = "0"
"""
    c = cfg(tmp_path, text, environ={"MAX_TOKENS": "131072", "KV_DTYPE": "", "QJET_PROFILE": ""}, mine=mine)
    r = c.resolve()
    assert r.profile == "mine"
    assert r["server.port"] == 8100 and r.sources["server.port"] == "global"
    assert r["engine.max_seqs"] == 8 and r.sources["engine.max_seqs"] == "profile mine"
    assert r["engine.max_tokens"] == 131072 and r.sources["engine.max_tokens"] == "environment"
    assert r["engine.kv_dtype"] == "fp8"  # (an empty variable is unset)
    assert r["engine.ple_io"] == config.BY_KEY["engine.ple_io"].default_for("qwen4_moe")  # (not in the file: built in)
    assert r.request_defaults()["temperature"] == 0.6
    env = r.environ()
    assert env["PORT"] == "8100" and env["MAX_SEQS"] == "8" and env["WEIGHTS"].startswith("unsloth/Qwen4")
    assert "MAX_TOKENS" not in env  # (the environment's own stays as it is)
    assert env["QWEN4_EXPERTS_ADAPT"] == "0"
    assert env["MIN_SEQ_TPS"] is None  # (a built-in default stays unset: the code has it)
    assert c.resolve("qwen3.8-27b")["engine.max_seqs"] == 8
    assert c.profiles()[-1]["source"] == "shipped" and [e for e in c.profiles() if e["name"] == "mine"][0]["source"] == "user"
    assert cfg(tmp_path, text, environ={"QJET_PROFILE": "qwen3.8-27b"}).resolve().profile == "qwen3.8-27b"


@pytest.mark.parametrize("text,profile,match", [
    ("", "[engine]\nmax_seq = 2\n", "did you mean 'max_seqs'"),
    ("", "[engine]\nmax_seqs = 33\n", "from 1 to 32"),
    ("", "[engine]\nkv_dtype = 'fp4'\n", "one of"),
    ("", "[model]\nvision = true\n", "one of"),
    ("", "engin = {}\n", "did you mean 'engine'"),
    ("", 'extends = "qwen4-35b"\n', "older version"),
    ("[engine]\nmax_seqs = 2\n", "", r"its own file"),
    ("[server]\nprot = 1\n", "", "did you mean 'port'"),
    ("[profiles.a.engine]\nmax_seqs = 2\n", "", r"\[profiles.NAME\] is the format of an older version"),
    ("x = = 1\n", "", "qjet.toml"),
])
def test_errors_name_the_setting(tmp_path, text, profile, match):
    with pytest.raises(config.ConfigError, match=match):
        cfg(tmp_path, text, a=profile).resolve("a")


def test_a_profile_of_yours_has_a_name_of_its_own(tmp_path):
    with pytest.raises(config.ConfigError, match="name of a shipped profile"):
        cfg(tmp_path, qwen4_35b="[engine]\nmax_seqs = 2\n")
    (tmp_path / "other").mkdir()
    with pytest.raises(config.ConfigError, match="no profile 'nope'"):
        cfg(tmp_path / "other").resolve("nope")
    with pytest.raises(config.ConfigError, match="a profile's name"):
        config.profile_path(tmp_path / "qjet.toml", "../x")


def test_environ_switch():
    """The environment's own variables stay; a profile switch unsets what the previous profile set."""
    env = {"MAX_TOKENS": "65536", "KV_DTYPE": "", "PATH": "/bin"}
    e = config.Environ(env)
    assert "KV_DTYPE" not in env
    c = config.Config(environ=dict(env), path="/nonexistent")
    e.apply(c.resolve("qwen4-35b-1m"))
    assert env["QWEN4_KV_RAM_GIB"] == "12" and env["MAX_TOKENS"] == "65536" and env["KV_DTYPE"] == "fp8"
    e.apply(c.resolve("qwen3.8-27b"))
    assert "QWEN4_KV_RAM_GIB" not in env and env["KV_DTYPE"] == "nvfp4" and env["WEIGHTS"] == "gdnfp4"
    assert env["MAX_TOKENS"] == "65536" and env["PATH"] == "/bin"
    # (a switch resolves against the environment the server started with: the variables the previous profile set
    # are not the environment's own, and would otherwise win)
    assert config.Config(environ=dict(env), path="/nonexistent").resolve("qwen4-35b")["model.weights"] == "gdnfp4"
    r = config.Config(environ=e.own, path="/nonexistent").resolve("qwen4-35b")
    e.apply(r)
    assert env["WEIGHTS"].startswith("unsloth/Qwen4") and env["KV_DTYPE"] == "fp8"


def test_set_value_keeps_comments(tmp_path):
    path = tmp_path / "qjet.toml"
    path.write_text("# my settings\n\n[server]\n# the port\nport = 8000\n", encoding="utf-8")
    config.set_value(path, "server.port", 8100)
    with pytest.raises(config.ConfigError, match="shipped profile"):
        config.set_value(path, "engine.max_seqs", 2, profile="qwen4-35b")
    config.copy_profile(path, "qwen4-35b", "mine")
    config.set_value(path, "profile", "mine")
    config.set_value(path, "engine.max_seqs", 2, profile="mine")
    config.set_value(path, "request_defaults.chat_template_kwargs", {"enable_thinking": False}, profile="mine")
    config.set_value(path, "description", "mine, 2 at once", profile="mine")
    text = path.read_text(encoding="utf-8")
    assert "# my settings" in text and "# the port" in text and "port = 8100" in text
    assert text.index('profile = "mine"') < text.index("[server]")
    mine = (tmp_path / "profiles/mine.toml").read_text(encoding="utf-8")
    assert mine.startswith("# A copy of the profile qwen4-35b.") and "# The 11.5 GB n-gram table" in mine  # (comments)
    assert mine.index('description = "mine, 2 at once"') < mine.index("[model]") and mine.count("max_seqs") == 1
    r = config.Config(environ={}, path=path).resolve()
    assert r.profile == "mine" and r["engine.max_seqs"] == 2 and r["engine.kv_dtype"] == "fp8"
    assert r.request_defaults()["chat_template_kwargs"] == {"enable_thinking": False}
    config.set_value(path, "engine.max_seqs", None, profile="mine")
    assert "max_seqs" not in (tmp_path / "profiles/mine.toml").read_text(encoding="utf-8")
    with pytest.raises(config.ConfigError, match="from 1 to 32"):
        config.set_value(path, "engine.max_seqs", 0, profile="mine")
    with pytest.raises(config.ConfigError, match="no profile"):
        config.set_value(path, "profile", "nope")
    with pytest.raises(config.ConfigError, match="already"):
        config.copy_profile(path, "qwen4-35b", "mine")
    assert config.Config(environ={}, path=path).resolve().profile == "mine"
    assert not list(tmp_path.rglob("*.tmp"))


def test_export_and_import(tmp_path, capsys):
    """A profile is shared as its file: export prints it, import checks it into profiles/ (an [env] only when asked)."""
    path = tmp_path / "a" / "qjet.toml"
    path.parent.mkdir()
    config.copy_profile(path, "qwen4-35b-1m", "long")
    config.set_value(path, "engine.max_seqs", 2, profile="long")
    assert config.main(["--config", str(path), "export", "long"]) == 0
    shared = tmp_path / "long.toml"
    shared.write_text(capsys.readouterr().out, encoding="utf-8")
    other = tmp_path / "b" / "qjet.toml"  # (someone else's)
    assert config.main(["--config", str(other), "import", str(shared)]) == 0
    assert "kv_ram_gib: 12" in capsys.readouterr().out
    a = config.Config(environ={}, path=path).resolve("long")
    b = config.Config(environ={}, path=other).resolve("long")
    assert a.values == b.values and b["engine.max_seqs"] == 2 and b["engine.max_tokens"] == 1048576
    assert config.main(["--config", str(other), "import", str(shared)]) == 2  # (there is one: --replace or --name)
    assert config.main(["--config", str(other), "import", str(shared), "--name", "long2"]) == 0
    assert config.main(["--config", str(other), "import", str(shared), "--name", "qwen4-35b"]) == 2
    risky = tmp_path / "risky.toml"
    risky.write_text(QWEN4_MODEL + '[env]\nLD_PRELOAD = "/tmp/x.so"\n', encoding="utf-8")
    capsys.readouterr()
    with pytest.raises(config.ConfigError, match="LD_PRELOAD"):
        config.import_profile(other, risky)
    name, _, lines = config.import_profile(other, risky, allow_env=True)
    assert name == "risky" and any("LD_PRELOAD" in line for line in lines)
    bad = tmp_path / "bad.toml"
    bad.write_text("[engine]\nmax_seqs = 99\n", encoding="utf-8")
    with pytest.raises(config.ConfigError, match="from 1 to 32"):
        config.import_profile(other, bad)
    assert not (other.parent / "profiles/bad.toml").exists()


def test_profile_kwargs_under_the_requests():
    profile = {"chat_template_kwargs": {"enable_thinking": False, "x": 1}, "reasoning_effort": None}
    assert template_kwargs({}, True, REASONING_EFFORT, profile) == {"enable_thinking": False, "x": 1}
    # (the request's reasoning replaces the profile's; its other keys stay)
    kw = template_kwargs({"reasoning_effort": "low"}, True, REASONING_EFFORT, profile)
    assert kw == {"x": 1, "reasoning_effort": "low", "enable_thinking": True}
    kw = template_kwargs({"chat_template_kwargs": {"x": 2}}, True, REASONING_EFFORT, profile)
    assert kw == {"enable_thinking": False, "x": 2}
    kw = anthropic_template_kwargs({"thinking": {"type": "enabled"}}, True, REASONING_EFFORT, profile)
    assert kw == {"x": 1, "enable_thinking": True}
    # a default effort, unless the request sets its reasoning
    eff = {"chat_template_kwargs": None, "reasoning_effort": "low"}
    assert template_kwargs({}, True, QWEN4_EFFORT, eff) == {"reasoning_effort": "low", "enable_thinking": True}
    assert template_kwargs({"reasoning_effort": "xhigh"}, True, QWEN4_EFFORT, eff)["reasoning_effort"] == "xhigh"
    assert template_kwargs({}, True, QWEN4_EFFORT, {"reasoning_effort": "none"}) == {"enable_thinking": False}


def test_sampling_defaults_of_the_profile():
    import server

    d = dict(server.DEFAULTS, temperature=0.6, min_p=0.05)
    s = server.sampling_of({}, defaults=d)
    assert s["temperature"] == 0.6 and s["top_p"] == 0.95 and s["top_k"] == 20 and s["min_p"] == 0.05
    assert server.sampling_of({"temperature": 0, "min_p": 0}, defaults=d)["temperature"] == 0.0
    assert server.sampling_of({"min_p": 0}, defaults=d)["min_p"] == 0.0
    assert server.sampling_of({})["temperature"] == 1.0


def test_schema_defaults_are_the_codes():
    """A built-in default the schema documents is the one the code applies when the variable is unset."""
    import launch
    import server

    assert server.DEFAULTS["temperature"] == 1.0 and server.DEFAULTS["top_p"] == 0.95 and server.DEFAULTS["top_k"] == 20
    assert config.BY_KEY["engine.max_seqs"].default == {"qwen3_5": launch.default_max_seqs("gdnfp4"), "qwen4_moe": 4,
                                                        "muse_glimmer": 8, "nemochonk": 8}
    assert config.BY_KEY["engine.kv_dtype"].default["qwen3_5"] == launch.default_kv_dtype("gdnfp4")
    assert config.BY_KEY["engine.max_tokens"].default == {"qwen3_5": launch.default_max_tokens("gdnfp4"),
                                                          "qwen4_moe": launch.MAX_CONTEXT,
                                                          "muse_glimmer": launch.default_max_tokens("glimmer"),
                                                          "nemochonk": launch.default_max_tokens("nemochonk")}
    assert config.BY_KEY["engine.kv_dtype"].default["muse_glimmer"] == launch.default_kv_dtype("glimmer")
    assert config.BY_KEY["engine.kv_dtype"].default["nemochonk"] == launch.default_kv_dtype("nemochonk")
    assert config.BY_KEY["model.spec"].default["nemochonk"] == launch.default_spec_of("nemochonk")
    assert config.BY_KEY["engine.max_tokens"].hi == launch.QWEN4_MAX_CONTEXT
    assert config.BY_KEY["engine.max_seqs"].hi == launch.QWEN4_MAX_SEQS
    assert config.BY_KEY["engine.act_a4x2"].choices == launch.CHOICES["act_a4x2"]
    assert config.BY_KEY["model.vision"].choices == launch.CHOICES["vision"]
    assert config.BY_KEY["engine.kv_dtype"].choices == launch.CHOICES["kv_dtype"]
    assert config.BY_KEY["model.spec"].choices == launch.CHOICES["spec"]
    for k, v in launch.ENGINE_ENV_DEFAULTS.items():
        s = config.BY_ENV[k]
        assert s.to_env(s.default_for("qwen4_moe")) == v, k


def test_compose_passes_every_profile_setting_unset_by_default():
    """compose.yaml passes each variable of the schema (except the ones it publishes and the Windows package's), empty
    when unset: a default there would be the environment's, and win over every profile."""
    compose = (ROOT / "compose.yaml").read_text()
    serve = compose[compose.index("\n  serve:"):]
    serve = serve[:serve.index("\n    healthcheck:")]
    outside = {"HOST", "PORT", "HF_HOME", "OPEN_UI"}
    for s in config.SCHEMA:
        if not s.env or s.env in outside:
            continue
        m = re.search(rf"^\s+{s.env}: \$\{{{s.env}:-(.*?)\}}", serve, re.M)
        assert m, f"compose.yaml does not pass {s.env}"
        assert m.group(1) == "" or m.group(1).startswith("${"), f"{s.env} has a default in compose.yaml: {m.group(1)}"


def test_schema_markdown_lists_every_setting():
    md = config.schema_markdown()
    for s in config.SCHEMA:
        assert f"`{s.name if s.section != 'server' else s.name}`" in md or f"`{s.key}`" in md, s.key


def test_docs_have_the_schema():
    """docs/configuration.md has the tables `config.py schema` prints (run it and paste them after a change)."""
    docs = (ROOT / "docs/configuration.md").read_text(encoding="utf-8")
    assert config.schema_markdown() in docs


def test_vars_and_set_vars_as_the_tray_app_uses_them(tmp_path):
    path = tmp_path / "qjet.toml"
    package = tmp_path / "package.toml"
    package.write_text('profile = "qwen3.8-27b"\n[server]\nhost = "127.0.0.1"\n')
    cfg = lambda: config.Config(environ={}, path=path, package=package)  # noqa: E731
    v = config.vars_answer(cfg())
    assert v["profile"] == "qwen3.8-27b" and v["vars"]["QJET_PROFILE"]["value"] == "qwen3.8-27b"
    assert v["vars"]["MAX_SEQS"] == {"value": "8", "source": "profile qwen3.8-27b", "global": False, "in_file": True}
    assert v["vars"]["HOST"]["source"] == "package" and not v["vars"]["HOST"]["in_file"]
    assert any(p["name"] == "qwen4-35b" for p in v["profiles"])
    # (the profile of the package is a shipped one: the change goes into a copy of the user's, which is chosen)
    config.PACKAGE_FILE, saved = package, config.PACKAGE_FILE
    try:
        assert config.set_vars(path, {"vars": {"MAX_SEQS": "2", "PORT": "8005", "HOST": None}}) == (
            ["copy of qwen3.8-27b", "profile", "engine.max_seqs", "server.port", "server.host"], "qwen3.8-27b-custom")
        r = cfg().resolve()
        assert r.profile == "qwen3.8-27b-custom" and r["engine.max_seqs"] == 2 and r["engine.kv_dtype"] == "nvfp4"
        assert r["server.port"] == 8005 and r.sources["server.host"] == "package"
        assert config.set_vars(path, {"vars": {"MAX_SEQS": "3"}}) == (["engine.max_seqs"], "qwen3.8-27b-custom")
        written, profile = config.set_vars(path, {"profile": "qwen4-35b", "vars": {"MAX_SEQS": "1"}})
        assert written == ["copy of qwen4-35b", "profile", "engine.max_seqs"] and profile == "qwen4-35b-custom"
        r = cfg().resolve()
        assert r.profile == "qwen4-35b-custom" and r["engine.max_seqs"] == 1
        assert config.set_vars(path, {"profile": "qwen4-35b", "vars": {"PORT": "8006"}}) == (["profile", "server.port"], "qwen4-35b")
        assert cfg().resolve().profile == "qwen4-35b"
        with pytest.raises(config.ConfigError):
            config.set_vars(path, {"vars": {"NOT_A_SETTING": "1"}})
    finally:
        config.PACKAGE_FILE = saved


def test_own_name(tmp_path):
    c = cfg(tmp_path, qwen4_35b_custom="", mine="")
    assert c.own_name("mine") == "mine" and c.own_name("qwen4-35b") == "qwen4-35b-custom-2"
    assert c.own_name("qwen3.8-27b") == "qwen3.8-27b-custom" and c.own_name(None) == "custom"


def test_a_variable_over_the_file_is_noted(tmp_path):
    path = tmp_path / "qjet.toml"
    path.write_text("[server]\nport = 9000\nhost = \"127.0.0.1\"\n")
    r = config.Config(environ={"PORT": "8000", "HOST": "127.0.0.1"}, path=path, package=False).resolve()
    assert r["server.port"] == 8000 and r.sources["server.port"] == "environment"
    assert [n for n in r.notes if "PORT=8000" in n] and not [n for n in r.notes if "HOST" in n]  # (the same value: no note)


def test_the_image_pins_the_address_inside_the_container():
    text = (ROOT / "Dockerfile").read_text()
    assert "HOST=0.0.0.0" in text and "PORT=8000" in text and "HF_HOME=/hf" in text


def test_writing_on_windows_keeps_the_files_readable(tmp_path, monkeypatch):
    # Windows' text mode writes "\n" as "\r\n": the first run's header came back as "\r\n" and the next write made it
    # "\r\r\n" (qjet.toml.tmp: Found invalid character '\r'). The files are written as read, without translation.
    write_text = pathlib.Path.write_text

    def windows(self, data, encoding=None, errors=None, newline=None):
        if newline is None:
            data = data.replace("\n", "\r\n")
        return write_text(self, data, encoding=encoding, errors=errors, newline="")

    monkeypatch.setattr(pathlib.Path, "write_text", windows)
    path = tmp_path / "qjet.toml"
    config.write_settings(path, {"profile": "qwen4-35b", "server": {"port": 8011}})
    # (a value removed that is not there: the text is written back as read, the first run's API key)
    config.write_settings(path, {"server": {"idle_unload_s": 60, "api_key": None}})
    assert b"\r" not in path.read_bytes()
    # A file saved with CRLF (Notepad) stays readable through a change.
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    config.write_settings(path, {"server": {"port": 8012}})
    assert b"\r\r" not in path.read_bytes()
    assert config.Config(environ={}, path=path).resolve().values["server.port"] == 8012
