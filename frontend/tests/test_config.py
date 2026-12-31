"""The settings files (config.py): profiles, layers, the environment, writing, sharing a profile and the schema
against the code. (The settings of older versions: test_migrate_config.py.)"""

import json
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "reference"))

import config  # noqa: E402
import models  # noqa: E402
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
    assert {"qwen3.8-27b-nvfp4", "qwen3.8-27b-gguf", "qwen4-35b-gguf", "qwen4-35b-gguf-1m", "muse-glimmer-30b-nvfp4",
            "muse-glimmer-30b-gguf"} <= set(names)
    for e in c.profiles():
        assert "error" not in e, e
        assert e["description"]
    r = c.resolve("qwen4-35b-gguf-1m")
    assert r.family == "qwen4_moe"
    assert r["engine.max_tokens"] == 1048576 and r["engine.kv_dtype"] == "fp8" and r["engine.max_seqs"] == 4
    assert r.sources["engine.kv_dtype"] == r.sources["engine.max_tokens"] == "profile qwen4-35b-gguf-1m"
    assert r["model.served_model_name"] is None and r.model_id == "qwen4-35b-gguf-1m"
    assert config.Config(environ={}, path="/nonexistent").resolve("qwen3.8-27b-nvfp4").family == "qwen3_5"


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


def test_the_default_profile_is_the_built_in_defaults(tmp_path):
    """Without a file or QJET_PROFILE the server runs Qwen3.8-27B's profile, which has the built-in defaults."""
    r = cfg(tmp_path).resolve()
    assert r.profile == "qwen3.8-27b-nvfp4" and not r.notes
    assert all(r.values[s.key] == s.default_for("qwen3_5") for s in config.SCHEMA if s.key not in ("profile", "model.weights"))
    assert r["model.weights"] == "gdnfp4"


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
    assert c.resolve("qwen3.8-27b-nvfp4")["engine.max_seqs"] == 8
    assert c.profiles()[-1]["source"] == "shipped" and [e for e in c.profiles() if e["name"] == "mine"][0]["source"] == "user"
    assert cfg(tmp_path, text, environ={"QJET_PROFILE": "qwen3.8-27b-nvfp4"}).resolve().profile == "qwen3.8-27b-nvfp4"


@pytest.mark.parametrize("text,profile,match", [
    ("", "[engine]\nmax_seq = 2\n", "did you mean 'max_seqs'"),
    ("", "[engine]\nmax_seqs = 33\n", "from 1 to 32"),
    ("", "[engine]\nkv_dtype = 'fp4'\n", "one of"),
    ("", "[model]\nvision = true\n", "one of"),
    ("", "engin = {}\n", "did you mean 'engine'"),
    ("", 'extends = "qwen4-35b-gguf"\n', "older version"),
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
        cfg(tmp_path, qwen4_35b_gguf="[engine]\nmax_seqs = 2\n")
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
    e.apply(c.resolve("qwen4-35b-gguf-1m"))
    assert env["QWEN4_KV_RAM_GIB"] == "12" and env["MAX_TOKENS"] == "65536" and env["KV_DTYPE"] == "fp8"
    e.apply(c.resolve("qwen3.8-27b-nvfp4"))
    assert "QWEN4_KV_RAM_GIB" not in env and env["KV_DTYPE"] == "nvfp4" and env["WEIGHTS"] == "gdnfp4"
    assert env["MAX_TOKENS"] == "65536" and env["PATH"] == "/bin"
    # (a switch resolves against the environment the server started with: the variables the previous profile set
    # are not the environment's own, and would otherwise win)
    assert config.Config(environ=dict(env), path="/nonexistent").resolve("qwen4-35b-gguf")["model.weights"] == "gdnfp4"
    r = config.Config(environ=e.own, path="/nonexistent").resolve("qwen4-35b-gguf")
    e.apply(r)
    assert env["WEIGHTS"].startswith("unsloth/Qwen4") and env["KV_DTYPE"] == "fp8"


def test_set_value_keeps_comments(tmp_path):
    path = tmp_path / "qjet.toml"
    path.write_text("# my settings\n\n[server]\n# the port\nport = 8000\n", encoding="utf-8")
    config.set_value(path, "server.port", 8100)
    with pytest.raises(config.ConfigError, match="shipped profile"):
        config.set_value(path, "engine.max_seqs", 2, profile="qwen4-35b-gguf")
    config.copy_profile(path, "qwen4-35b-gguf", "mine")
    config.set_value(path, "profile", "mine")
    config.set_value(path, "engine.max_seqs", 2, profile="mine")
    config.set_value(path, "request_defaults.chat_template_kwargs", {"enable_thinking": False}, profile="mine")
    config.set_value(path, "description", "mine, 2 at once", profile="mine")
    text = path.read_text(encoding="utf-8")
    assert "# my settings" in text and "# the port" in text and "port = 8100" in text
    assert text.index('profile = "mine"') < text.index("[server]")
    mine = (tmp_path / "profiles/mine.toml").read_text(encoding="utf-8")
    assert mine.startswith("# A copy of the profile qwen4-35b-gguf.") and "# The 11.5 GB n-gram table" in mine  # (comments)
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
        config.copy_profile(path, "qwen4-35b-gguf", "mine")
    assert config.Config(environ={}, path=path).resolve().profile == "mine"
    assert not list(tmp_path.rglob("*.tmp"))


def test_export_and_import(tmp_path, capsys):
    """A profile is shared as its file: export prints it, import checks it into profiles/ (an [env] only when asked)."""
    path = tmp_path / "a" / "qjet.toml"
    path.parent.mkdir()
    config.copy_profile(path, "qwen4-35b-gguf-1m", "long")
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
    assert config.main(["--config", str(other), "import", str(shared), "--name", "qwen4-35b-gguf"]) == 2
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
    for off in ("none", "off"):
        assert template_kwargs({}, True, REASONING_EFFORT, {"reasoning_effort": off}) == {"enable_thinking": False}
    with pytest.raises(config.ConfigError, match="'minimal', 'low'"):
        config.BY_KEY["request_defaults.reasoning_effort"].check("hihg", "x")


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
    import models
    import server

    assert server.DEFAULTS["temperature"] == 1.0 and server.DEFAULTS["top_p"] == 0.95 and server.DEFAULTS["top_k"] == 20
    for key, of_model in (("engine.max_tokens", "max_context"), ("engine.max_seqs", "max_seqs")):
        assert config.BY_KEY[key].hi == max(getattr(m, of_model) for m in models.ALL), key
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


def test_vars_as_the_tray_app_uses_them(tmp_path):
    package = tmp_path / "package.toml"
    package.write_text('[server]\nhost = "127.0.0.1"\n')
    v = config.vars_answer(config.Config(environ={}, path=tmp_path / "qjet.toml", package=package))
    assert v["profile"] == "qwen3.8-27b-nvfp4" and v["vars"]["QJET_PROFILE"]["value"] == "qwen3.8-27b-nvfp4"
    assert v["vars"]["MAX_SEQS"] == {"value": "8", "source": "profile qwen3.8-27b-nvfp4", "global": False, "in_file": True}
    assert v["vars"]["HOST"]["source"] == "package" and not v["vars"]["HOST"]["in_file"]
    assert any(p["name"] == "qwen4-35b-gguf" for p in v["profiles"])


def test_temporary_values_are_over_the_files_and_under_the_environment(tmp_path):
    c = cfg(tmp_path, 'profile = "a"\n[server]\nidle_unload_s = 5\n', a="[engine]\nmax_seqs = 2\nkv_dtype = \"fp8\"\n")
    over = {"a": {"engine.max_seqs": 3, "engine.kv_dtype": None}, None: {"server.idle_unload_s": 9}, "gone": {"engine.max_seqs": 1}}
    r = config.Config(environ={"MAX_SEQS": "4"}, path=c.path, temporary=over).resolve()
    assert (r["engine.max_seqs"], r["server.idle_unload_s"]) == (4, 9) and r.sources["engine.kv_dtype"] == "default"
    r = config.Config(environ={}, path=c.path, temporary=over).resolve()
    assert r["engine.max_seqs"] == 3 and r.sources["engine.max_seqs"] == r.sources["server.idle_unload_s"] == "temporary"
    assert r.environ()["MAX_SEQS"] == "3" and r.environ()["KV_DTYPE"] is None
    # (the shipped tables are not shared between Configs)
    config.Config(environ={}, path=c.path, temporary={"qwen4-35b-gguf": {"engine.max_seqs": 1}})
    assert c.resolve("qwen4-35b-gguf")["engine.max_seqs"] != 1 and c.resolve()["engine.max_seqs"] == 2


def test_own_name(tmp_path):
    c = cfg(tmp_path, qwen4_35b_gguf_custom="", mine="")
    assert c.own_name("mine") == "mine" and c.own_name("qwen4-35b") == c.own_name("qwen4-35b-gguf") == "qwen4-35b-gguf-custom-2"
    assert c.own_name("qwen3.8-27b-nvfp4") == "qwen3.8-27b-nvfp4-custom" and c.own_name(None) == "custom"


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
    config.write_settings(path, {"profile": "qwen4-35b-gguf", "server": {"port": 8011}})
    # (a value removed that is not there: the text is written back as read, the first run's API key)
    config.write_settings(path, {"server": {"idle_unload_s": 60, "api_key": None}})
    assert b"\r" not in path.read_bytes()
    # A file saved with CRLF (Notepad) stays readable through a change.
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    config.write_settings(path, {"server": {"port": 8012}})
    assert b"\r\r" not in path.read_bytes()
    assert config.Config(environ={}, path=path).resolve().values["server.port"] == 8012


# ---------------------------------------------------------------- the profile without one chosen, names in the API


@pytest.mark.parametrize("weights, profile", [
    (None, "qwen3.8-27b-nvfp4"), ("gdnfp4", "qwen3.8-27b-nvfp4"), ("someone/Qwen3.8-27B-tuned-NVFP4", "qwen3.8-27b-nvfp4"),
    ("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M", "qwen3.8-27b-gguf"), ("qwen4-nvfp4", "qwen4-35b-nvfp4"),
    ("someone/Qwen4-35B-A3B-tuned-GGUF:Q4_K_M", "qwen4-35b-gguf"), ("D:\\models\\Qwen4-35B.gguf", "qwen4-35b-gguf"),
    ("D:\\models\\qwen4-tuned", "qwen4-35b-nvfp4"), ("glimmer", "muse-glimmer-30b-nvfp4"), ("nemochonk", "nemochonk-nano-mxfp4"),
    ("ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS", "nemochonk-nano-gguf")])
def test_without_a_profile_chosen_the_weights_decide(tmp_path, weights, profile):
    r = config.Config(environ={"WEIGHTS": weights} if weights else {}, path=tmp_path / "qjet.toml").resolve()
    assert r.profile == r.model_id == profile and r.sources["profile"] == "default"
    assert r["model.weights"] == (weights or "gdnfp4")  # (the weights given, the rest from the profile)
    assert bool(weights) == any("none chosen" in n for n in r.notes)
    assert r.sources["model.spec"] == "default"  # (the drafter that is downloaded, not the profile's)


def test_every_shipped_profile_is_named_after_its_format():
    c = config.Config(environ={}, path="/nonexistent")
    for fam, m in models.BY_FAMILY.items():
        for kind, name in m.facts["profiles"].items():
            w = c.resolve(name)["model.weights"]
            assert c.resolve(name).family == fam and config.is_gguf(w) == (kind == "gguf") == name.endswith("-gguf")
            assert next(k["profile"] for k in m.facts["checkpoints"] if k["weights"] == w) == name
        assert m.facts["default_profile"] in m.facts["profiles"].values()
    assert all(re.search("-(nvfp4|mxfp4|gguf)(-|$)", n) for n in c.shipped)


def test_a_chosen_profile_stays_with_other_weights_and_says_when_they_are_another_models(tmp_path):
    env = {"QJET_PROFILE": "qwen3.8-27b-nvfp4", "WEIGHTS": "qwen4-nvfp4"}
    r = config.Config(environ=env, path=tmp_path / "q.toml").resolve()
    assert r.profile == "qwen3.8-27b-nvfp4" and any("qwen4-35b-nvfp4" in n for n in r.notes)
    env["WEIGHTS"] = "someone/Qwen3.8-27B-tuned"
    assert not any(n.startswith("profile:") for n in config.Config(environ=env, path=tmp_path / "q.toml").resolve().notes)


def test_the_old_names_of_shipped_profiles(tmp_path):
    c = config.Config(environ={"QJET_PROFILE": "qwen4-35b"}, path=tmp_path / "qjet.toml")
    r = c.resolve()
    assert r.profile == c.profile_name() == "qwen4-35b-gguf" and any("qwen4-35b is called qwen4-35b-gguf now" in n for n in r.notes)
    assert set(config.RENAMED.values()) <= set(c.shipped) and not set(config.RENAMED) & set(c.shipped)
    c = cfg(tmp_path, 'profile = "qwen4-35b"\n', qwen4_35b="[engine]\nmax_seqs = 3\n")  # (one of yours has it: that one)
    assert c.resolve().profile == "qwen4-35b" and c.resolve()["engine.max_seqs"] == 3


def test_each_profile_has_an_id_of_its_own(tmp_path):
    own = '[model]\nserved_model_name = "Mine"\naliases = ["claude-local", "gpt"]\n'
    c = cfg(tmp_path, 'profile = "a"\n', a=own, b="")
    assert c.ids()["a"] == ("Mine", ["claude-local", "gpt"]) and c.ids()["b"] == ("b", [])
    assert c.resolve("a").model_id == "Mine" and c.resolve("b").model_id == "b"
    # (the variable: for the profile the settings choose)
    c = config.Config(environ={"SERVED_MODEL_NAME": "env"}, path=c.path)
    assert c.ids()["a"][0] == c.resolve().model_id == "env" and c.ids()["b"][0] == c.resolve("b").model_id == "b"
    (tmp_path / "profiles/b.toml").write_text('[model]\nserved_model_name = "CLAUDE-local"\n')
    config.Config(environ={}, path=c.path)  # (without switching a name chooses nothing)
    for change in ({"QJET_MODEL_SWITCH": "1"}, None):
        with pytest.raises(config.ConfigError, match="a and b have the same name in the API"):
            if change:
                config.Config(environ=change, path=c.path)
            else:
                config.write_settings(c.path, {"server": {"model_switch": True}})
    config.write_settings(c.path, {"profile": "b", "values": {"model.served_model_name": None}, "server": {"model_switch": True}})
    with pytest.raises(config.ConfigError, match="same name"):
        config.write_settings(c.path, {"profile": "b", "values": {"model.aliases": ["mine"]}})
    config.copy_profile(c.path, "a", "c")  # (a copy has a name of its own)
    assert config.Config(environ={}, path=c.path).ids()["c"] == ("c", [])


def test_rename_a_profile(tmp_path, monkeypatch):
    monkeypatch.delenv("QJET_PROFILE", raising=False)
    c = cfg(tmp_path, '# mine\nprofile = "a-custom"\n', a_custom="# why\n[engine]\nmax_seqs = 2\n", b="[model]\nserved_model_name = \"api\"\n")
    new = config.rename_profile(c.path, "a-custom", "agents")
    assert new.read_text().startswith("# why") and c.path.read_text() == '# mine\nprofile = "agents"\n'
    c = config.Config(environ={}, path=c.path)
    assert set(c.users) == {"agents", "b"} and c.resolve().model_id == "agents" and c.resolve()["engine.max_seqs"] == 2
    config.rename_profile(c.path, "b", "c")
    assert "profile = \"agents\"" in c.path.read_text()  # (not the chosen one)
    config.rename_profile(c.path, "agents", "Agents")  # (another case)
    for old, name, why in (("Agents", "C", "there is a profile 'c'"), ("Agents", "qwen4-35b-gguf", "there is a profile"), ("Agents", "a b", "letters"),
                           ("Agents", "../x", "letters"), ("nope", "x", "no profile"), ("qwen4-35b-gguf", "x", "shipped")):
        with pytest.raises(config.ConfigError, match=why):
            config.rename_profile(c.path, old, name)
    config.set_value(c.path, "server.model_switch", True)
    with pytest.raises(config.ConfigError, match="same name in the API"):  # (c's id)
        config.rename_profile(c.path, "Agents", "API")
    monkeypatch.setenv("QJET_PROFILE", "Agents")
    with pytest.raises(config.ConfigError, match="QJET_PROFILE"):
        config.rename_profile(c.path, "Agents", "x")
    assert set(config.Config(environ={}, path=c.path).users) == {"Agents", "c"} and config.Config(environ={}, path=c.path).resolve().profile == "Agents"


def test_the_scripts_the_windows_package_runs_find_their_modules(tmp_path):
    """The package's Python (its ._pth file) does not put a script's directory in sys.path; neither does -I. The tray
    app runs `config.py --json vars` before each start of the server."""
    def run(script, *args):
        return subprocess.run([sys.executable, "-I", str(ROOT / script), *args], capture_output=True, text=True, cwd=tmp_path)

    p = run("frontend/config.py", "--config", str(tmp_path / "qjet.toml"), "--json", "vars")
    assert p.returncode == 0, p.stderr
    assert "PORT" in json.loads(p.stdout)["vars"]
    for script in ("frontend/configurator.py", "frontend/migrate_config.py", "scripts/download_weights.py"):
        p = run(script, "--help")
        assert p.returncode == 0, p.stderr
