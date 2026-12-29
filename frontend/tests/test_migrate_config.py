"""migrate_config.py: the settings of older versions in the files of this one."""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "reference"))

import config  # noqa: E402
import migrate_config  # noqa: E402

V0110 = """# my settings
profile = "qwen4-35b"

[server]
port = 8100  # mine

[profiles.qwen4-35b]
extends = "qwen4-35b"

[profiles.qwen4-35b.engine]
max_seqs = 2

[profiles.long]
extends = "qwen4-35b"
description = "long"

[profiles.long.engine]
max_tokens = 524288

[profiles.long.request_defaults]
chat_template_kwargs = { enable_thinking = false }

[profiles.agents]
extends = "long"

[profiles.agents.request_defaults]
chat_template_kwargs = { x = 1 }

[profiles.agents.env]
Q27_NO_GRAPH = "1"
"""


def test_profile_tables_of_v0110_become_files(tmp_path):
    path = tmp_path / "qjet.toml"
    path.write_text(V0110, encoding="utf-8")
    with pytest.raises(config.ConfigError, match="older version"):
        config.Config(environ={}, path=path)
    lines = migrate_config.migrate(path)
    assert lines and (tmp_path / "qjet.toml.old").read_text(encoding="utf-8") == V0110
    text = path.read_text(encoding="utf-8")
    assert "# my settings" in text and "port = 8100  # mine" in text and "[profiles" not in text
    c = config.Config(environ={}, path=path)
    assert set(c.users) == {"qwen4-35b-custom", "long", "agents"}
    r = c.resolve()
    # (the profile that changed the shipped one is a copy of the user's, chosen as the shipped one was)
    assert r.profile == "qwen4-35b-custom" and r["engine.max_seqs"] == 2 and r["engine.kv_dtype"] == "fp8"
    assert r.values == {**c.resolve("qwen4-35b-gguf").values, "engine.max_seqs": 2, "profile": "qwen4-35b-custom"}
    long = c.resolve("long")
    assert long["engine.max_seqs"] == 2 and long["engine.max_tokens"] == 524288  # (it extended the user's qwen4-35b)
    a = c.resolve("agents")
    assert a["request_defaults.chat_template_kwargs"] == {"enable_thinking": False, "x": 1} and a.raw_env == {"Q27_NO_GRAPH": "1"}
    assert a["engine.max_tokens"] == 524288 and a.profile == "agents"
    assert migrate_config.migrate(path) == []  # (once)
    assert migrate_config.main(["--config", str(path)]) == 0


def test_a_file_in_the_way_stops_it(tmp_path):
    path = tmp_path / "qjet.toml"
    path.write_text("[profiles.long.engine]\nmax_seqs = 2\n", encoding="utf-8")
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles/long.toml").write_text("", encoding="utf-8")
    assert migrate_config.main(["--config", str(path)]) == 1
    assert path.read_text(encoding="utf-8") == "[profiles.long.engine]\nmax_seqs = 2\n"  # (nothing changed)


def test_an_older_package_settings_ini_becomes_qjet_toml(tmp_path):
    ini = tmp_path / "settings.ini"
    ini.write_text("; comment\n[env]\nWEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL\nPORT=8003\nMAX_SEQS=2\n"
                   "HF_HOME=D:\\weights\nQWEN4_EXPERTS_ADAPT=0\nQ27_NO_GRAPH=1\n", encoding="utf-16")
    path = tmp_path / "qjet.toml"
    assert migrate_config.migrate(path, ini) and migrate_config.migrate(path, ini) == []  # (once: qjet.toml stays)
    r = config.Config(environ={}, path=path, package=False).resolve()
    assert r.profile == "custom" and r["server.port"] == 8003 and r["engine.max_seqs"] == 2
    assert r["engine.kv_dtype"] == "fp8" and r["engine.experts_adapt"] == "0" and r.raw_env == {"Q27_NO_GRAPH": "1"}
    assert r["server.hf_home"] == "D:\\weights" or r["server.hf_home"].endswith("D:\\weights")
    assert migrate_config.migrate(tmp_path / "other.toml", tmp_path / "missing.ini") == []


def test_the_names_of_v0160_become_todays(tmp_path):
    path = tmp_path / "qjet.toml"
    path.write_text('# mine\nprofile = "qwen4-35b-1m"  # long\n[server]\nport = 8100\n', encoding="utf-8")
    assert "qwen4-35b-1m is qwen4-35b-gguf-1m now" in migrate_config.migrate(path)[0]
    assert 'profile = "qwen4-35b-gguf-1m"' in path.read_text() and "# mine" in path.read_text() and "port = 8100" in path.read_text()
    assert migrate_config.migrate(path) == []
    # A profile of the user's with a name that is a shipped one's now.
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles/qwen4-35b-nvfp4.toml").write_text("[engine]\nmax_seqs = 3\n")
    path.write_text('profile = "qwen4-35b-nvfp4"\n')
    with pytest.raises(config.ConfigError, match="migrate_config"):
        config.Config(environ={}, path=path)
    assert len(migrate_config.migrate(path)) == 2 and migrate_config.migrate(path) == []
    r = config.Config(environ={}, path=path).resolve()
    assert r.profile == "qwen4-35b-nvfp4-custom" and r["engine.max_seqs"] == 3
