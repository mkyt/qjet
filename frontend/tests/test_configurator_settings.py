"""No setting is missing from the configurator: every setting of config.SCHEMA has a control on its page, and what is
typed there is what the files then say. A setting added to the schema is tested without a change here."""

import json
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "reference"))

import catalog  # noqa: E402
import config  # noqa: E402
import configurator  # noqa: E402


def typed(row):
    """(what is typed or chosen in the row's control, the value it means): another value than the one in effect."""
    kind, now = row["kind"], row["default"]
    if row["key"] == "server.api_key":
        return "", "new-key"  # (made by the page's checkbox)
    if row["choices"]:
        value = next(c for c in row["choices"] if c != now)
        return value, value
    if kind == "bool":
        return ("false", False) if now else ("true", True)
    if kind in ("int", "float"):
        lo, hi = row["lo"], row["hi"]
        value = next(v for v in (lo, hi, 1, 2) if v is not None and v != now and (lo is None or v >= lo) and (hi is None or v <= hi))
        return str(value), value
    return {"str": ("some-text", "some-text"), "list": ("one, two", ["one", "two"]),
            "table": ('{"a": true, "b": {"c": "d"}}', {"a": True, "b": {"c": "d"}})}[kind]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_every_setting_can_be_changed_on_the_page(tmp_path, monkeypatch):
    for s in config.SCHEMA:
        if s.env:
            monkeypatch.delenv(s.env, raising=False)
    pages, expected = {}, {}
    for family, m in catalog.models().items():
        path = tmp_path / family / "qjet.toml"
        app = configurator.App(path)
        settings = app.get("/api/settings", {"profile": m["default_profile"]})
        values = {r["key"]: typed({**r, "default": settings["values"][r["key"]]}) for r in settings["rows"] if r["key"] != "profile"}
        expected[family] = {k: v for k, (_, v) in values.items()}
        pages[family] = {"settings": settings, "models": app.get("/api/models", {}), "texts": {k: t for k, (t, _) in values.items()}}
    shown = {r["key"] for p in pages.values() for r in p["settings"]["rows"]}
    assert shown == set(config.BY_KEY)  # (each belongs to a model or to all)

    data = tmp_path / "pages.json"
    data.write_text(json.dumps(pages), encoding="utf-8")
    script = pathlib.Path(__file__).with_name("configurator_settings.mjs")
    r = subprocess.run(["node", str(script), str(data)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    for family, changes in json.loads(r.stdout).items():
        path = tmp_path / family / "qjet.toml"
        assert {**changes["values"], **changes["server"]} == expected[family], family
        configurator.save(path, {"profile": pages[family]["settings"]["profile"], "save_as": "mine", **changes})
        got = config.Config(environ={}, path=path)
        table = got.table("mine")[0]
        for key, value in expected[family].items():
            section, name = key.split(".", 1)
            written = got.user["server"][name] if section == "server" else table[section][name]
            assert written == value, key
