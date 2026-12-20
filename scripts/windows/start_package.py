r"""start.cmd of the Windows package: qjet.toml and profiles\ next to it, then the weight download and the server in
this console. The tray app starts them the same way. (update.cmd rewrites the settings of older versions:
app\frontend\migrate_config.py.)"""

import os
import pathlib
import subprocess
import sys
import webbrowser

ROOT = pathlib.Path(__file__).resolve().parents[2]
FRONTEND = next((p for p in (ROOT / "app/frontend", ROOT / "frontend") if p.is_dir()), ROOT / "app/frontend")
sys.path.insert(0, str(FRONTEND))

import config  # noqa: E402


def server_env(environ, root, launcher="start"):
    """The server's environment and notes for the log: this one with QJET_CONFIG (qjet.toml in the folder) and
    QJET_LAUNCHER. HF_HOME is left out: only qjet.toml moves the weights out of this folder, not a variable of the
    whole PC."""
    env, notes = dict(environ), []
    outside = env.pop("HF_HOME", None)
    if outside:
        notes.append(f"HF_HOME={outside} in the environment is not used: set server.hf_home in qjet.toml to use that cache")
    env.setdefault("QJET_CONFIG", os.path.join(root, "qjet.toml"))
    env["QJET_LAUNCHER"] = launcher
    return env, notes


def settings_notes(resolved):
    """The settings the environment gives (over qjet.toml), for the log."""
    return [f"{s.env}={resolved.from_env[s.key]} from the environment (over qjet.toml)" for s in config.SCHEMA
            if s.key in resolved.from_env]


def main():
    env, notes = server_env(os.environ, str(ROOT))
    try:
        if (ROOT / "settings.ini").is_file() and not os.path.exists(env["QJET_CONFIG"]):
            notes.append("settings.ini is not read: python\\python.exe app\\frontend\\migrate_config.py --config "
                         "qjet.toml --legacy settings.ini makes qjet.toml from it (update.cmd does that)")
        resolved = config.Config(environ=env).resolve()
    except config.ConfigError as e:
        print(f"settings: {e}")
        return 1
    for note in notes + settings_notes(resolved) + resolved.notes:
        print(note, flush=True)
    python = sys.executable
    try:
        if subprocess.call([python, str(ROOT / "app/scripts/download_weights.py")], env=env, cwd=ROOT):
            print("The weights could not be downloaded.")
            return 1
        port = resolved["server.port"]
        if resolved["server.open_ui"]:
            webbrowser.open(f"http://127.0.0.1:{port}/ui")
        while True:  # (75: the server stopped to start again with new settings, frontend/server.py RESTART_EXIT)
            code = subprocess.call([python, str(ROOT / "app/frontend/server.py")], env=env, cwd=ROOT)
            if code != 75:
                return code
            print("starting the server again for its new settings", flush=True)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
