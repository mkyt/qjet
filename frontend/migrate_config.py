"""Rewrites the settings of older versions into the files of this one (the updates run it: scripts/serve.sh update,
and update.cmd of the Windows package). It does nothing when there is nothing to rewrite, so it can run every time.

  - qjet.toml with [profiles.NAME] tables (v0.11.0): each profile becomes its own file, profiles/NAME.toml next to
    qjet.toml, with all its settings: what it took from another through `extends` is written out. A profile of a
    shipped profile's name (which changed the shipped one) becomes NAME-custom, and `profile` follows it. The tables
    leave qjet.toml; the old file stays as qjet.toml.old.
  - The shipped profiles' names of v0.16.0 and before (qwen3.8-27b, qwen4-35b, ...): `profile` of qjet.toml gets
    today's (config.RENAMED). A profile of yours with a name that is a shipped one's now becomes NAME-custom, and
    `profile` follows it.
  - --legacy FILE, when there is no qjet.toml: a qjet.toml from the variables of a settings.ini (the Windows package
    before v0.11.0) or an .env, with a profile `custom` (a copy of the shipped profile of their model, with their
    values) that it chooses. Variables the settings do not know go to the profile's [env].

    python frontend/migrate_config.py [--config FILE] [--legacy settings.ini]

The rest of the code reads only the files of this version (config.py says what to run when it finds older ones).
"""

import argparse
import os
import pathlib
import sys
import tomllib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import config  # noqa: E402
from config import ConfigError  # noqa: E402


# ------------------------------------------------------------ variables (settings.ini, .env)


def read_env_file(path):
    """{NAME: value} of an .env file or the [env] section of a settings.ini."""
    text = pathlib.Path(path).read_bytes()
    if text[:2] == b"\xff\xfe":
        text = text.decode("utf-16")
    else:
        text = text.decode("utf-8-sig", errors="replace")
    out, in_env, ini = {}, True, False
    for line in text.splitlines():
        line = line.strip()
        if not line or line[0] in ";#":
            continue
        if line.startswith("["):
            ini = True
            in_env = line.lower() == "[env]"
            continue
        if in_env and "=" in line:
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            out[k.upper() if ini else k] = v.strip().strip('"').strip("'")
    return out


def from_variables(path, variables, origin):
    """Writes qjet.toml (global settings, profile = the new one) and a profile `custom` from the variables."""
    glob, prof, raw = {}, {}, {}
    for k, v in variables.items():
        s = config.BY_ENV.get(k)
        if v == "":
            continue
        if s is None:
            raw[k] = v
        elif s.key != "profile":
            (glob if config.is_global(s) else prof)[s.key] = s.check(s.from_env(v), k)
    path = pathlib.Path(path)
    text = f"# QJet settings (docs/configuration.md), made from {origin} by migrate_config.py.\n"
    if glob:
        for k, v in glob.items():
            text = config.edit_text(text, ("server",), config.BY_KEY[k].name, v)
    config.write_checked(path, text, lambda tmp: config.Config(environ={}, path=tmp))
    cfg = config.Config(environ={}, path=path)
    name = cfg.own_name(None)
    base = config.base_profile(prof.get("model.weights", config.BY_KEY["model.weights"].default))
    config.copy_profile(path, base, name, f"Your settings from {origin}")
    for k, v in prof.items():
        config.set_value(path, k, v, name)
    if raw:
        target = config.profile_path(path, name)
        text = config.read_file_text(target)
        for k, v in raw.items():
            text = config.edit_text(text, ("env",), k, v)
        config.write_checked(target, text, config.check_profile_file(target))
    config.set_value(path, "profile", name)
    return [f"{path}: made from {origin} (profile {name}: {config.profile_path(path, name)})"]


# ------------------------------------------------------------ [profiles.NAME] and extends (v0.11.0)


def merged(base, table):
    """A profile's table over another's (the rules of v0.11.0: a table key by key, chat_template_kwargs too)."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in table.items():
        if k == "extends":
            continue
        if isinstance(v, dict):
            sec = dict(out.get(k) or {})
            for n, x in v.items():
                if n == "chat_template_kwargs" and isinstance(sec.get(n), dict) and isinstance(x, dict):
                    x = dict(sec[n], **x)
                sec[n] = x
            out[k] = sec
        else:
            out[k] = v
    return out


def flatten(name, users, shipped, seen=()):
    """The settings of a profile of v0.11.0 with what it extends written out."""
    if name in seen:
        raise ConfigError(f"profile {name!r}: extends goes round ({' -> '.join(seen + (name,))})")
    if name not in users:
        if name not in shipped:
            raise ConfigError(f"no profile {name!r} (extended by {seen[-1]!r})" if seen else f"no profile {name!r}")
        return {k: v for k, v in shipped[name].items()}
    table = users[name]
    parent = table.get("extends")
    if parent == name:  # (a profile of a shipped one's name that extends it: the shipped one)
        if name not in shipped:
            raise ConfigError(f"profile {name!r} extends itself, and no shipped profile has that name")
        base = shipped[name]
    elif parent:
        base = flatten(parent, users, shipped, seen + (name,))
    else:
        base = {}
    return merged(base, table)


def profile_text(name, data):
    lines = [f"# The profile {name}, from [profiles.{name}] of qjet.toml (written out by migrate_config.py)."]
    if "description" in data:
        lines.append(f"description = {config.toml_value(data['description'])}")
    for sec in config.SECTIONS + ("env",):
        if data.get(sec):
            lines += ["", f"[{sec}]"] + [f"{config.toml_key(k)} = {config.toml_value(v)}" for k, v in data[sec].items()]
    return "\n".join(lines) + "\n"


def without_profiles(text):
    """The text of qjet.toml without its [profiles...] tables."""
    out, skipping = [], False
    for line in text.splitlines():
        m = config.HEADER.match(line)
        if m:
            keys = config.header_keys(m.group(1))
            skipping = bool(keys) and keys[0] == "profiles"
        elif line.lstrip().startswith("[["):
            skipping = False
        if not skipping:
            out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out) + "\n"


def from_profile_tables(path):
    path = pathlib.Path(path)
    text = config.read_file_text(path)
    data = config.read_toml(path)
    users = data.get("profiles")
    if not isinstance(users, dict):
        return []
    shipped = shipped_profiles()
    shipped.update({old: shipped[new] for old, new in config.RENAMED.items()})  # (the names it had then)
    existing = {f.stem for f in config.user_profile_dir(path).glob("*.toml")}
    taken = set(shipped) | existing | set(users)
    files, renamed = {}, {}
    for name in users:
        new = name
        if name in shipped:
            new, n = f"{name}-custom", 1
            while new in taken:
                n += 1
                new = f"{name}-custom-{n}"
            taken.add(new)
            renamed[name] = new
        elif name in existing:
            raise ConfigError(f"{config.profile_path(path, name)} exists already, and [profiles.{name}] of {path} "
                              f"would replace it: rename one of them")
        table = flatten(name, users, shipped)
        target = config.profile_path(path, new)
        files[target] = profile_text(name, table)
        config.check_profile(tomllib.loads(files[target]), str(target))  # (all checked before anything is written)
    new_text = without_profiles(text)
    chosen = data.get("profile")
    if chosen in renamed:
        new_text = config.edit_top(new_text, "profile", renamed[chosen])
    for target, body in files.items():
        config.write_checked(target, body, config.check_profile_file(target))
    backup = path.with_name(path.name + ".old")
    backup.write_bytes(path.read_bytes())
    config.write_checked(path, new_text, lambda tmp: config.Config(environ={}, path=tmp))
    out = [f"{path}: the profiles of an older version are files now (the old file: {backup})"]
    for target in files:
        out.append(f"  {target}")
    for old, new in renamed.items():
        out.append(f"  [profiles.{old}] changed the shipped profile {old}: it is the profile {new}" +
                   (" (and the chosen one)" if chosen == old else ""))
    return out


def shipped_profiles():
    return {f.stem: config.read_toml(f) for f in sorted(config.PROFILE_DIR.glob("*.toml"))}


def from_old_names(path):
    """Today's names of the shipped profiles (v0.16.0 and before had others): `profile` of the file, and the user's
    profiles whose name is a shipped one's now."""
    path = pathlib.Path(path)
    chosen = config.read_toml(path).get("profile")
    shipped, folder = set(shipped_profiles()), config.user_profile_dir(path)
    own = {f.stem for f in folder.glob("*.toml")}
    out, new_name = [], None if chosen in own else config.RENAMED.get(chosen)
    for name in sorted(own & shipped):
        new, n = f"{name}-custom", 1
        while new in own or new in shipped:
            n += 1
            new = f"{name}-custom-{n}"
        own.add(new)
        (folder / f"{name}.toml").rename(folder / f"{new}.toml")
        out.append(f"{folder / name}.toml: {name} is the name of a shipped profile now: yours is {new}")
        if chosen == name:
            new_name = new
    if new_name:
        config.write_checked(path, config.edit_top(config.read_file_text(path), "profile", new_name),
                             lambda tmp: config.Config(environ={}, path=tmp))
        out.append(f"{path}: the profile {chosen} is {new_name} now")
    return out


def migrate(path, legacy=None):
    """Rewrites what there is to rewrite; returns lines that say what it did (none: nothing to do)."""
    path = pathlib.Path(path)
    if not path.exists():
        if legacy and pathlib.Path(legacy).is_file():
            return from_variables(path, read_env_file(legacy), pathlib.Path(legacy).name)
        return from_old_names(path)
    return from_profile_tables(path) + from_old_names(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="the user's file (default: QJET_CONFIG, else config/qjet.toml)")
    ap.add_argument("--legacy", help="a settings.ini or .env to make the user's file from when there is none")
    a = ap.parse_args(argv)
    path = pathlib.Path(a.config) if a.config else config.user_path()
    try:
        for line in migrate(path, a.legacy):
            print(line)
        config.Config(environ=dict(os.environ, QJET_CONFIG=str(path)), path=path)  # (this version reads it)
    except ConfigError as e:
        print(f"settings: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
