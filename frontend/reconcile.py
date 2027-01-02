"""The server follows its settings files (qjet.toml and the user's profiles): the configurator, an editor or
`config.py set` change a file, and the server applies the change (docs/configuration.md, "How settings work"). The
server itself never writes them.

- A change is noticed by polling (inotify does not see Windows' writes under WSL2's /mnt/c), and taken when the files
  have stayed the same for a moment (not halfway through a save).
- What it takes comes from the settings' `apply` (config.py): "now" settings apply at once; "engine" settings restart
  the engine with the new profile (config.py's resolve, the same as a profile switch); "server" settings restart the
  server process. Restarts wait until no request runs.
- A file with an error is not applied: the server goes on with what it has, and the state says which file and key.
- Settings that cannot be served (weights or a draft model not downloaded) wait: the server goes on with what it has
  and tries again, so a download that ends applies them.
- The settings that applied are copied to state/last-good/; the server starts with that copy when the files have an
  error at its start.
- A profile that a request switched to (switching.py) stays in use over the file's `profile`, until that changes or is
  chosen again (config.write_settings touches the file then); its settings are followed as the file's profile's are.
- Temporary settings (change(): the stats page, POST /admin/settings) are applied the same way, over the files' values,
  and are in memory only. A change of the files ends them: the server then has what the files say.
- Settings the server's environment fixes win over the files: a change of one in a file does nothing, so the log says
  so, and the state lists them (settings.env: the configurator marks their rows).
- The state is also in state/qjet.state.json, for the tray and the configurator (no HTTP needed).
"""

import hashlib
import json
import os
import pathlib
import shutil
import threading
import time

import config

POLL_S = 1.0        # how often the files are read
SETTLE_S = 1.0      # how long they must stay the same before a change is taken
RETRY_S = 15.0      # how often settings that wait for files are tried again
HEARTBEAT_S = 10.0  # the state file is written at least this often


def state_dir(path):
    """state/ next to the user's file."""
    return pathlib.Path(path).parent / "state"


def files_digest(path):
    """A hash of the user's file and profiles (what the server follows); b"-" for a missing file."""
    h = hashlib.sha256()
    path = pathlib.Path(path)
    files = [path] + sorted(config.user_profile_dir(path).glob("*.toml"))
    for f in files:
        h.update(str(f.name).encode() + b"\0")
        try:
            h.update(f.read_bytes())
        except OSError:
            h.update(b"-")
    return h.hexdigest()[:16]


def diff(old, new):
    """{key: (old value, new value)} of two config.Resolved (the profile's name as "profile", a variable of its
    [env] as "env.NAME")."""
    out = {k: (old.values.get(k), v) for k, v in new.values.items() if old.values.get(k) != v}
    a, b = old.raw_env, new.raw_env
    out.update({f"env.{k}": (a.get(k), b.get(k)) for k in {**a, **b} if a.get(k) != b.get(k)})
    if old.profile != new.profile:
        out["profile"] = (old.profile, new.profile)
    return out


def resolved_in(cfg, name):
    """A profile's settings as the server has them (config.resolve: one that nobody chose keeps the model's drafter)."""
    return cfg.resolve(None if name == cfg.profile_name() else name)


effect = config.effect  # (what a change takes: the same function as the configurator's)


def env_fixed(resolved):
    """[{key, env, value}] of the settings the environment sets (secret values masked)."""
    if resolved is None:
        return []
    return [{"key": k, "env": config.BY_KEY[k].env, "value": config.masked(k, resolved.values.get(k))}
            for k, src in sorted(resolved.sources.items()) if src == "environment" and k in config.BY_KEY]


def env_over(resolved):
    """The lines of config.Resolved.notes that say a variable wins over a file's value."""
    return [n for n in resolved.notes if " of the environment over " in n]


def snapshot(path, profile):
    """Copies the user's file and the profile in use into state/last-good/ (what the server starts with when the
    files have an error)."""
    path = pathlib.Path(path)
    if not path.is_file():
        return
    good = state_dir(path) / "last-good"
    tmp = good.with_name("last-good.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "profiles").mkdir(parents=True)
    shutil.copy2(path, tmp / path.name)
    if profile:
        p = config.profile_path(path, profile)
        if p.is_file():
            shutil.copy2(p, tmp / "profiles" / p.name)
    shutil.rmtree(good, ignore_errors=True)
    tmp.rename(good)


def last_good(path):
    """The copy's file (state/last-good/<name>), or None."""
    f = state_dir(path) / "last-good" / pathlib.Path(path).name
    return f if f.is_file() else None


class Reconciler:
    """Follows the files for a running server. hooks (server.py):
    - resolved(): the settings in use (config.Resolved); environ: the server's config.Environ
    - apply_now(resolved, keys): applies "now" settings
    - switch(resolved): restarts the engine with the settings (raises an exception with the reason when they cannot
      be served: the change then waits)
    - idle(): no request runs
    - restart_server(): starts the server process again (does not return)
    - servable(resolved), optional: why a server restart with the settings would not start, else None (it waits)
    - status(): the server's own state for the state file ({engine, model, host, port, ...})
    - switched(name=...), optional: the profile a request switched to, else None; with an argument, sets it
    - log(text, level): the server's log"""

    def __init__(self, path, environ, hooks, from_copy=False):
        self.path = pathlib.Path(path)
        self.environ, self.h = environ, hooks
        self.lock = threading.Lock()
        self.seen = files_digest(self.path)
        self.touched = self.mtime()
        self.file_profile = self.chosen()
        self.applied = None if from_copy else self.seen  # (started from last-good: the files' error is shown)
        self.seen_at = time.monotonic()
        self.error = None      # the files' error (not applied)
        self.waiting = None    # (keys, why) of settings that wait for files
        self.pending = None    # "engine" | "server": a restart waiting until no request runs
        self.tried = 0.0
        self.written = (None, 0.0)
        self.stopping = False
        self.again = False     # the file was written again as it was, while the server has something else than it
        self.changed_for = None  # the files' digest under the temporary settings (another one ends them)
        self.picked = None     # the temporary profile, chosen by change() (a request's stays when the files change)
        try:                   # the files' values the environment wins over (config.Resolved.notes; logged at the start)
            self.shadowed = env_over(hooks["resolved"]())
        except (KeyError, AttributeError, TypeError):
            self.shadowed = []

    def mtime(self):
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return None

    def chosen(self):
        """The profile the files (and QJET_PROFILE) name; None also when they have an error."""
        try:
            return self.environ.config().profile_name()
        except config.ConfigError:
            return None

    def resolve(self, again):
        """The settings the server should have, and the file's profile. again: the file was written with the same
        content (its profile chosen again)."""
        switched = self.h.get("switched", lambda *_: None)
        if self.changed_for and (again or self.changed_for != self.seen):
            config.Config(environ=self.environ.own)  # (an error: the server goes on with all it has)
            if self.environ.temporary or self.picked:
                self.h["log"]("settings: the files changed, which ends the temporary settings", "info")
            if self.picked and self.picked == switched():
                switched(None)
            self.environ.temporary, self.changed_for, self.picked = {}, None, None
        cfg = self.environ.config()
        name = cfg.profile_name()
        over = switched()
        if over and over not in cfg.names() and (new := self.renamed(cfg)):
            over = switched(new)
        # (the file's profile renamed: its old name is gone, and no other was chosen)
        other = name != self.file_profile and self.file_profile in cfg.names()
        if over and (again or other or name == over or over not in cfg.names()):
            over = switched(None)
        self.file_profile = name
        return cfg.resolve(over or None), name

    def change(self, profile=None, values=None, server=None, reset=False):
        """Temporary settings, over the files' and in no file: another profile, values of it (default: the one in use) and
        [server]'s, {key: value (None: as if the files had none)}; reset: first back to the files' settings (and
        profile). Applied like a change of the files. ConfigError, and nothing changes, for a value that is not valid,
        that the environment sets, or that needs a server restart. Returns {profile, changed, effect}."""
        with self.lock:
            files = config.Config(environ=self.environ.own)
            old, switched = self.h["resolved"](), self.h.get("switched", lambda *_: None)
            fixed = {e["key"]: e["env"] for e in env_fixed(old)}
            name = old.profile if not reset else files.profile_name()
            if profile:
                name = files.canonical(profile)
                files.table(name)  # (ConfigError: no such profile)
                if name != old.profile and "model.weights" in fixed:
                    raise config.ConfigError(f"profile {name}: WEIGHTS in the server's environment sets the model, whatever the profile")
            temporary = {} if reset else {k: dict(v) for k, v in self.environ.temporary.items()}
            for table, wanted in ((name, values), (None, server)):
                for key, value in (wanted or {}).items():
                    s = config.BY_KEY.get(key)
                    if s is None or config.is_global(s) != (table is None):
                        raise config.ConfigError(f"unknown setting {key!r}" if s is None else
                                                 f"{key}: a setting of {'a profile' if table is None else '[server]'}")
                    if key in fixed:
                        raise config.ConfigError(f"{key}: {fixed[key]} in the server's environment sets it")
                    if s.apply == "server":
                        raise config.ConfigError(f"{key} is read when the server starts: set it in the configurator")
                    temporary.setdefault(table, {})[key] = None if value is None else s.check(value, key)
            for table in list(temporary):  # (a value the files have is not a temporary one)
                if table is None or table in files.names():
                    base = resolved_in(files, table or name).values
                    now = resolved_in(config.Config(environ=self.environ.own, temporary=temporary), table or name).values
                    temporary[table] = {k: v for k, v in temporary[table].items() if now[k] != base[k]}
                if not temporary[table] or (table is not None and table not in files.names()):
                    del temporary[table]
            new = resolved_in(config.Config(environ=self.environ.own, temporary=temporary), name)
            changes = diff(old, new)
            if profile or reset:
                self.picked = None if name == files.profile_name() else name
                switched(self.picked)
            self.environ.temporary, self.changed_for = temporary, self.seen if temporary or self.picked else None
            self.applied = None
            self.waiting = self.pending = None
        self.tried = time.monotonic()
        self.reconcile(self.seen)
        return {"profile": name, "changed": sorted(changes), "effect": effect(changes)}

    def temporary(self):
        """[{key, value, file}] of what the server has and its files do not: the profile switched to ("profile") and the
        temporary settings in use, with the files' values (secret ones masked)."""
        old, t = self.h["resolved"](), self.environ.temporary
        over = self.h.get("switched", lambda *_: None)()
        out = [{"key": "profile", "value": over, "file": self.file_profile}] if over and over != self.file_profile else []
        mine = [*(t.get(old.profile) or {}), *(t.get(None) or {})] if t else []
        if not mine:
            return out
        try:
            base = resolved_in(config.Config(environ=self.environ.own), old.profile).values
        except config.ConfigError:
            base = {}
        return out + [{"key": k, "value": config.masked(k, (t.get(old.profile) or {}).get(k, (t.get(None) or {}).get(k))),
                       "file": config.masked(k, base.get(k))} for k in mine]

    def renamed(self, cfg):
        """The profile of the user's with the settings in use, whose own is gone: its new name, or None."""
        old = self.h["resolved"]()
        for name in cfg.users:
            try:
                r = cfg.resolve(name)
            except config.ConfigError:
                continue
            if set(diff(old, r)) == {"profile"}:
                return name
        return None

    def start(self):
        threading.Thread(target=self.run, daemon=True, name="settings-watch").start()

    def run(self):
        while not self.stopping:
            time.sleep(POLL_S)
            try:
                self.poll()
            except Exception as e:  # noqa: BLE001  (never stop following the files)
                self.h["log"](f"settings: {type(e).__name__}: {e}", "error")

    def poll(self, now=None):
        now = time.monotonic() if now is None else now
        digest, touched = files_digest(self.path), self.mtime()
        again = touched != self.touched and digest == self.seen
        self.touched = touched
        if digest != self.seen:
            self.seen, self.seen_at = digest, now
        elif again and (self.environ.temporary or self.h.get("switched", lambda *_: None)()):
            self.applied, self.again = None, True
        settled = now - self.seen_at >= SETTLE_S
        retry = (self.waiting or self.pending) and now - self.tried >= (RETRY_S if self.waiting else POLL_S)
        if settled and (digest != self.applied or retry):
            self.tried = now
            self.reconcile(digest)
        self.write_state()

    def reconcile(self, digest):
        with self.lock:
            if not self.path.is_file():
                self.error = f"{self.path} is missing: the server goes on with the settings it has"
                self.applied = digest
                return
            try:
                new, own = self.resolve(self.again)
                self.again = False
            except config.ConfigError as e:
                if self.error != str(e):
                    self.h["log"](f"settings not applied (the server goes on with what it has): {e}", "error")
                self.error, self.applied = str(e), digest
                return
            self.error = None
            shadowed = env_over(new)
            if shadowed != self.shadowed:
                self.shadowed = shadowed
                for line in shadowed:
                    self.h["log"](f"settings: the environment wins over the file: {line}", "warn")
            old = self.h["resolved"]()
            changes = diff(old, new)
            kind = effect(changes)
            if set(changes) == {"profile"}:  # (a new name, the same settings)
                kind = "now"
            if not changes:
                self.applied, self.waiting, self.pending = digest, None, None
                if digest != self.changed_for:
                    snapshot(self.path, own)
                return
            if kind == "now":
                self.h["apply_now"](new, list(changes))
                self.done(digest, new, changes, "applied")
                return
            if not self.h["idle"]():
                if self.pending != kind:
                    self.h["log"](f"settings changed ({', '.join(sorted(changes))}): the {kind} restarts when the "
                                  "running requests finish", "info")
                self.pending = kind
                return
            if kind == "server" and (why := self.h.get("servable", lambda _: None)(new)):
                self.wait(digest, changes, why)
                return
            if kind == "server":
                self.pending = None
                self.done(digest, new, changes, "the server restarts with")
                self.write_state(force=True, state="restarting")
                self.h["restart_server"]()
                return
            try:
                self.h["switch"](new)
            except Exception as e:  # noqa: BLE001  (the reason is shown; the change waits)
                self.wait(digest, changes, str(e))
                return
            self.h["apply_now"](new, list(changes))  # (the "now" settings of the same change)
            self.done(digest, new, changes, "the engine restarted with")

    def wait(self, digest, changes, why):
        if not self.waiting or self.waiting[1] != why:
            self.h["log"](f"settings wait (the server goes on with what it has): {why}", "warn")
        self.waiting, self.pending, self.applied = (sorted(changes), why), None, digest  # (tried again: RETRY_S)

    def done(self, digest, new, changes, what):
        self.applied, self.waiting, self.pending = digest, None, None
        text = ", ".join(f"{k}={config.masked(k, v[1])}" for k, v in sorted(changes.items()))
        self.h["log"](f"settings {what}: {text}", "warn" if what != "applied" else "info")
        if digest == self.changed_for:  # (the files are as they were: they may even be waiting for their weights)
            return
        try:
            snapshot(self.path, self.file_profile)
        except OSError as e:
            self.h["log"](f"settings: the copy in {state_dir(self.path)} failed: {e}", "warn")

    def state(self):
        """The state file's content."""
        settings = {"file": str(self.path), "profile": self.file_profile, "temporary": self.temporary(), "applied": self.applied, "error": self.error, "pending": self.pending,
                    "waiting": {"keys": self.waiting[0], "why": self.waiting[1]} if self.waiting else None,
                    "env": env_fixed(self.h["resolved"]()), "shadowed": self.shadowed}
        return {"pid": os.getpid(), **self.h["status"](), "settings": settings}

    def write_state(self, force=False, state=None):
        body = self.state()
        if state:
            body["state"] = state
        text = json.dumps(body, sort_keys=True)
        now = time.monotonic()
        if not force and text == self.written[0] and now - self.written[1] < HEARTBEAT_S:
            return
        self.written = (text, now)
        f = state_dir(self.path) / "qjet.state.json"
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(body, updated=time.time()), indent=1), encoding="utf-8")
            os.replace(tmp, f)
        except OSError:
            pass  # (a read-only folder: the state is still at GET /admin/config)
