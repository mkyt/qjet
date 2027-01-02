"""The configurator: a page to set QJet up and change its settings (frontend/ui/configurator/), served by this
small HTTP server on 127.0.0.1, apart from the inference server, so that it works while that one is stopped, failed or
not set up yet. It writes only the settings files (qjet.toml and profiles/, through config.py) and downloads weights
(scripts/download_weights.py); the server applies what the files say.

    python frontend/configurator.py [--config PATH] [--port 0] [--open]

It prints {"url": ...} on its first line: the page with a token after '#', which the page sends with every request
(X-QJet-Token); a request without it, or from another origin, gets 403. --open opens the page in the browser (the tray
app opens it in an app window instead). With --port 0 (the default) the port is a free one.

The page asks (all JSON; GET without a body, POST with one):
  GET  /api/state            the settings file, first run or not, the hardware, the server's state
  GET  /api/folders          folders that may hold weights, with the models in each (?path=... adds one)
  POST /api/pick_folder      {folder}: the system's dialog to choose a folder, opened at this one (pick_folder.py;
                             /api/state's pick_folder: whether there is one): {path}, null when cancelled
  GET  /api/models?folder=   the models (catalog), the presets, and the checkpoints in that folder
  GET  /api/settings?profile=   a preset's settings with where each comes from (env: those an environment variable
                             fixes, this program's or the running server's), and the rows to show them
  POST /api/plan             {profile, values, folder}: the estimates (frontend/plan.py) for these settings
  POST /api/want             {profile, values, change: {name, value}}: what you want of these settings, its choices
                             with why some cannot be taken, and the settings a changed choice changes (plan.py)
  POST /api/files            {profile, values, folder}: the files these settings need and what is missing
  POST /api/check            {weights, folder, all_quants}: whether a checkpoint runs, from its headers only (nothing
                             downloaded): download_weights.py --check
  POST /api/check_extra      {key, name, family, folder}: the same for a LoRA adapter (key model.lora) , an n-gram
                             table (model.ple_table) or a DFlash 2 drafter (model.draft_model), and the others in its repository
  GET  /api/search?base=&q=&kind=  derivatives of a model on Hugging Face (only when the page asks); kind lora, table or
                             draft: its adapters, n-gram tables or DFlash 2 drafters
  POST /api/download         {profile, values, folder, version}: start downloading what these settings need (version
                             {key, name, commit}: the version a name of theirs stands for from then on)
  POST /api/versions         {items: [{key, name}], folder}: the versions (commits) of these names in the folder
  POST /api/newer            {key, name, profile, values, folder}: the same, and whether Hugging Face has a newer one
  GET  /api/downloads        the downloads and their progress; POST /api/download/stop {id}
  POST /api/rename           {profile, name}: another name for a preset of the user's
  POST /api/save             {profile, values, server, save_as, base}: write the settings (base: the files' hash as
                             read, so a change made meanwhile by hand is not overwritten)
  POST /api/try              a few short requests to the running server: output split, tok/s, the draft's acceptance
  POST /api/port             {host, port}: whether the port is free
  GET  /api/addresses        the addresses this PC can listen on
  POST /api/key              a new API key
"""

import argparse
import contextlib
import functools
import http.server
import json
import os
import pathlib
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "frontend"), str(ROOT)]

import catalog  # noqa: E402
import config  # noqa: E402
import models  # noqa: E402
import pc_ram  # noqa: E402
import pick_folder as picker  # noqa: E402
import plan as planner  # noqa: E402  (what you want → settings: plain functions, nothing of the engine imported)
from qjet import checkpoints, downloads, paths  # noqa: E402

UI_DIR = ROOT / "frontend/ui/configurator"  # (the page: index.html, ES modules, style.css, vendor/)
UI_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
HF = "https://huggingface.co"
# The settings plan.py takes as its start settings (launch.Launch.KEYS), by schema key.
PLAN_KEYS = {"model.weights": "weights", "engine.kv_dtype": "kv_dtype", "model.spec": "spec", "model.vision": "vision",
             "engine.max_seqs": "max_seqs", "engine.max_tokens": "max_tokens", "engine.vram_budget_gib": "vram_budget_gib",
             "engine.act_a4x2": "act_a4x2"}
HUB_LOCK = threading.Lock()  # (paths.HF_HUB is a module global: one folder at a time)


# ------------------------------------------------------------ the machine


def hardware():
    """The GPU (name, total and free VRAM), the host RAM (total, available) and the CPU count."""
    ram_total, ram_available = pc_ram.host_memory()
    out = {"gpu": None, "vram_total": None, "vram_free": None, "ram_total": ram_total, "ram_available": ram_available,
           "platform": pc_ram.platform()}
    try:
        from stats import Nvml

        nv = Nvml()
        g = nv.sample()
        out.update(gpu=nv.name, vram_total=g.get("total"),
                   vram_free=(g["total"] - g["used"]) if g.get("used") is not None else None)
    except (OSError, ImportError, AttributeError):
        pass
    return out


def addresses():
    """[(address, what)] this PC can listen on: 127.0.0.1, 0.0.0.0 and its own IPv4 addresses."""
    out = [("127.0.0.1", "this PC only"), ("0.0.0.0", "all network adapters")]
    seen = {a for a, _ in out}
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            a = info[4][0]
            if a not in seen and not a.startswith("127."):
                seen.add(a)
                out.append((a, "this PC's address"))
    except OSError:
        pass
    return out


def port_state(host, port):
    """"free", "qjet" (a QJet server answers there) or "in use"."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
            if r.status in (200, 503):
                return "qjet"
    except Exception:  # noqa: BLE001  (nothing there, or another program)
        pass
    with socket.socket() as s:
        try:
            s.bind(("0.0.0.0" if host == "0.0.0.0" else host, port))
            return "free"
        except OSError:
            return "in use"


# ------------------------------------------------------------ folders of weights


@contextlib.contextmanager
def hub(folder):
    """paths.HF_HUB set to folder/hub while in the block (one thread at a time)."""
    with HUB_LOCK:
        saved = paths.HF_HUB
        paths.HF_HUB = pathlib.Path(folder) / "hub"
        try:
            yield paths.HF_HUB
        finally:
            paths.HF_HUB = saved


def scan(folder):
    """What a folder holds: {path, exists, free, models: [{family, weights, label, known}], links: [repo]}: the
    known checkpoints downloaded there and the other checkpoints of the models (downloads.downloaded_repos)."""
    folder = pathlib.Path(folder)
    out = {"path": str(folder), "exists": (folder / "hub").is_dir(), "free": None, "models": [], "links": []}
    place = folder
    while not place.exists() and place != place.parent:
        place = place.parent
    try:
        out["free"] = shutil.disk_usage(place).free
    except OSError:
        pass
    if not out["exists"]:
        return out
    known = catalog.known_checkpoints()
    with hub(folder):
        for weights, (fam, c) in known.items():
            if downloads.is_downloaded(weights):
                out["models"].append({"family": fam, "weights": weights, "label": c["label"], "known": True})
        try:
            others = downloads.downloaded_repos()
        except OSError:
            others = {}
        for weights in others:
            if weights in known or any(m["weights"] == weights for m in out["models"]):
                continue
            out["models"].append({"family": paths.model_type(weights), "weights": weights, "known": False,
                                  "label": re.sub(r"@([0-9a-f]{7})[0-9a-f]{33}", r"@\1", weights)})
        try:
            out["links"] = downloads.unreadable_repos()
        except OSError:
            pass
    return out


PICKING = threading.Lock()  # (one dialog at a time)


def pick_folder(start):
    """{path} of the folder chosen in the system's dialog (None: cancelled), or {error}."""
    if not PICKING.acquire(blocking=False):
        return {"error": "the dialog to choose a folder is open already"}
    try:
        lines, code, err = run_json([str(ROOT / "frontend/pick_folder.py"), *([start] if start else [])], dict(os.environ), timeout=None)
    finally:
        PICKING.release()
    return lines[-1] if lines else {"error": err or f"pick_folder.py exited with code {code}"}


def home_of(folder):
    """The folder that holds hub/, when its hub/ itself was named."""
    p = pathlib.Path(folder)
    return str(p.parent) if p.name == "hub" and any(p.glob("models--*")) else folder


def candidate_folders(cfg):
    """Folders that may hold weights: the one the settings use, the package's, the Hugging Face default, HF_HOME, and
    on Windows a few usual places on each drive."""
    out = []

    def add(p):
        if p and str(p) not in out:
            out.append(str(p))

    try:
        add(cfg.resolve().values.get("server.hf_home"))
    except config.ConfigError:
        pass
    add(config.user_path().parent / "huggingface" if config.PACKAGE_FILE.is_file() else None)
    add(os.environ.get("HF_HOME"))
    add(pathlib.Path.home() / ".cache" / "huggingface")
    if os.name == "nt":
        for letter in "CDEFGHIJ":
            for sub in ("huggingface", "hf", "models\\huggingface", "ai\\huggingface"):
                p = pathlib.Path(f"{letter}:\\{sub}")
                if (p / "hub").is_dir():
                    add(p)
    return out


KINDS = {"model.weights": "weights", "model.lora": "lora", "model.ple_table": "table", "model.draft_model": "draft"}  # paths.name_parts' kinds


def same_version(a, b):
    """Whether two names of checkpoints stand for the same files on this system (one names the commit the other is at)."""
    try:
        a, b = paths.name_parts(a), paths.name_parts(b)
        return bool(a and b) and (a[0], a[2]) == (b[0], b[2]) and paths.commit_of(*a) == paths.commit_of(*b)
    except (OSError, ValueError):
        return False


def versions_here(items, folder):
    """The versions on this system of the names a preset uses, items [{key, name}]: [{key, name, kind, ...paths.local_versions,
    tested: the commit QJet's figures for this checkpoint were measured with}], without the paths among them."""
    known, out = catalog.known_checkpoints(), []
    with hub(folder):
        for x in items:
            kind = KINDS[x["key"]]
            try:
                v = downloads.local_versions(x["name"], kind)
            except (OSError, ValueError):
                continue
            if v:
                plain = f"{v['repo']}:{v['tag']}" if v["tag"] else v["repo"]
                out.append({"key": x["key"], "name": x["name"], "kind": kind, **v,
                            "tested": known.get(plain, (None, {}))[1].get("tested") if kind == "weights" else None})
    return {"versions": out}


def newer_version(cfg_path, key, name, profile, values, folder):
    """download_weights.py --versions: the same with whether the repository has a newer version of these files (versions()
    there)."""
    lines, code, err = run_json([str(ROOT / "scripts/download_weights.py"), "--json", "--versions", KINDS[key], name],
                                settings_env(cfg_path, profile, values, folder))
    found = [x for x in lines if x.get("event") == "versions"]
    if found:
        return {k: v for k, v in found[-1].items() if k not in ("event", "text")}
    return {"name": name, "error": next((x["text"] for x in lines if x.get("event") == "error"), err or f"exit code {code}")}


def remove_checkpoint(cfg, weights, folder, dry=True, kind="weights"):
    """Deleting a checkpoint, or one version of it (ORG/NAME@COMMIT...), from a folder (downloads.removal): {repo, paths, bytes,
    whole, presets} with the presets that use it, or {error}. The chosen preset's checkpoint in the folder the server uses
    is refused: the server may have it open, and would not start again without it. kind: paths.name_parts'."""
    folder = pathlib.Path(folder)
    presets = [p["name"] for p in cfg.profiles() if p.get("weights") == weights]
    try:
        r = cfg.resolve()
        used = pathlib.Path(r.values["server.hf_home"] or paths.HF_HUB.parent)
        with hub(folder):
            same = weights == r.values["model.weights"] or same_version(weights, r.values["model.weights"])
        if kind == "weights" and same and used.resolve() == folder.resolve():
            return {"error": f"{weights} is what the preset in use ({r.profile}) runs; "
                             "choose another preset in Settings first", "presets": presets}
    except (config.ConfigError, OSError):
        pass
    with hub(folder):
        try:
            table = paths.release_table() if (paths.HF_HUB / f"models--{checkpoints.QWEN4_NVFP4[0].replace('/', '--')}").is_dir() else None
        except (OSError, ValueError):
            table = None
        try:
            out = (downloads.removal if dry else downloads.remove)(weights, kind)
        except (OSError, ValueError) as e:
            return {"error": str(e), "presets": presets}
        if weights == "nvidia" and (paths.HF_HUB / f"models--{checkpoints.QUASAR[0].replace('/', '--')}").is_dir():
            out["note"] = "QUASAR reads its output layer from this checkpoint"
        if table and out["repo"] == checkpoints.QWEN4[0] and {str(table), *map(str, table.parents)} & set(out["paths"]):
            out["note"] = f"{checkpoints.QWEN4_NVFP4[0]} reads its n-gram table from this checkpoint"
    return dict(out, presets=presets)


# ------------------------------------------------------------ settings → environment, plans, files


def settings_env(cfg_path, profile, values, folder):
    """The environment that starts plan.py or download_weights.py with a preset and changed values: QJET_PROFILE and a
    variable per changed value (the environment wins over the preset), HF_HOME the folder."""
    env = dict(os.environ)
    env["QJET_CONFIG"] = str(cfg_path)
    if profile:
        env["QJET_PROFILE"] = profile
    for key, value in (values or {}).items():
        s = config.BY_KEY.get(key)
        if s is None or not s.env or config.is_global(s):
            continue
        if value is None or value == "":
            env.pop(s.env, None)
        else:
            env[s.env] = s.to_env(s.check(value, key))
    if folder:
        env["HF_HOME"] = str(folder)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_json(args, env, timeout=120):
    """Runs a script of the package; its stdout's JSON lines."""
    p = subprocess.run([sys.executable, *args], env=env, capture_output=True, text=True, encoding="utf-8",
                       timeout=timeout, cwd=str(ROOT))
    lines = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                lines.append(json.loads(line))
            except ValueError:
                pass
    return lines, p.returncode, p.stderr.strip()[-2000:]


def engine_loaded(port):
    """Whether a QJet server on this port has its engine loaded (or loading)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
            return json.loads(r.read()).get("status") == "ok"
    except urllib.error.HTTPError as e:
        try:
            return e.code == 503 and json.loads(e.read()).get("status") != "stopped"
        except (ValueError, AttributeError):
            return False
    except Exception:  # noqa: BLE001  (nothing there, or another program)
        return False


def plan(cfg_path, profile, values, folder, device=None):
    """plan.py's answer for these settings: the choices and the context each leaves. device: (free, total) bytes to
    plan for instead of the VRAM that is free now."""
    request = {"settings": {PLAN_KEYS[k]: v for k, v in (values or {}).items() if k in PLAN_KEYS and v is not None}}
    if device:
        request["device"] = device
    env = settings_env(cfg_path, profile, {k: v for k, v in (values or {}).items() if k not in PLAN_KEYS}, folder)
    env["QJET_PLAN_REQUEST"] = json.dumps(request)
    lines, code, err = run_json([str(ROOT / "frontend/plan.py")], env)
    if not lines:
        return {"error": err or f"plan.py exited with code {code}"}
    return lines[-1]


def files(cfg_path, profile, values, folder, weights=None):
    """What download_weights.py would download for these settings (a dry run: the repositories' file lists and the
    checks of their headers): {repos: [...], bytes, ready, free} or {error}; ready: the files whose bytes are in the
    folder already, which the same script puts in place (a link, a download that was stopped before its last check)."""
    env = settings_env(cfg_path, profile, values, folder)
    args = [str(ROOT / "scripts/download_weights.py"), "--dry-run", "--json"]
    if weights:
        args += ["--weights", weights]
    lines, code, err = run_json(args, env, timeout=300)
    out = {"repos": [x for x in lines if x["event"] == "repo"], "checks": [x for x in lines if x["event"] == "check"],
           "notes": [x["text"] for x in lines if x["event"] in ("note", "offline")]}
    errors = [x["text"] for x in lines if x["event"] == "error"]
    planned = [x for x in lines if x["event"] == "plan"]
    if errors or code:
        out["error"] = errors[-1] if errors else (err or f"exit code {code}")
    if planned:
        out.update(bytes=planned[-1]["bytes"], ready=planned[-1]["ready"], free=planned[-1]["free"])
    return out


def check(cfg_path, weights, folder, all_quants=False):
    """download_weights.py --check: whether the server runs a checkpoint, from its headers (compat() there: the model,
    the format, the size and what is not here yet, a GGUF repository's quantizations, the tokenizer and the chat
    template compared with the model's), or {error}. Answers are kept for the configurator's run (by folder)."""
    key = (str(folder), weights, all_quants)
    if key in CHECKS:
        return CHECKS[key]
    env = settings_env(cfg_path, None, {}, folder)
    args = [str(ROOT / "scripts/download_weights.py"), "--check", "--json", "--weights", weights]
    lines, code, err = run_json(args + (["--all-quants"] if all_quants else []), env, timeout=600)
    found = [x for x in lines if x.get("event") == "compat"]
    if not found:
        errors = [x["text"] for x in lines if x.get("event") == "error"]
        return {"weights": weights, "error": errors[-1] if errors else (err or f"exit code {code}")}
    out = {k: v for k, v in found[-1].items() if k not in ("event", "text")}
    if not out.get("ok") and out.get("why"):
        out["error"] = out["why"]  # (the page's "not supported")
    if not out.get("offline"):
        CHECKS[key] = out
    return out


CHECKS = {}


def check_extra(cfg_path, key, name, family, folder):
    """download_weights.py --check-lora / --check-table / --check-draft: whether the engine takes an adapter of model.lora, a table of
    model.ple_table or a drafter of model.draft_model, and what the repository holds (extra_compat() there), or {error}."""
    option = {"model.lora": "--check-lora", "model.ple_table": "--check-table", "model.draft_model": "--check-draft"}[key]
    known = (str(folder), key, name, family)
    if known in CHECKS:
        return CHECKS[known]
    args = [str(ROOT / "scripts/download_weights.py"), option, name, "--json"] + (["--family", family] if family else [])
    lines, code, err = run_json(args, settings_env(cfg_path, None, {}, folder), timeout=300)
    found = [x for x in lines if x.get("event") == "extra"]
    if not found:
        errors = [x["text"] for x in lines if x.get("event") == "error"]
        return {"name": name, "error": errors[-1] if errors else (err or f"exit code {code}")}
    out = {k: v for k, v in found[-1].items() if k not in ("event", "text")}
    if out.get("repo") and (out.get("choices") or out.get("commit")) and not out.get("offline"):  # (a path's files may change)
        CHECKS[known] = out
    return out


# ------------------------------------------------------------ a short try of the running server

TRY_PROMPTS = (  # (name, prompt, thinking, max_tokens)
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.", False, 256),
    ("prose", "Explain in four sentences why the sky is blue.", False, 200),
    ("reasoning", "What is 17 times 23? Answer with the number.", True, 600),
)
# (control tokens that no answer has: the marks each model's parser takes out, and Qwen's others)
LEFTOVER_MARKS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "<think>", *dict.fromkeys(t for m in models.ALL for t in m.marks))
LOW_ACCEPTANCE = 1.5  # tokens a step below which the draft model costs more than it saves (spec = none)


def try_server(port, key=None, timeout=180):
    """A few short requests to the running server (what it serves now): whether the output is split into reasoning
    and answer with no control tokens left in it, the decode speed, and the draft model's acceptance length (tokens a
    step, from the responses' timings: predicted_n / (predicted_n - draft_n_accepted)); below LOW_ACCEPTANCE it says
    to try spec = none. {model, results: [...], acceptance, tok_s, advice: [...]} or {error}."""
    base = f"http://127.0.0.1:{port}"
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}

    def call(path, body=None):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    try:
        card = call("/v1/models")["data"][0]
        model = card["id"]
    except Exception as e:  # noqa: BLE001  (not running, another program, a key)
        return {"error": f"no QJet server answers on port {port} ({e})"}
    results, predicted, accepted, seconds = [], 0, 0, 0.0
    for name, prompt, thinking, max_tokens in TRY_PROMPTS:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": thinking}}
        try:
            r = call("/v1/chat/completions", body)
        except Exception as e:  # noqa: BLE001
            results.append({"name": name, "error": str(e)})
            continue
        choice = r["choices"][0]
        msg = choice.get("message") or {}
        content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
        t = r.get("timings") or {}
        n, ms, acc = t.get("predicted_n") or 0, t.get("predicted_ms") or 0, t.get("draft_n_accepted")
        problems = [f"{m} left in the answer" for m in LEFTOVER_MARKS if m in content]
        if not content.strip() and choice.get("finish_reason") != "length":
            problems.append("no answer")
        if thinking and not reasoning and "</think>" not in content:
            problems.append("no reasoning apart from the answer")
        results.append({"name": name, "tokens": n, "tok_s": n * 1000 / ms if ms else None,
                        "acceptance": n / (n - acc) if acc is not None and n > acc else None,
                        "finish": choice.get("finish_reason"), "reasoning": len(reasoning), "answer": content[:200],
                        "problems": problems})
        if ms:
            predicted, seconds = predicted + n, seconds + ms / 1000
        if acc is not None:
            accepted += acc
    out = {"model": model, "results": results, "tok_s": predicted / seconds if seconds else None,
           "acceptance": predicted / (predicted - accepted) if accepted and predicted > accepted else None, "advice": []}
    if any(r.get("problems") for r in results):
        out["advice"].append("The output is not split as expected: the chat template or the tokenizer may not be the "
                             "model's (Check the checkpoint).")
    if out["acceptance"] is not None and out["acceptance"] < LOW_ACCEPTANCE:
        out["advice"].append(f"Speculative decoding gets {out['acceptance']:.2f} tokens a step: it costs more than it saves "
                             "with these weights. Try Speculative decoding: none.")
    return out


# ------------------------------------------------------------ downloads


class Downloads:
    """Downloads running in the background (download_weights.py --json), one per set of settings and one at a time in a
    folder: two would write the same file when they share one (a draft model). The next waits, then takes what is there."""

    def __init__(self):
        self.jobs, self.lock = {}, threading.Lock()
        self.folders = {}  # folder: the lock of the download that writes there

    def start(self, label, env, args=()):
        what = (dict(env), list(args))
        with self.lock:
            for job in self.jobs.values():  # (the same settings: not only the same label, whose settings may have changed)
                if job["state"] == "running" and not job.get("stop") and job["what"] == what:
                    return job["id"]
            jid = secrets.token_hex(4)
            job = {"id": jid, "label": label, "state": "running", "done": 0, "total": None, "rate": None, "eta": None,
                   "message": "starting", "started": time.time(), "folder": env.get("HF_HOME"), "proc": None, "what": what}
            self.jobs[jid] = job
            folder = self.folders.setdefault(env.get("HF_HOME"), threading.Lock())
        threading.Thread(target=self.run, args=(job, folder), daemon=True).start()
        return jid

    def run(self, job, folder):
        while not folder.acquire(timeout=0.2):
            with self.lock:
                if job.get("stop"):
                    job["state"] = "stopped"
                    return
                job["message"] = "waiting for the other download in this folder"
        try:
            env, args = job["what"]
            with self.lock:
                if job.get("stop"):
                    job["state"] = "stopped"
                    return
                job["message"] = "starting"
                job["proc"] = subprocess.Popen([sys.executable, str(ROOT / "scripts/download_weights.py"), "--json", *args],
                                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                               encoding="utf-8", errors="replace", cwd=str(ROOT),
                                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.read(job)
        except OSError as e:
            with self.lock:
                job.update(state="failed", message=str(e))
        finally:
            folder.release()

    def read(self, job):
        other = ""  # (the last line that is no event: the error of a script that broke off)
        for line in job["proc"].stdout:
            line = line.strip()
            try:
                ev = json.loads(line) if line.startswith("{") else None
            except ValueError:
                ev = None
            if ev is None:
                other = line or other
                continue
            with self.lock:
                kind = ev.get("event")
                if kind == "start":
                    job["total"] = ev["bytes"]
                elif kind == "progress":
                    job.update(done=ev["done"], total=ev["total"], rate=ev["rate"])
                    job["eta"] = (ev["total"] - ev["done"]) / ev["rate"] if ev["rate"] else None
                elif kind == "done":
                    job.update(state="done", done=job["total"] or 0)
                elif kind == "error":
                    job["state"] = "failed"
                job["message"] = ev.get("text", "")
        code = job["proc"].wait()
        with self.lock:
            if job["state"] == "running":
                job["state"] = "stopped" if job.get("stop") else ("done" if code == 0 else "failed")
                if job["state"] == "failed":
                    job["message"] = other or f"exit code {code}"

    def stop(self, jid):
        with self.lock:
            job = self.jobs.get(jid)
            if job and job["state"] == "running":
                job["stop"] = True
                if job["proc"]:
                    job["proc"].terminate()

    def list(self):
        with self.lock:
            return [{k: v for k, v in j.items() if k not in ("proc", "what")} for j in self.jobs.values()]


# ------------------------------------------------------------ writing the settings


# (the settings are written by config.write_settings)
files_hash, effect, save = config.files_hash, config.effect, config.write_settings


# ------------------------------------------------------------ the HTTP server


def ui_file(path):
    """The page's file at a URL path ("/" is index.html), or None: only files of UI_TYPES inside UI_DIR."""
    name = urllib.parse.unquote(path).lstrip("/") or "index.html"
    try:
        f = (UI_DIR / name).resolve(strict=True)
    except OSError:
        return None
    if not f.is_relative_to(UI_DIR.resolve()) or not f.is_file() or f.suffix not in UI_TYPES:
        return None
    return f


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "qjet-configurator"
    app = None  # the App

    def log_message(self, fmt, *args):  # (quiet)
        pass

    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        try:
            self.end_headers()
            self.wfile.write(data)
        except ConnectionError:  # (the page was closed or reloaded meanwhile)
            self.close_connection = True

    def allowed(self):
        """The token, and no other site's page (a browser sends Origin with a POST; it must be this server's)."""
        if not secrets.compare_digest(self.headers.get("X-QJet-Token", ""), self.app.token):
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{self.headers.get('Host', '')}"

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if not url.path.startswith("/api/"):
            page = ui_file(url.path)
            if page is None:
                return self.reply(404, {"error": "not found"})
            return self.reply(200, page.read_bytes(), UI_TYPES[page.suffix])
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        q = dict(urllib.parse.parse_qsl(url.query))
        try:
            self.reply(200, self.app.get(url.path, q))
        except config.ConfigError as e:
            self.reply(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001  (the page shows it)
            self.reply(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            self.reply(200, self.app.post(url.path, body))
        except config.ConfigError as e:
            self.reply(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            self.reply(500, {"error": f"{type(e).__name__}: {e}"})


class App:
    def __init__(self, cfg_path):
        self.path = pathlib.Path(cfg_path)
        self.token = secrets.token_urlsafe(24)
        self.downloads = Downloads()

    @functools.cached_property
    def hw(self):
        return hardware()

    def config(self):
        return config.Config(path=self.path)

    def want(self, profile, changes, change=None):
        """What you want of a preset with changes (plan.want_options: the choices, and why some cannot be taken), and
        with change {name, value} the settings that choice changes ("changes")."""
        r = self.config().resolve(profile or None)
        model = catalog.models().get(r.family)
        if model is None:
            return {"error": f"no model file for {r.family}"}
        values = dict(r.values)
        for key, v in changes.items():
            s = config.BY_KEY.get(key)
            values[key] = v if v is not None or s is None else s.default_for(r.family)
        out = {}
        if change:
            out["changes"] = planner.want_change(model, values, change["name"], change["value"])
            values.update({k: (v if v is not None else config.BY_KEY[k].default_for(r.family)) for k, v in out["changes"].items()})
        return {**out, **planner.want_options(model, values, self.hw)}

    def fit(self, cfg, model, weights):
        """Whether a checkpoint of a model with split experts runs on this PC with the model's shipped preset:
        {ok, why, hint, need, ram (GiB of experts in host RAM), tok_s}, or None (another model, or an unknown GPU)."""
        if not model.get("split"):
            return None
        try:
            values = dict(cfg.resolve(model["default_profile"]).values, **{"model.weights": weights})
        except config.ConfigError:
            return None
        p = planner.split_fit(model, values, self.hw["vram_total"], self.hw["ram_total"])
        if p is None:
            return None
        if p.get("error"):
            return {"ok": False, "why": p["error"], "hint": None}
        return {"ok": p["fits"], "why": p["ram"]["why"], "hint": p["ram"]["hint"], "need": p["ram"]["need"],
                "ram": p["experts"]["ram"], "tok_s": p["tok_s"]}

    def server_state(self):
        """The server's state file (reconcile.py), when the server wrote it lately; else None."""
        import reconcile

        f = reconcile.state_dir(self.path) / "qjet.state.json"
        try:
            st = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return st if time.time() - float(st.get("updated") or 0) < 3 * reconcile.HEARTBEAT_S else None

    def temporary(self):
        """What the running server has and the files do not (Reconciler.temporary)."""
        return ((self.server_state() or {}).get("settings") or {}).get("temporary") or []

    def env_fixed(self, resolved):
        """({key: {env, value, where}}, notes) of the settings an environment variable fixes: this program's (the
        resolve's sources) and the running server's (its state file: under Docker or another shell its environment
        differs). A change of one in the files does nothing while the variable is set; the notes say which file
        values the variables win over."""
        out = {k: {"env": config.BY_KEY[k].env, "value": config.masked(k, resolved.values.get(k)), "where": "here"}
               for k, src in resolved.sources.items() if src == "environment" and k in config.BY_KEY}
        notes = list(resolved.notes)
        st = self.server_state()
        for e in ((st or {}).get("settings") or {}).get("env") or ():
            if e.get("key") in config.BY_KEY:
                out[e["key"]] = {"env": e["env"], "value": e["value"], "where": "server"}
        for line in ((st or {}).get("settings") or {}).get("shadowed") or ():
            if line not in notes:
                notes.append(f"the server's {line}")
        return out, notes

    def get(self, route, q):
        if route == "/api/state":
            first = not self.path.exists()
            state = {"config": str(self.path), "first_run": first, "package": config.PACKAGE_FILE.is_file(),
                     "hardware": self.hw, "error": None, "server": None, "pick_folder": picker.available()}
            try:
                cfg = self.config()
                r = cfg.resolve()
                port = r.values["server.port"]
                state["server"] = {"port": port, "host": r.values["server.host"] or "127.0.0.1",
                                   "state": port_state("127.0.0.1", port), "profile": r.profile,
                                   "hf_home": r.values["server.hf_home"] or str(paths.HF_HUB.parent),
                                   "api_key": bool(r.values.get("server.api_key"))}
            except config.ConfigError as e:
                state["error"] = str(e)
            state["temporary"] = self.temporary()
            return state
        if route == "/api/folders":
            try:
                cfg = self.config()
            except config.ConfigError:
                cfg = config.Config(environ={}, path=self.path.with_name("missing.toml"))
            folders = candidate_folders(cfg)
            if q.get("path"):
                folders.insert(0, home_of(q["path"]))
            return {"folders": [scan(f) for f in folders]}
        if route == "/api/models":
            folder = q.get("folder")
            have = {m["weights"]: m for m in scan(folder)["models"]} if folder else {}
            cfg = self.config()
            out = []
            for fam, m in catalog.models().items():
                m = dict(m)
                m["checkpoints"] = [dict(c, present=c["weights"] in have, fit=self.fit(cfg, m, c["weights"])) for c in m.get("checkpoints", [])]
                m["others"] = [x for x in have.values() if x["family"] == fam and not x["known"]]
                out.append(m)
            profiles = cfg.profiles()
            return {"models": out, "profiles": profiles, "chosen": cfg.profile_name()}
        if route == "/api/settings":
            cfg = self.config()
            r = cfg.resolve(q.get("profile") or None)
            profile = r.profile
            values = {k: v for k, v in r.values.items() if k != "server.api_key"}
            values["server.api_key"] = "set" if r.values.get("server.api_key") else None
            env, notes = self.env_fixed(r)
            return {"profile": profile, "family": r.family, "values": values, "sources": r.sources, "notes": notes, "env": env,
                    "shipped": profile in cfg.shipped,
                    "rows": catalog.schema_json(r.family), "hash": files_hash(self.path, profile)}
        if route == "/api/hash":  # (the page asks every few seconds: a change by another page or an editor)
            every = sorted(config.user_profile_dir(self.path).glob("*.toml"))
            return {"hash": files_hash(self.path, q.get("profile") or None), "temporary": self.temporary(),
                    "all": files_hash(self.path, None) + "".join(f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size}" for p in every)}
        if route == "/api/downloads":
            return {"downloads": self.downloads.list()}
        if route == "/api/addresses":
            return {"addresses": [{"address": a, "what": w} for a, w in addresses()]}
        if route == "/api/search":
            return search(q.get("base", ""), q.get("q", ""), q.get("kind"))
        raise config.ConfigError(f"no such request: GET {route}")

    def post(self, route, b):
        if route == "/api/plan":
            total, device = self.hw["vram_total"], None
            # (a loaded server holds the VRAM that these settings would have: planned as on an idle GPU)
            if total and engine_loaded(self.config().resolve().values["server.port"]):
                device = [int(total - planner.CONTEXT_VRAM), total]
            return plan(self.path, b.get("profile"), b.get("values"), b.get("folder"), device)
        if route == "/api/want":
            return self.want(b.get("profile"), b.get("values") or {}, b.get("change"))
        if route == "/api/files":
            return files(self.path, b.get("profile"), b.get("values"), b.get("folder"))
        if route == "/api/check":
            weights = b.get("weights", "").strip()
            for prefix in (HF + "/", "hf.co/", "huggingface.co/"):
                weights = weights.removeprefix(prefix)
            return check(self.path, weights.strip("/"), b.get("folder"), bool(b.get("all_quants")))
        if route == "/api/check_extra":
            if KINDS.get(b.get("key"), "weights") == "weights":
                raise config.ConfigError(f"no check for {b.get('key')}")
            return check_extra(self.path, b["key"], (b.get("name") or "").strip(), b.get("family"), b.get("folder"))
        if route == "/api/download":
            env = settings_env(self.path, b.get("profile"), b.get("values"), b.get("folder"))
            args = ["--weights", b["weights"]] if b.get("weights") else []
            if v := b.get("version"):  # (another version of one of the names: used once its files are here)
                args += ["--version", KINDS[v["key"]], v["name"], v["commit"]]
            return {"id": self.downloads.start(b.get("label") or b.get("profile") or "weights", env, args)}
        if route == "/api/versions":
            return versions_here(b.get("items") or [], b.get("folder") or paths.HF_HUB.parent)
        if route == "/api/newer":
            return newer_version(self.path, b["key"], b["name"], b.get("profile"), b.get("values"), b.get("folder"))
        if route == "/api/download/stop":
            self.downloads.stop(b.get("id"))
            return {"ok": True}
        if route == "/api/remove":
            return remove_checkpoint(self.config(), b.get("weights") or "", b.get("folder") or paths.HF_HUB.parent,
                                     dry=b.get("dry", True) is not False, kind=KINDS[b.get("key") or "model.weights"])
        if route == "/api/rename":
            fixed = self.env_fixed(self.config().resolve())[0].get("profile")  # (the running server's environment too)
            if fixed and fixed["value"] == b.get("profile"):
                raise config.ConfigError(f"QJET_PROFILE={fixed['value']} of the environment chooses this preset: change it there first")
            config.rename_profile(self.path, b.get("profile") or "", b.get("name") or "")
            return {"profile": b["name"]}
        if route == "/api/save":
            return save(self.path, b)
        if route == "/api/try":
            r = self.config().resolve()
            return try_server(r.values["server.port"], r.values.get("server.api_key"))
        if route == "/api/pick_folder":
            return pick_folder(b.get("folder"))
        if route == "/api/port":
            port = int(b.get("port") or 0)
            if not 1 <= port <= 65535:
                return {"state": "invalid"}
            return {"state": port_state(b.get("host") or "127.0.0.1", port)}
        if route == "/api/key":
            return {"key": "qjet-" + secrets.token_urlsafe(21)}
        raise config.ConfigError(f"no such request: POST {route}")


def hub_models(**query):
    """Hugging Face's list of models for a query, the most downloaded first."""
    query = {"sort": "downloads", "limit": "40", **query}
    req = urllib.request.Request(f"{HF}/api/models?{urllib.parse.urlencode(query)}", headers={"User-Agent": "qjet"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


# A repository of n-gram tables, by the names in use (...-PLE-Q8_0-GGUF, ...-ple8, ...-engram).
TABLE_REPO = re.compile(r"(^|[-_.])(ple\d*|engram|n-?gram)([-_.]|$)", re.I)

# A DFlash 2 drafter by its name, and the formats the engines do not read.
DRAFT_REPO, OTHER_FORMAT = re.compile(r"dflash", re.I), re.compile(r"gguf|mlx|exl[23]|npu|awq|gptq|w4a|iq\d|radiance|ninfer|infernix|strata|basalt", re.I)


def search_extras(kind, base, text):
    """LoRA adapters for `base` (kind "lora": its model tree, those that say so in their tags or name), n-gram tables
    ("table": GGUF repositories named so) or DFlash 2 drafters ("draft": safetensors repositories named so) on Hugging Face."""
    more = {"search": text} if text else {}
    if kind == "lora":
        data = [m for b in (base, f"unsloth/{base.split('/')[-1]}")  # (unsloth's trainer names its own copy of the model)
                for m in hub_models(filter=f"base_model:adapter:{b}", **more)
                if {"lora", "peft"} & set(m.get("tags", [])) or "lora" in m.get("id", "").lower()]
    elif kind == "draft":
        name = base.split("/")[-1].removesuffix("-Preview")
        found = [hub_models(filter=f"base_model:{base}", search="dflash", limit="100"), hub_models(search=f"{name} dflash", limit="100")]
        words = text.lower().split() if text else []
        data = [m for ms in found for m in ms if DRAFT_REPO.search(m["id"]) and all(w in m["id"].lower() for w in words)
                and not {"gguf", "mlx"} & set(m.get("tags", [])) and not OTHER_FORMAT.search(m["id"])]
    else:
        data = hub_models(filter=f"base_model:{base}", search=text or "ple")
        if not text:  # (many tables name no base model)
            data = [m for m in data + hub_models(search=f"{base.split('/')[-1]}-PLE") if TABLE_REPO.search(m.get("id", ""))]
        data = [m for m in data if "gguf" in m.get("tags", []) or "gguf" in m["id"].lower()]
    data = sorted({m["id"]: m for m in data}.values(), key=lambda m: -(m.get("downloads") or 0))
    return {"results": [{"id": m["id"], "downloads": m.get("downloads"), "likes": m.get("likes")} for m in data]}


def search(base, text, kind=None):
    """Derivatives of `base` on Hugging Face (its model tree: base_model tags), newest by downloads, with what their tags
    say of the format; with a kind, search_extras(). Nothing is checked here: /api/check reads a result's headers."""
    if not base:
        return {"results": []}
    if kind:
        return search_extras(kind, base, text)
    data = hub_models(filter=f"base_model:{base}", **({"search": text} if text else {}))
    out = []
    for m in data:
        tags = [t.lower() for t in m.get("tags", [])]
        name = m.get("id", "")
        if "draft-model" in tags or "speculative-decoding" in tags:
            continue
        kind = "quantized" if f"base_model:quantized:{base}".lower() in tags else (
            "fine-tune" if f"base_model:finetune:{base}".lower() in tags else "derivative")
        low = name.lower()
        fmt = ("basalt" if "basalt" in low else  # (a pack's name or tags also say what is in it: NVFP4, a GGUF's blocks)
               "gguf" if "gguf" in tags or "gguf" in low else
               "basalt" if "basalt" in tags else
               "nvfp4" if "nvfp4" in low or "fp4" in low or "modelopt" in tags else
               "other" if any(x in low for x in ("awq", "gptq", "exl2", "exl3", "mlx", "ninfer", "strata", "-int4", "-int8", "bnb")) else "safetensors")
        out.append({"id": name, "kind": kind, "format": fmt, "downloads": m.get("downloads"), "likes": m.get("likes")})
    return {"results": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="the settings file (default: QJET_CONFIG, else config/qjet.toml; "
                    "the Windows package: qjet.toml next to the program)")
    ap.add_argument("--port", type=int, default=0, help="the port to listen on (0: a free one)")
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    args = ap.parse_args(argv)
    app = App(args.config or config.user_path())
    Handler.app = app
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{srv.server_address[1]}/#t={app.token}"
    print(json.dumps({"url": url}), flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
