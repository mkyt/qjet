"""API server of the custom engine (Phase 6): OpenAI- and Anthropic-compatible, a drop-in for the vLLM /
SGLang environments (same port, model name, parsers and request options).

Endpoints: POST /v1/chat/completions, /v1/completions, /v1/responses (Codex), /v1/messages,
/v1/messages/count_tokens, /tokenize, /detokenize; GET /v1/models, /health, /metrics; GET / POST
/admin/concurrency (the admission settings, P7-14); GET / POST /admin/engine (stop, start or restart the engine;
its settings: launch.py), POST /admin/engine/plan (what start settings leave for the context); GET /admin/config
(the settings; the server follows their files, reconcile.py), POST /admin/settings (temporary ones of the running server);
GET /ui (live stats in the browser: GPU, VRAM, requests, log;
/ui/stream is its event stream, /ui/state one snapshot as JSON; stats.py); GET /chat (a simple chat page on
/v1/chat/completions). Streaming everywhere (SSE), reasoning (`<think>`, returned as
`reasoning_content` / `reasoning`, or Anthropic thinking blocks), tool calls (qwen3_coder XML, streamed call by
call), images and videos (data URLs or http(s) URLs; VISION=host | fp8 | bf16).

The engine runs in its own process (worker.py, which schedules up to MAX_SEQS requests at once; how many run
is decided while it runs: a target number, room in the KV pool, MIN_SEQ_TPS). If it
dies (a CUDA error), requests in flight fail with 503, /health answers 503 and a new engine is started.
Requests are cancelled when the client disconnects or a stop string matches.

    python frontend/server.py [--port 8000] [--max-tokens 262144] [--kv-dtype nvfp4|fp8k_nvfp4v|fp8|int8|bf16|fp16] [--spec dspine|dflash2|mtp|none]
"""

import argparse
import base64
import ctypes
import gc
import hmac
import json
import math
import multiprocessing as mp
import os
import pathlib
import queue
import select
import signal
import socket
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "engine/python"))
sys.path.insert(0, str(ROOT))

import catalog  # noqa: E402
import config  # noqa: E402
import diskcache  # noqa: E402
import models  # noqa: E402
import reconcile  # noqa: E402
import responses_store  # noqa: E402
import structured  # noqa: E402
import switching  # noqa: E402
import worker  # noqa: E402
from launch import (CONFIG_KEYS, ENGINE_ENV_DEFAULTS, Launch, default_spec_of, env_settings, gguf_check, model_dir,  # noqa: E402,F401
                    model_of, set_engine_env, template_of)
from stats import HUB, request_meta  # noqa: E402
from chat import (MARKS, REASONING_EFFORT, STOP_REASON, AnthropicError,  # noqa: E402,F401
                  OutputParser, _partial_suffix, mark_strings, anthropic_messages, anthropic_template_kwargs,
                  fit_efforts, forced_call, levels_of, new_id, normalize_messages,
                  openai_call, parse_output, parse_tool_calls, responses_messages, responses_template_kwargs,
                  split_reasoning, template_kwargs, thinking_signature, tool_choice_of, tool_schemas)

MODEL_NAME = "qjet"  # the id of the model in use (config.Resolved.model_id)
# The defaults of a request's options: generation_config.json of the checkpoint (sampling), else the profile's
# [request_defaults] (Server.defaults).
DEFAULTS = {s.name: s.default_for("qwen3_5") for s in config.SCHEMA if s.section == "request_defaults"}
SPEC_MARGIN = 16  # a verify block writes up to 16 positions past the committed length (DSpine; DFlash2 8)
KEEPALIVE_S = 10.0
DUMP_DIR = os.environ.get("API_DUMP_DIR")  # debug: write every POST body there
# server.api_key (QJET_API_KEY): every request but /health (and the built-in pages' HTML) must send it; None: no key.
API_KEY = os.environ.get("QJET_API_KEY") or None
OPEN_PATHS = ("/health", "/ui", "/chat")  # (the pages ask for the key and send it as the qjet_key cookie)
UI_PAGE = ROOT / "frontend/ui/index.html"
CHAT_PAGE = ROOT / "frontend/ui/chat.html"  # (the built-in chat page: GET /chat)
GENERATE = ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages")
USE_MODEL = (*GENERATE, "/v1/messages/count_tokens", "/tokenize", "/detokenize")  # (they need the model or its tokenizer)


def release_memory():
    """The start's temporary memory (tokenizer files, the engine's configuration) back to the system: the experts and
    checkpoints of a model may need all the host memory there is. (Linux: glibc keeps it otherwise.)"""
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


def log(msg):
    print(f"[api] {msg}", file=sys.stderr, flush=True)


class ApiError(Exception):
    def __init__(self, code, msg, kind="invalid_request_error", retry_after=None):
        super().__init__(msg)
        self.code, self.kind, self.retry_after = code, kind, retry_after


# ---------------------------------------------------------------- images


def video_part(part):
    """The URL of a content part that is a video (OpenAI-style {"type": "video_url", "video_url": {"url"}}, or
    {"type": "video", "video": url}), else None."""
    if not isinstance(part, dict) or not (part.get("type") in ("video", "video_url") or "video" in part
                                          or "video_url" in part):
        return None
    src = part.get("video_url", part.get("video"))
    return src.get("url") if isinstance(src, dict) else src


def with_video_parts(messages):
    """messages with each video part as {"type": "video", "video": url}, the form the chat template renders as a
    video (it does not know "video_url")."""
    out = []
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list) and any(video_part(p) is not None for p in content):
            m = dict(m, content=[{"type": "video", "video": video_part(p)} if video_part(p) is not None else p
                                 for p in content])
        out.append(m)
    return out


class Images:
    """Image and video inputs (P4-12): data URLs (or http(s) URLs) -> the token ids and, for the engine process,
    the encoded images with their resized size (it decodes only those it has to encode: imageproc.py), and the
    encoded videos with their plan (videoproc.py: each pair of frames is an image to the language model and the
    vision tower, after its time as text)."""

    MAX_BYTES = {"image": 32 << 20, "video": 256 << 20}

    def __init__(self, path, max_pixels, max_tokens=16384, model=models.DEFAULT):
        self.path, self.model = path, model
        self.proc = model.image_processor(path)
        self.max_pixels = max_pixels
        self.max_tokens = max_tokens  # (IMAGE_TOKENS: the engine's embedding rows, reused within a request)
        self._video = None

    @property
    def video(self):
        if self._video is None:
            self._video = self.model.video_processor(self.path)
        return self._video

    @staticmethod
    def collect(messages):
        """The (kind, URL) of the images and videos of the messages, in the order the chat template renders their
        pads."""
        out = []
        for m in messages:
            content = m.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                if (url := video_part(part)) is not None:
                    out.append(("video", url))
                elif "image_url" in part or "image" in part or part.get("type") == "image":
                    src = part.get("image_url", part.get("image"))
                    out.append(("image", src.get("url") if isinstance(src, dict) else src))
        return out

    def load(self, url, kind="image"):
        """(encoded bytes, size): the image's (width, height), or the video's (frames, fps, width, height)."""
        import io

        from PIL import Image

        limit = self.MAX_BYTES[kind]
        if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
            raw = base64.b64decode(url.split(";base64,", 1)[1])
        elif isinstance(url, str) and url.startswith(("http://", "https://")):
            try:
                with urllib.request.urlopen(url, timeout=30 if kind == "image" else 120) as r:
                    raw = r.read(limit + 1)
            except Exception as e:  # noqa: BLE001 - any fetch error is the client's
                raise ApiError(400, f"cannot fetch {kind} {url}: {e}") from e
        else:
            raise ApiError(400, f"{kind}s must be data URLs (data:{kind}/...;base64,...) or http(s) URLs")
        if len(raw) > limit:
            raise ApiError(400, f"{kind} larger than {limit >> 20} MiB")
        try:
            if kind == "video":
                from videoproc import probe

                return raw, probe(raw)
            with Image.open(io.BytesIO(raw)) as img:  # (the header only)
                return raw, img.size
        except Exception as e:  # noqa: BLE001 - any decoder error is the client's
            raise ApiError(400, f"cannot decode {kind}: {e}") from e

    def prepare(self, ids, media, pads, encode, video_options=None):
        """(ids with each image's and video's pad expanded, [(start, gh, gw)] per image and pair of video frames,
        [source per span], [(encoded video, videoproc.Plan) per video]). The source of an image's span is
        ("image", encoded image, resized (width, height), norm) for imageproc.rgb and q27_mm_encode_rgb, of a
        video's pair ("video", video index, pair index, norm). pads: models.Model.pads; encode(text) -> ids (the pairs'
        times). video_options: the request's (videoproc.options_of)."""
        image_pad, video_pad = pads[:2]
        loaded = [(kind, *self.load(u, kind)) for kind, u in media]
        x, k = models.Expansion(pads, self.max_pixels, encode), 0
        for t in ids:
            if t not in (image_pad, video_pad) or k >= len(loaded):
                x.out.append(t)
                continue
            kind, raw, size = loaded[k]
            if (kind == "video") != (t == video_pad):
                raise ApiError(400, "the images and videos do not match the prompt's pads")
            k += 1
            if kind == "image":
                self.model.add_image(x, self.proc, raw, size)
                continue
            try:
                plan = self.video.plan(*size, frame_pixels=self.max_pixels, options=video_options)
            except ValueError as e:
                raise ApiError(400, f"cannot use the video: {e}") from e
            self.model.add_video(x, self.video, raw, plan)
            x.videos.append((raw, plan))
        if k != len(loaded):
            raise ApiError(400, f"{len(loaded)} images and videos for {k} pads in the prompt")
        # (any number of them: the engine's table holds the images near one prefill chunk at a time, worker.py mm_ready)
        if (rows := max((gh * gw for _, gh, gw in x.spans), default=0)) > self.max_tokens:
            raise ApiError(400, f"an image takes {rows} tokens, more than IMAGE_TOKENS ({self.max_tokens}; "
                                "the server's setting)")
        return x.out, x.spans, x.srcs, x.videos


# ---------------------------------------------------------------- the engine process


class EngineClient:
    """Starts the engine process (worker.py) and routes its messages to the requests' queues; starts a new
    one when it dies. The engine holds all the VRAM: control() stops it (the server stays up and answers 503),
    starts it again or restarts it (POST /admin/engine, the stats page). With idle_unload (seconds, 0: off) it also
    stops after that long without a request, and the next request starts it and waits for it."""

    LOAD_WAIT_S = 300  # how long a request waits for the engine it started (idle_unload)
    # How long an engine that stops may write its prefix cache to disk (diskcache.py): on its own, and with the server
    # (compose.yaml's stop_grace_period covers it).
    SAVE_S, SAVE_AT_EXIT_S = 60, 20

    def __init__(self, cfg, autostart=True, idle_unload=0.0):
        self.cfg = cfg
        self.idle_unload = self.idle_unload_at_start = idle_unload
        self.on_demand = None              # after an idle unload: "unloaded", then "loading" until ready (else None)
        self.last_active = time.monotonic()
        self.refused = None                # (time, why) of the last load that found too little memory
        self.lock = threading.Lock()       # handles
        self.send_lock = threading.Lock()  # (a Connection is not thread-safe)
        self.handles = {}
        self.ready = threading.Event()
        self.info = {}
        self.metrics = {}
        self.config = {}                   # the worker's admission settings (worker.Scheduler.settings)
        self.config_seen = threading.Condition()
        self.config_answers = {}           # change number -> the worker's settings after it
        self.config_n = 0
        self.restarts = 0
        self.stopping = False              # the server is shutting down
        self.wanted = autostart            # the engine should run (stopped from the admin API: False)
        self.life = threading.Lock()       # start / stop / restart, one at a time
        self.gen = 0                       # engine generation (a stop or start makes a pending auto-restart stale)
        self.model_gen = 0                 # the server's model (Server.model_gen) the running engine serves
        self.failure = None                # the last engine's error, when it died with one
        self.proc = None
        self.saves = False                 # the engine has a prefix cache on disk to write when it stops
        self.started_with = {}             # admission() the engine process started with
        if autostart:
            self.start()
        elif idle_unload > 0:  # (no VRAM in use until the first request, as after an idle unload)
            self.on_demand = "unloaded"
            HUB.engine_state_set("stopped", "engine not loaded (the first request loads it)")
        else:
            HUB.engine_state_set("stopped", "engine not started (ENGINE_AUTOSTART=0)")
        threading.Thread(target=self.idle_watch, daemon=True, name="engine-idle").start()

    def admission(self):
        """The admission settings of the configuration, which may change while the engine runs."""
        return {k: self.cfg[k] for k in SCHEDULER_DEFAULTS if k in self.cfg}

    def start(self):
        self.metrics = {}  # (a new process counts from zero: the old one's counters would hide its first updates)
        self.handles = {}  # (the reader of the process before still ends its own)
        free = HUB.device_free_now()
        HUB.engine_starting()
        cfg = dict(self.cfg, env=dict(self.cfg.get("env", {}), QJET_DEVICE_FREE_BYTES=None if free is None else str(free)))
        self.started_with = self.admission()
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        self.proc = ctx.Process(target=worker.run, args=(child, cfg), daemon=True, name="q27-engine")
        self.proc.start()
        self.saves = diskcache.limit() > 0
        child.close()
        self.conn = parent
        threading.Thread(target=self.reader, args=(self.gen,), daemon=True, name="engine-reader").start()

    def state(self):
        """stopped | loading | ready | restarting (after a crash) | stopping."""
        return HUB.engine_state

    def control(self, action):
        """start | stop | restart the engine process; returns the state afterwards (start: "loading")."""
        with self.life:
            if action != "start" or self.on_demand == "unloaded":
                self.on_demand = None  # (a stop from the admin API stays until a start from it)
            if action in ("stop", "restart"):
                self._stop()
            if action in ("start", "restart") and not (self.proc is not None and self.proc.is_alive()):
                self.wanted, self.restarts = True, 0
                self.gen += 1
                self.start()
        return self.state()

    def idle_watch(self):
        """Stops the engine after idle_unload seconds without a request. The decision is taken under self.lock, as
        submit() hands a request over, so that no request goes to an engine that is stopping."""
        while not self.stopping:
            time.sleep(min(1.0, self.idle_unload or 1.0))
            with self.life:
                with self.lock:
                    if (self.stopping or self.idle_unload <= 0 or not self.ready.is_set() or self.on_demand or self.handles
                            or time.monotonic() - self.last_active < self.idle_unload):
                        continue
                    self.on_demand = "unloaded"
                HUB.add_log("admin", None, f"no request for {self.idle_unload:g} s: unloading the engine "
                                           "(the next request loads it)")
                self._stop()

    def set_idle_unload(self, seconds):
        """Changes the time without a request before an unload (0: off); the time runs from now."""
        with self.lock:
            self.idle_unload, self.last_active = seconds, time.monotonic()

    def idle_state(self):
        """For the stats page. unload_in: seconds until an unload, None if none is coming (off, loading, in use)."""
        unload_in = None
        if self.idle_unload > 0 and self.ready.is_set() and not self.on_demand and not self.handles:
            unload_in = max(0.0, self.idle_unload - (time.monotonic() - self.last_active))
        refused = self.refused
        return {"idle_unload_s": self.idle_unload, "unloaded": self.on_demand == "unloaded", "unload_in": unload_in,
                "refused": refused[1] if refused else None}

    def wake(self):
        """Starts the engine after an idle unload (the first request that needs it; the others wait with it)."""
        with self.life:
            if self.on_demand == "unloaded":
                self.on_demand = "loading"
                self.wanted, self.restarts = True, 0
                self.gen += 1
                HUB.add_log("admin", None, "a request is loading the engine")
                self.start()

    def unload(self, on_demand):
        """Stops the engine for a model switch (Server.switch_to). on_demand "loading": requests wait for the engine that
        load_model() starts; "unloaded": the next request starts it."""
        with self.life:
            self.on_demand = on_demand
            self._stop()

    def load_model(self):
        """Starts the engine after unload("loading") and waits until it is ready; returns None, or why it did not load
        (None also when it is stopped or restarted by hand meanwhile, and when it takes longer than LOAD_WAIT_S)."""
        with self.life:
            began, self.failure = time.monotonic(), None
            self.on_demand = "loading"
            self.wanted, self.restarts = True, 0
            self.gen += 1
            gen = self.gen
            self.start()
        while not self.ready.wait(0.1):
            if self.gen != gen or self.stopping:
                return None
            if self.refused and self.refused[0] >= began:
                return self.refused[1]
            if self.restarts:  # (it died: reader)
                return f"the engine did not start: {self.failure or 'see the log'}"
            if time.monotonic() - began > self.LOAD_WAIT_S:
                return None  # (slow, not failed: the request waits on as for any load)
        return None

    def _stop(self):
        self.wanted = False
        self.gen += 1
        proc = self.proc
        if proc is None or not proc.is_alive():
            HUB.engine_state_set("stopped", "engine stopped")
            return
        HUB.engine_state_set("stopping", "stopping the engine")
        if self.ready.is_set():  # (while loading it reads no messages)
            try:
                with self.send_lock:
                    self.conn.send(("stop", self.SAVE_S))
            except OSError:
                pass
            proc.join(timeout=15 + self.SAVE_S * self.saves)
        for kill in (proc.terminate, proc.kill):
            if proc.is_alive():
                kill()
                proc.join(timeout=10)
        self.ready.clear()
        log(f"engine stopped (exit code {proc.exitcode})")
        HUB.engine_state_set("stopped", "engine stopped: its VRAM is free")

    def reader(self, gen):
        conn, refused, mine = self.conn, None, self.handles
        try:
            while True:
                msg = conn.recv()
                kind = msg[0]
                if kind == "ready":
                    self.info = msg[1]
                    self.last_active = time.monotonic()
                    self.on_demand = self.refused = None
                    HUB.engine_ready(self.info, self.cfg)
                    self.ready.set()
                    # (the admission settings that changed while it loaded, when it reads no messages)
                    if late := {k: v for k, v in self.admission().items() if v != self.started_with.get(k)}:
                        with self.send_lock:
                            conn.send(("config", late, None))
                    log(f"engine ready: {self.info}")
                    release_memory()
                elif kind == "memory":
                    HUB.set_memory(msg[1])
                elif kind == "stats":
                    HUB.set_snapshot(msg[1])
                elif kind == "event":
                    HUB.event(msg[1], msg[2], msg[3])
                elif kind == "metrics":
                    self.metrics.update(msg[1])
                elif kind == "config":
                    with self.config_seen:
                        self.config = msg[1]
                        if msg[2] is not None:
                            self.config_answers[msg[2]] = msg[1]
                        self.config_seen.notify_all()
                elif kind == "fatal":
                    log(f"engine failed: {msg[1]}")
                    self.failure = msg[1].strip().splitlines()[-1]
                elif kind == "refused":
                    log(f"engine did not start: {msg[1]}")
                    refused = msg[1]
                    self.refused = (time.monotonic(), refused)
                    if self.idle_unload > 0 or self.on_demand:  # (no retries: the next request tries again; else as for a crash)
                        self.wanted = False
                        self.on_demand = "unloaded"
                        HUB.engine_state_set("stopped", msg[1])
                else:
                    rid = msg[1]
                    if kind == "done":
                        self.metrics.update(msg[3].pop("metrics", {}))
                        HUB.finished(rid, msg[2], msg[3])
                    elif kind == "error":
                        HUB.failed(rid, msg[2])
                    with self.lock:
                        q = mine.get(rid)
                        if kind in ("done", "error"):
                            mine.pop(rid, None)
                            self.last_active = time.monotonic()
                    if q is not None:
                        q.put(msg)
        except (EOFError, OSError):
            pass
        planned = self.stopping or not self.wanted or gen != self.gen
        with self.lock:
            if self.handles is mine:  # (else another engine runs already)
                self.ready.clear()
            handles = dict(mine)
            mine.clear()
        for q in handles.values():
            q.put(("error", None, "the engine was stopped" if planned else "the engine stopped; it is restarting", 503))
        if planned:
            return
        self.on_demand = None  # (after a crash, as without idle_unload: 503 until the new engine is ready)
        self.proc.join(timeout=10)
        code = self.proc.exitcode
        self.restarts += 1
        delay = min(60, 2 ** min(self.restarts, 6))
        if not refused:
            self.refused = None
        what = f"not loaded: {refused.rstrip('.')}. Trying again" if refused else f"engine exited with code {code}; starting a new one"
        log(f"{what} in {delay} s")
        HUB.engine_stopped(f"{what} in {delay} s")
        time.sleep(delay)
        with self.life:
            if self.wanted and gen == self.gen and not self.stopping:
                self.start()

    def not_ready(self):
        if not self.wanted:
            return ApiError(503, "the engine is stopped (start it at /ui or with POST /admin/engine)", "overloaded_error")
        return ApiError(503, self.refused[1] if self.refused else "the engine is loading", "overloaded_error")

    def submit(self, req, model_gen=None):
        """Queues a request; model_gen: the server's model its prompt was made for (a profile switch since then: 503)."""
        rid = new_id("req-", 16)
        q = queue.Queue()
        arrival = time.monotonic()
        deadline = arrival + self.LOAD_WAIT_S
        while True:
            with self.lock:
                self.last_active = time.monotonic()
                on_demand = self.on_demand
                if model_gen is not None and model_gen != self.model_gen:
                    raise ApiError(503, "the server switched to another profile while the request was prepared",
                                   "overloaded_error")
                if self.ready.is_set() and on_demand != "unloaded":
                    self.handles[rid] = q
                    break
            if not on_demand:
                raise self.not_ready()
            if on_demand == "unloaded":
                if self.refused and self.refused[0] >= arrival:  # (the load this request waited for)
                    raise ApiError(503, self.refused[1], "overloaded_error")
                self.wake()
            if time.monotonic() > deadline:
                raise ApiError(503, "the engine is loading", "overloaded_error")
            self.ready.wait(0.2)
        try:
            with self.send_lock:
                self.conn.send(("submit", rid, req))
        except OSError as e:
            with self.lock:
                self.handles.pop(rid, None)
            raise ApiError(503, "the engine is restarting", "overloaded_error") from e
        HUB.submitted(rid)
        return rid, q

    def configure(self, changes):
        """Changes the admission settings (kept for a restarted engine); returns the worker's settings."""
        if not self.ready.is_set():
            raise self.not_ready()
        self.cfg.update(changes)
        with self.config_seen:
            self.config_n += 1
            n = self.config_n
            try:
                with self.send_lock:
                    self.conn.send(("config", changes, n))
            except OSError as e:
                raise ApiError(503, "the engine is restarting", "overloaded_error") from e
            if not self.config_seen.wait_for(lambda: n in self.config_answers, timeout=10):
                raise ApiError(503, "the engine did not answer", "overloaded_error")
            return self.config_answers.pop(n)

    def cancel(self, rid):
        with self.lock:
            live = rid in self.handles
        if live:
            try:
                with self.send_lock:
                    self.conn.send(("cancel", rid))
            except OSError:
                pass

    def stop(self):
        self.stopping = True
        if self.proc is None:
            return
        try:
            with self.send_lock:
                self.conn.send(("stop", self.SAVE_AT_EXIT_S))
        except OSError:
            pass
        self.proc.join(timeout=10 + self.SAVE_AT_EXIT_S * self.saves)
        if self.proc.is_alive():
            self.proc.terminate()


# ---------------------------------------------------------------- one generation


class ClientGone(Exception):
    pass


def client_gone(sock):
    """The client closed the connection (readable with nothing to read). Data waiting (a pipelined request)
    does not count."""
    try:
        r, _, _ = select.select([sock], [], [], 0)
        return bool(r) and sock.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


def mark_with(text, marks):
    """text with the strings of marks ({token string: character}) as their characters."""
    for k, v in marks.items():
        text = text.replace(k, v)
    return text


class Detokenizer:
    """Incremental detokenization: text is released only at complete UTF-8 characters. marks: {token string:
    character} of tokens written as that character (chat.MARKS, for the output parser)."""

    def __init__(self, tok, lock, marks=None):
        self.tok, self.lock = tok, lock
        self.ids, self.prefix, self.read = [], 0, 0
        self.marks = {tok.token_id(k): v for k, v in (marks or {}).items() if tok.token_id(k) is not None}
        self.literal = set(self.marks.values())

    def _decode(self, ids):
        with self.lock:
            return self.tok.decode(ids)

    def add(self, ids, final=False):
        if not self.marks or not any(t in self.marks for t in ids):
            return self._add(ids, final)
        out, run = "", []
        for t in ids:
            if t not in self.marks:
                run.append(t)
                continue
            # (a marked token ends the text before it: bytes left incomplete there decode as U+FFFD, as in a
            # decode of the whole)
            out += self._add(run, final=True) + self.marks[t]
            self.ids, self.prefix, self.read, run = [], 0, 0, []
        return out + self._add(run, final)

    def _add(self, ids, final=False):
        self.ids += ids
        prefix_text = self._decode(self.ids[self.prefix:self.read])
        new_text = self._decode(self.ids[self.prefix:])
        if len(new_text) > len(prefix_text) and (final or not new_text.endswith("�")):
            self.prefix, self.read = self.read, len(self.ids)
            text = new_text[len(prefix_text):]
            if self.marks and any(c in self.literal for c in text):
                # (the mark characters themselves, plane-16 private use, as text: U+FFFD, so they never split)
                text = "".join("\ufffd" if c in self.literal else c for c in text)
            return text
        return ""


class Generation:
    """One request on the engine. Iterating yields text pieces; afterwards finish ("stop" | "length"),
    stop_sequence, usage and timings are set. Stop strings are matched here (text that may still start one
    is held back) and cancel the request; so does a closed connection (ClientGone).

    With sampling["logprobs"] >= 0 the engine sends each token's logprobs: take_logprobs() gives those of the tokens
    whose text has been yielded so far (a token is out with the piece its text starts in; the tokens of a stop string
    that cut the text are not), as (text offset, token id, logprob, [(id, logprob)])."""

    def __init__(self, server, ids, max_new, sampling, stop=(), images=None, sock=None, keepalive=None, force=None,
                 grammar=None, marked=False):
        self.server, self.sock, self.keepalive = server, sock, keepalive
        # marked (the chat APIs): the text has the output parser's marker tokens as chat.MARKS. A stop string then
        # matches both where the model wrote the markers as tokens and where it wrote them as text.
        stop = [s for s in stop if s]
        self.stop_of = {s: s for s in stop}
        marks = getattr(server, "marks", MARKS)
        if marked:
            self.stop_of.update({mark_with(s, marks): s for s in stop})
        self.stops = list(self.stop_of)
        # (a model that reasons whatever the request says: its stop strings are for what follows the reasoning)
        own = getattr(getattr(server, "model", None), "own_reasoning", None) if marked else None
        self.reasoning = tuple(marks[t] for t in own) if own else None
        self.prompt_tokens = len(ids)
        self.finish, self.stop_sequence, self.cached = None, None, 0
        self.tokens, self.timings = 0, None
        # For _stopped_timings: the last "prefilled" info, (arrival time, tokens) of the prefill's "tok" and those after
        # it, and when the first token came.
        self.prefilled, self.toks, self.first_tok, self.drafts = None, [], None, None
        req = dict(ids=ids, max_new=max_new, images=images, force=force, **(grammar or {}), **sampling)
        self.sampling_logprobs = sampling.get("logprobs", -1)
        # (ignore_eos: the end-of-sequence tokens count and have logprobs, but their text is left out, as vLLM's
        # skip_special_tokens does)
        self.hide = set(getattr(server.engine, "cfg", {}).get("eos", ())) if sampling.get("ignore_eos") else set()
        gen = getattr(getattr(server, "local", None), "model_gen", None)  # (the model the prompt was made for)
        self.rid, self.q = server.engine.submit(req) if gen is None else server.engine.submit(req, model_gen=gen)
        self.detok = Detokenizer(server.tok, server.tok_lock, marks if marked else None)
        self.text, self.sent = "", 0
        self.lps, self.lp_taken, self.lp_all = [], 0, False

    def cancel(self):
        self.server.engine.cancel(self.rid)

    def take_logprobs(self):
        """The logprobs of the tokens whose text is out since the last call (see the class)."""
        n = self.lp_taken
        while n < len(self.lps) and (self.lp_all or self.lps[n][0] < self.sent):
            n += 1
        out, self.lp_taken = self.lps[self.lp_taken:n], n
        return out

    def _release(self, final=False):
        """The text that is safe to send (not possibly the start of a stop string)."""
        cut = False
        if self.stops:
            start = max(0, self.sent - max(map(len, self.stops)))
            if self.reasoning and self.text.lstrip().startswith(self.reasoning[0]):
                end = self.text.find(self.reasoning[1])
                start = max(start, end + len(self.reasoning[1])) if end >= 0 else len(self.text)
            hits = [(self.text.find(s, start), s) for s in self.stops]
            hits = [(i, s) for i, s in hits if i >= 0]
            if hits:
                i, s = min(hits)
                self.text = self.text[:i]
                self.finish, self.stop_sequence = "stop", self.stop_of[s]
                self.cancel()
                final = cut = True
            safe = len(self.text) if final else len(self.text) - (max(map(len, self.stops)) - 1)
        else:
            safe = len(self.text)
        if final and not cut:
            self.lp_all = True
        if safe > self.sent:
            piece, self.sent = self.text[self.sent:safe], safe
            return piece
        return ""

    def __iter__(self):
        last = checked = time.time()
        try:
            while self.finish is None:
                if self.sock is not None and time.time() - checked > 1.0:  # (also while tokens keep coming)
                    checked = time.time()
                    if client_gone(self.sock):
                        raise ClientGone()
                try:
                    msg = self.q.get(timeout=0.5)
                except queue.Empty:
                    if self.keepalive and time.time() - last > KEEPALIVE_S:
                        self.keepalive()
                        last = time.time()
                    continue
                kind = msg[0]
                if kind == "start":
                    self.cached = msg[2]["cached"]
                elif kind == "prefilled":
                    self.prefilled, self.toks = msg[2], self.toks[-1:]  # (it follows the prefill's token)
                elif kind == "drafts":  # (the worker's counts so far, before the step's "tok")
                    self.drafts = (msg[2], msg[3])
                elif kind == "tok":
                    self.tokens += len(msg[2])
                    self.toks.append((time.time(), len(msg[2])))
                    self.first_tok = self.first_tok or self.toks[-1][0]
                    if len(msg) > 3:  # (per token: where its text starts)
                        for t, (lp, top) in zip(msg[2], msg[3]):
                            self.lps.append((len(self.text), t, lp, top))
                            self.text += self.detok.add([] if t in self.hide else [t])
                    else:
                        self.text += self.detok.add([t for t in msg[2] if t not in self.hide])
                    piece = self._release()
                    if piece:
                        last = time.time()
                        yield piece
                elif kind == "done":
                    info = msg[3]
                    self.cached = info.get("cached_tokens", self.cached)
                    self.timings = info
                    self.text += self.detok.add([], final=True)
                    self.finish = self.finish or ("stop" if msg[2] in ("stop", "cancelled") else msg[2])
                    piece = self._release(final=True)
                    if piece:
                        yield piece
                elif kind == "error":
                    raise ApiError(msg[3] if len(msg) > 3 else 500, msg[2],
                                   "overloaded_error" if (len(msg) > 3 and msg[3] == 503) else "api_error")
            if self.timings is None:
                self._stopped_timings()
        except BaseException:
            if self.finish is None:
                self.cancel()
            raise

    def _stopped_timings(self):
        """A stop string ended the request. The engine's report follows the cancel only after its next step, which
        the response does not wait for (a closed-loop client would lose that much decode time per request): the
        timings are the prompt side the engine sent after the prefill ("prefilled"), the verify steps since then, one
        "tok" each, timed here, and the draft counts it sends before each step's "tok" ("drafts")."""
        p, toks = self.prefilled, self.toks
        if p is None or not toks:
            return
        drafted, accepted = self.drafts or (p["drafted"], p["draft_accepted"])
        self.timings = {"computed_tokens": p["computed_tokens"], "prefill_s": p["prefill_s"], "ttft": p["ttft"],
                        "total": p["ttft"] + toks[-1][0] - self.first_tok,
                        "drafted": drafted, "draft_accepted": accepted}

    @property
    def usage(self):
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.tokens,
                "total_tokens": self.prompt_tokens + self.tokens,
                "prompt_tokens_details": {"cached_tokens": self.cached}}

    @property
    def timing_fields(self):
        """llama.cpp's `timings` object as response fields ({} without the engine's report). As there,
        prompt_n + cache_n is the whole prompt and predicted_per_second is predicted_n / predicted_ms. The prompt
        rates use the tokens really prefilled: a preempted request prefills more than prompt_n."""
        t = self.timings
        if t is None:
            return {}
        computed, prompt_ms = t["computed_tokens"], t["prefill_s"] * 1000
        n, predicted_ms = self.tokens, (t["total"] - t["ttft"]) * 1000 if t["ttft"] is not None else 0.0
        rated = n > 1 and predicted_ms > 0  # (one token: no time to rate it over)
        drafts = {"draft_n": t["drafted"], "draft_n_accepted": t["draft_accepted"]} if t.get("drafted") else {}
        return {"timings": {
            "cache_n": self.cached,
            "prompt_n": max(self.prompt_tokens - self.cached, 0),
            "prompt_ms": prompt_ms,
            "prompt_per_token_ms": prompt_ms / computed if computed else 0.0,
            "prompt_per_second": computed * 1000 / prompt_ms if prompt_ms > 0 else 0.0,
            "predicted_n": n,
            "predicted_ms": predicted_ms,
            "predicted_per_token_ms": predicted_ms / n if rated else 0.0,
            "predicted_per_second": n * 1000 / predicted_ms if rated else 0.0, **drafts}}


# ---------------------------------------------------------------- HTTP


def abilities_of(model, vision, efforts=None):
    """efforts: the model's, fitted to the chat template in use (a model that is not loaded: its adapter's)."""
    seen = (vision or "off") != "off"
    return {"input_modalities": ["text", *(["image", *(["video"] if model.video else [])] if seen else [])],
            "reasoning_efforts": levels_of(efforts or model.efforts)}


def model_card(name, shown, max_tokens, abilities):
    """A model of /v1/models (OpenAI's and Anthropic's fields). shown: its name for people."""
    return {"id": name, "object": "model", "type": "model", "display_name": shown, "created": int(START_TIME),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START_TIME)), "owned_by": "local",
            "max_model_len": max_tokens, **abilities}


class Server:
    """What the handlers share: the engine client, tokenizer, images, limits."""

    def __init__(self, engine, tok, max_tokens, launch, thinking_default=True):
        self.engine, self.tok, self.launch = engine, tok, launch
        self.tok_lock = threading.Lock()
        self.images_lock = threading.Lock()
        self._images = None
        self.max_tokens_conf = max_tokens
        self.thinking_default = thinking_default
        self.defaults = dict(DEFAULTS)  # the profile's [request_defaults] (config.Resolved.request_defaults)
        self.environ = self.resolved = None  # (main: config.Environ, config.Resolved)
        self.derived = []                    # variables set_engine_env added for the current settings
        self.settings_watch = None           # reconcile.Reconciler (main): the settings files followed
        self.model_gen = 0                   # +1 at each profile switch (EngineClient.submit)
        self.local = threading.local()       # the HTTP thread's request: model_gen when it started
        self.switch_lock = threading.Lock()
        self.gate = switching.Gate()         # the requests that use the model, and switches by request
        self.switched = None                 # the profile a request switched to (reconcile.py keeps it over the file's)
        self.names_lock = threading.Lock()
        self._names = self._cards = None     # (caches: names, model_cards)
        self.pads = self.model.pads(tok)
        self.responses = responses_store.Store()

    def set_model(self, m, resolved):
        """Serves the model of a model_setup() and its resolved settings from here on (a profile switch, with the
        engine stopped)."""
        global MODEL_NAME
        with self.tok_lock:
            self.tok = m.tok
        with self.images_lock:
            self._images = None
        self.pads = models.of(m.cfg["model_type"]).pads(m.tok)  # (the engine still has the old configuration)
        self.launch, self.max_tokens_conf, self.resolved, self.derived = m.launch, m.max_tokens, resolved, m.derived
        self.defaults = dict(DEFAULTS, **{k: v for k, v in resolved.request_defaults().items() if v is not None})
        MODEL_NAME = resolved.model_id
        self.model_gen += 1

    def switch_profile(self, name, action):
        """Restarts the engine on another profile (also of another model or tokenizer), or with action "save" only
        makes it the next load's while the engine is stopped. Requests in flight fail; the file is read again.
        Returns the engine state; ApiError when the profile cannot be served (nothing changes then)."""
        with self.switch_lock:
            m, resolved = self._setup(name)
            eng = self.engine
            if action != "save":
                eng.control("stop")
            self._take(m, resolved)
            self.gate.touch()
            return eng.state() if action == "save" else eng.control("start")

    def _setup(self, name, resolved=None):
        """(model_setup() of a profile, its settings), with the process's environment set for it; ApiError, and the
        environment as it was, when it cannot be served."""
        if resolved is None:
            try:
                resolved = self.environ.config().resolve(name)  # (not the previous profile's variables)
            except config.ConfigError as e:
                raise ApiError(400, f"profile: {e}") from None
        old = self.resolved
        for k in self.derived:
            os.environ.pop(k, None)
        self.environ.apply(resolved)
        try:
            return model_setup(), resolved
        except SetupError as e:
            self.environ.apply(old)
            set_engine_env(ROOT)
            raise ApiError(400, f"profile {name}: {e}") from None

    def _take(self, m, resolved):
        """Serves a _setup() from here on (the engine is stopped)."""
        eng, name = self.engine, resolved.profile
        self.launch.close()
        self.set_model(m, resolved)
        eng.cfg, eng.model_gen, eng.info = m.cfg, self.model_gen, {}
        HUB.add_log("admin", None, f"profile {name}: {m.weights}", level="warn")
        if m.note:
            HUB.add_log("admin", None, m.note, level="warn")
        log(f"settings: profile {name}" + "".join(f"; {n}" for n in resolved.notes))

    def switch_to(self, name, asked=False):
        """Loads another profile's model for a request (Gate.enter: no other request uses the model) and waits until it
        is ready; the settings file stays as it is. asked: by POST /admin/engine, also with the engine stopped. When
        the model does not load, the one before is served again (loaded again if it was) and ApiError says why."""
        with self.switch_lock:
            eng, old = self.engine, self.resolved
            if not asked and not eng.wanted and not eng.on_demand:
                raise eng.not_ready()  # (stopped by hand: its VRAM is someone else's now)
            if old and old.sources.get("model.weights") == "environment":
                raise ApiError(400, f"profile {name}: WEIGHTS in the server's environment sets the model, whatever the profile")
            m, resolved = self._setup(name)
            was_loaded = eng.wanted and eng.on_demand != "unloaded"
            HUB.add_log("admin", None, f"switching to the profile {name} (" + ("POST /admin/engine" if asked else "a request names it") + ")")
            try:
                self._load_or_return(name, m, resolved, old, was_loaded)
            except BaseException:
                if eng.on_demand == "loading" and not (eng.ready.is_set() or eng.proc and eng.proc.is_alive()):
                    eng.on_demand = "unloaded"  # (an error on the way: the next request loads the model)
                raise

    def _load_or_return(self, name, m, resolved, old, was_loaded):
        eng = self.engine
        eng.unload("loading")
        self._take(m, resolved)
        why = eng.load_model()
        if why is None:
            self.switched = name
            if not eng.wanted and not eng.on_demand:  # (stopped by hand while it loaded)
                raise eng.not_ready()
            return
        before = old.profile or "the model before"
        try:
            m, _ = self._setup(old.profile, old)
        except ApiError as e:
            eng.unload("unloaded")
            raise ApiError(503, f"profile {name}: {why}. {before} cannot be loaded again: {e}", "overloaded_error") from None
        eng.unload("loading" if was_loaded else "unloaded")
        self._take(m, old)
        again = eng.load_model() if was_loaded else None
        back = f"{before} did not load again: {again}" if again else f"{before} is served again"
        HUB.add_log("admin", None, f"profile {name} did not load: {why}; {back}", level="error")
        e = ApiError(503, f"profile {name} did not load: {why}; {back}", "overloaded_error", retry_after=switching.Gate.FAIL_S)
        e.cooldown = True
        raise e

    def setting(self, key, default=None):
        """A setting in effect, by its key."""
        return self.resolved.values.get(key, default) if self.resolved else default

    def names(self):
        """switching.Names of the settings files as they are (read again when they change)."""
        seen = (self.settings_watch.seen if self.settings_watch else None, self.environ.temporary)
        with self.names_lock:
            if self._names is None or self._names[0] != seen:
                try:
                    cfg = self.environ.config()
                    entries = {}
                    for name in cfg.names():
                        try:
                            entries[name] = cfg.resolve(name)
                        except config.ConfigError:  # (a profile with an error: not offered)
                            pass
                    names = switching.Names({n: i for n, i in cfg.ids().items() if n in entries})
                except config.ConfigError:  # (the file has an error: the last names)
                    if self._names is None:
                        return switching.Names({}), {}
                    _, names, entries = self._names
                self._names, self._cards = (seen, names, entries), None
            return self._names[1:]

    def enter(self, model, profile=None, force=False):
        """Counts a request in as a user of the model, first switching to the model it names (switches()) or, for POST
        /admin/engine, to `profile`; gate.leave() ends it. ApiError 404 for a name that is no model's, and 503 with
        Retry-After while the model that is loaded is in use."""
        current = lambda: self.resolved.profile if self.resolved else None  # noqa: E731
        if profile is not None:
            want = lambda _: profile  # noqa: E731
        elif self.switches() and isinstance(model, str) and model:
            to = self.named(model)
            want = lambda _: to  # noqa: E731
        else:
            want = lambda _: None  # noqa: E731
        hold = 0.0 if self.engine.on_demand == "unloaded" else float(self.setting("server.model_switch_idle_s") or 0)
        try:
            self.gate.enter(want, current, lambda to: self.switch_to(to, asked=profile is not None), hold, force)
        except switching.Busy as e:
            raise ApiError(503, str(e), "overloaded_error", e.retry_after) from None

    def switches(self):
        """Whether requests name the model they want: server.model_switch, unless the environment's WEIGHTS sets the
        model of every profile (config.resolve notes it)."""
        return bool(self.setting("server.model_switch")) and self.resolved.sources.get("model.weights") != "environment"

    def named(self, model):
        """The profile whose model a request names; ApiError 404 with the names there are."""
        if model.casefold() == MODEL_NAME.casefold():  # (also while the settings files have an error)
            return self.resolved.profile
        if (to := self.names()[0].profile_of(model)) is not None:
            return to
        there = ", ".join([MODEL_NAME, *(c["id"] for c in self.model_cards())])
        raise ApiError(404, f"no model {model!r} here. Models: {there} (GET /v1/models)", "model_not_found")

    def model_cards(self):
        """The other profiles' models for /v1/models, while requests can switch to them: those whose weights are
        downloaded (checked again every 10 s)."""
        if not self.switches():
            return []
        names, entries = self.names()
        now = self.resolved.profile
        with self.names_lock:
            cached = self._cards
        if cached and cached[0] == (now, MODEL_NAME) and time.monotonic() - cached[1] < 10:
            return cached[2]
        out = []
        for name in sorted(p for p in names.ids if p != now):
            v, model = entries[name].values, models.of(entries[name].family)
            try:
                model_dir(v["model.weights"])
            except (FileNotFoundError, ValueError):
                continue
            out.append(dict(model_card(names.ids[name], f"{model.name} ({name})", v["engine.max_tokens"],
                                       abilities_of(model, v["model.vision"])), loaded=False))
        with self.names_lock:
            self._cards = ((now, MODEL_NAME), time.monotonic(), out)
        return out

    @property
    def vocab(self):
        """Token ids the tokenizer knows (logit_bias)."""
        return self.tok.tok.get_vocab_size(with_added_tokens=True)

    @property
    def max_tokens(self):
        """The engine's context capacity (MAX_TOKENS, lowered to what the VRAM fits; MAX_TOKENS_FIT)."""
        return self.engine.info.get("max_tokens", self.max_tokens_conf)

    @property
    def images(self):
        """The image processor while the engine is set up with the vision tower (made when first needed)."""
        cfg = self.engine.cfg
        if cfg["env"]["VISION"] == "off":
            return None
        with self.images_lock:
            if self._images is None:
                # (the model directory: a GGUF of Qwen4-35B-A3B has its own, model_dirs.gguf_model_dir)
                self._images = Images(cfg.get("model_dir") or cfg["model"], int(os.environ.get("IMAGE_MAX_PIXELS", 4194304)),
                                      int(os.environ.get("IMAGE_TOKENS", 16384)), self.model)
            return self._images

    def encode(self, text):
        with self.tok_lock:
            return self.tok.encode(text)

    @property
    def profile_kwargs(self):
        """The profile's chat_template_kwargs and reasoning_effort, under a request's own (chat.with_profile)."""
        return {"chat_template_kwargs": self.defaults.get("chat_template_kwargs"),
                "reasoning_effort": self.defaults.get("reasoning_effort")}

    @property
    def model(self):
        """The adapter of the engine's model (models/): its chat format, images and videos."""
        return models.of((getattr(getattr(self, "engine", None), "cfg", None) or {}).get("model_type"))

    @property
    def efforts(self):
        """The reasoning_effort values of the engine's model, for the chat template in use (chat.fit_efforts)."""
        takes = getattr(getattr(self, "tok", None), "takes_effort", None)
        return fit_efforts(self.model.efforts, takes) if takes else self.model.efforts

    @property
    def abilities(self):
        """For /v1/models (the chat page's controls): what the model reads, and its reasoning efforts, lowest first."""
        return abilities_of(self.model, (self.engine.cfg.get("env") or {}).get("VISION", "off"), self.efforts)

    @property
    def marks(self):
        """The control tokens the output parser splits at, as the detokenizer writes them (chat.MARKS)."""
        return self.model.marks

    def parser(self, thinking, tools):
        """The output parser of a chat request (tools: None when calls are not parsed)."""
        return self.model.parser(thinking, tools)

    def use_template_of(self, weights):
        """Renders prompts with the chat template of `weights` from here on (an engine start on them; their tokenizer
        has the server's ids, Launch.weights_choices). The tokenizer itself stays the server's."""
        from tokenizer import Tokenizer

        path = template_of(weights)
        if path == self.tok.template_path:
            return
        tok = Tokenizer(self.tok.path, template=path)
        with self.tok_lock:
            self.tok = tok

    def render(self, messages, tools, kwargs, video=None):
        """Prompt ids (images and videos expanded) and the images, of chat messages. Special tokens' strings in what
        the client wrote stay text (Tokenizer.prompt_ids): only the template opens and ends turns, and places
        images and videos."""
        messages = with_video_parts(messages)
        model, thinking = self.model, kwargs.get("enable_thinking", True) is not False
        try:
            with self.tok_lock:
                ids = self.tok.prompt_ids(messages, tools=tools or None, post=model.history(thinking), **kwargs)
        except Exception as e:  # noqa: BLE001 - template errors (no user message, bad roles) are the client's
            raise ApiError(400, f"chat template: {e}") from e
        media, images = Images.collect(messages), None
        if media:
            proc = self.images
            if proc is None:
                raise ApiError(400, "this server does not take images or videos (start the engine with VISION=host, "
                                    "fp8 or bf16)")
            if not model.video and any(kind == "video" for kind, _ in media):
                raise ApiError(400, f"{model.name} takes images, not videos")
            try:
                from videoproc import options_of

                opts = options_of(video, proc.video.max_frames) if model.video else None
            except ValueError as e:
                raise ApiError(400, str(e)) from e
            ids, spans, srcs, videos = proc.prepare(ids, media, self.pads, self.encode, opts)
            images = (spans, srcs, videos)
        return ids + model.answer_start(thinking, self.tok.token_id, self.encode), images

    def budget(self, body, thinking, anthropic=False):
        """A request's thinking budget as a sampling entry (worker.Seq.think), or {}: no budget, or no reasoning."""
        n, message = thinking_budget_of(body, anthropic)
        if n is None or not thinking:
            return {}
        opens, end = self.model.reasoning(self.tok.token_id, self.encode)
        return {"think": (list(opens), end, (self.encode(message) if message else []) + [end], n)}

    def force(self, choice, thinking):
        """The worker's forced output of a tool choice ((mode, name), chat.tool_choice_of), or None: the start of a
        call, at the start of the answer, or with thinking after the reasoning's end."""
        return self.model.force(choice, thinking, self.tok.token_id, lambda text: self.encode(text))

    def constrain(self, fmt, choice, tools, thinking, raw=False, given=None, single=False):
        """The worker's grammar of an output format ((what, value), structured.*_format; None: free text), or None. It
        applies after the reasoning; while the model may call tools (tool_choice auto) it may call them instead. raw:
        the completions API's text (no chat format around it). given: the request's own tools, whose `strict: true` holds
        their calls to the schema (single: one call at most)."""
        try:
            spec = fmt()
            if raw:
                g = None if spec is None else (structured.grammar(spec), None)
            else:
                g = self.model.grammar(spec, choice, tools, thinking, self.tok.token_id, structured.strict_names(given), single)
        except ValueError as e:
            raise ApiError(400, str(e)) from None
        return g and {"grammar": g[0], "grammar_after": g[1]}

    def limit(self, n_prompt, anthropic=False):
        left = self.max_tokens - n_prompt - SPEC_MARGIN
        if left <= 0:
            if anthropic:
                raise ApiError(400, f"prompt is too long: {n_prompt} tokens > {self.max_tokens - SPEC_MARGIN - 1} maximum")
            raise ApiError(400, f"This model's maximum context length is {self.max_tokens} tokens. However, your "
                                f"request has {n_prompt} input tokens. Please reduce the length of the input.")
        return left


MAX_LOGPROBS = 20  # (kMaxTopLogprobs)


def sampling_of(body, top_k_key="top_k", defaults=None):
    """The sampling of a request: its own values, else defaults' (the profile's [request_defaults], else DEFAULTS)."""
    d = DEFAULTS if defaults is None else defaults
    temp = body.get("temperature")
    top_p = body.get("top_p")
    top_k = body.get(top_k_key)
    try:
        temp = float(d["temperature"] if temp is None else temp)
        top_p = float(d["top_p"] if top_p is None else top_p)
        top_k = d["top_k"] if top_k is None else top_k
        if isinstance(top_k, bool) or not isinstance(top_k, (int, float)) or top_k != int(top_k):
            raise ValueError
        top_k = int(top_k)
    except (TypeError, ValueError, OverflowError):
        raise ApiError(400, f"temperature and top_p: numbers are required; {top_k_key}: an integer") from None
    if not math.isfinite(temp) or temp < 0:
        raise ApiError(400, f"temperature: must be a finite number >= 0, got {temp:g}")
    if not 0 <= top_p <= 1:  # (also NaN)
        raise ApiError(400, f"top_p: must be in [0, 1], got {top_p:g}")
    extra = {}
    for key, lo, hi in (("min_p", 0.0, 1.0), ("presence_penalty", -2.0, 2.0), ("frequency_penalty", -2.0, 2.0)):
        v = body.get(key)
        try:
            v = float(d.get(key) or 0.0) if v is None else float(v)
        except (TypeError, ValueError):
            raise ApiError(400, f"{key}: a number is required") from None
        if not lo <= v <= hi:
            raise ApiError(400, f"{key}: must be in [{lo:g}, {hi:g}], got {v:g}")
        extra[key] = v
    # (top_k < 0, or one that does not fit the engine's int: no top-k limit, as 0; the engine caps it at 64)
    return {"temperature": temp, "top_k": top_k if 0 <= top_k < 1 << 30 else 0, "top_p": top_p,
            "seed": seed_of(body), **extra}


def seed_of(body):
    """The request's seed: an integer or null (random.Random takes other types, or raises on them)."""
    seed = body.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ApiError(400, f"seed: an integer or null is required, got {seed!r:.40}")
    return seed


def token_ids_of(ids, vocab, what):
    """Client token ids (a prompt, /detokenize): a list of integers in 0..vocab-1."""
    if not isinstance(ids, list):
        raise ApiError(400, f"{what}: a list of token ids is required")
    for t in ids:
        if isinstance(t, bool) or not isinstance(t, int):
            raise ApiError(400, f"{what}: {t!r:.40} is not a token id")
        if not 0 <= t < vocab:
            raise ApiError(400, f"{what}: token id {t} is out of the vocabulary (0..{vocab - 1})")
    return ids


MAX_BIAS = 300  # (OpenAI's limit, kMaxBias)


BUDGET_MESSAGE = ""
BUDGET_KEYS = ("thinking_token_budget", "reasoning_budget_tokens", "thinking_budget_tokens")  # vLLM's, llama.cpp's two


def thinking_budget_of(body, anthropic=False):
    """(The most reasoning tokens a request allows or None, the text written before the reasoning is closed): vLLM's
    thinking_token_budget or llama.cpp's names, -1 for no limit; the Messages API's thinking.budget_tokens."""
    key, n = next(((k, body[k]) for k in BUDGET_KEYS if body.get(k) is not None), (None, None))
    th = body.get("thinking")
    if n is None and anthropic and isinstance(th, dict) and th.get("type") == "enabled":
        key, n = "thinking.budget_tokens", th.get("budget_tokens")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < -1):
        raise ApiError(400, f"{key}: an integer >= 0 is required (-1: no limit), got {n!r:.40}")
    message = body.get("reasoning_budget_message")
    if message is not None and not isinstance(message, str):
        raise ApiError(400, "reasoning_budget_message: a string is required")
    return (None if n == -1 else n), BUDGET_MESSAGE if message is None else message


def token_controls_of(body, vocab, max_new):
    """OpenAI's logit_bias ({token id: -100..100}, at most 300) and vLLM's min_tokens / ignore_eos, as the request's
    sampling entries (only those it sets)."""
    out = {}
    bias = body.get("logit_bias")
    if bias is not None:
        if not isinstance(bias, dict):
            raise ApiError(400, "logit_bias: an object of token ids to values is required")
        if len(bias) > MAX_BIAS:
            raise ApiError(400, f"logit_bias: at most {MAX_BIAS} entries, got {len(bias)}")
        parsed = {}
        for k, v in bias.items():
            try:
                t = int(k)
            except (TypeError, ValueError):
                raise ApiError(400, f"logit_bias: {k!r} is not a token id") from None
            if not 0 <= t < vocab:
                raise ApiError(400, f"logit_bias: token id {t} is out of the vocabulary (0..{vocab - 1})")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not -100 <= v <= 100:
                raise ApiError(400, f"logit_bias: the value of {k} must be a number in [-100, 100], got {v!r}")
            if v:
                parsed[t] = float(v)
        if parsed:
            out["logit_bias"] = parsed
    m = body.get("min_tokens")
    if m is not None:
        if isinstance(m, bool) or not isinstance(m, int) or m < 0:
            raise ApiError(400, "min_tokens: an integer >= 0 is required")
        if m > max_new:
            raise ApiError(400, f"min_tokens ({m}) is greater than max_tokens ({max_new})")
        if m:
            out["min_tokens"] = m
    ie = body.get("ignore_eos")
    if ie is not None:
        if not isinstance(ie, bool):
            raise ApiError(400, "ignore_eos: true or false is required")
        if ie:
            out["ignore_eos"] = True
    return out


def logprobs_of(body, chat):
    """Top logprobs per token the request asks for (-1: none): chat's logprobs (bool) + top_logprobs, completions'
    logprobs (the number of top entries). 0..20, as vLLM's default max_logprobs."""
    lp, top = body.get("logprobs"), body.get("top_logprobs") if chat else None
    if chat:
        if lp is not None and not isinstance(lp, bool):
            raise ApiError(400, "logprobs: true or false is required")
        if top is not None and (isinstance(top, bool) or not isinstance(top, int)):
            raise ApiError(400, "top_logprobs: an integer is required")
        if top and not lp:
            raise ApiError(400, "top_logprobs requires logprobs: true")
        n = (top or 0) if lp else -1
    else:
        if lp is not None and (isinstance(lp, bool) or not isinstance(lp, int)):
            raise ApiError(400, "logprobs: an integer is required")
        n = -1 if lp is None else lp
    given = top if chat else lp
    if given is not None and not 0 <= given <= MAX_LOGPROBS:
        raise ApiError(400, f"{'top_logprobs' if chat else 'logprobs'}: must be in [0, {MAX_LOGPROBS}], got {given}")
    return n


def responses_logprobs_of(body):
    """Top logprobs per token for the Responses API (-1: none): on with include "message.output_text.logprobs",
    top_logprobs 0..20 (vLLM ignores top_logprobs without the include, and so do we)."""
    include, top = body.get("include") or [], body.get("top_logprobs")
    if top is not None and (isinstance(top, bool) or not isinstance(top, int)):
        raise ApiError(400, "top_logprobs: an integer is required")
    if top is not None and not 0 <= top <= MAX_LOGPROBS:
        raise ApiError(400, f"top_logprobs: must be in [0, {MAX_LOGPROBS}], got {top}")
    return (top or 0) if "message.output_text.logprobs" in include else -1


def chat_logprobs(tok, entries):
    """OpenAI chat's logprobs.content entries."""
    def item(i, lp):
        text, b = tok.piece(i)
        return {"token": text, "logprob": max(lp, -9999.0), "bytes": list(b)}
    return [dict(item(i, lp), top_logprobs=[item(j, v) for j, v in top]) for _, i, lp, top in entries]


def completion_logprobs(tok, entries, offset=0):
    """OpenAI completions' logprobs object (text_offset: offset + where each token's text starts)."""
    return {"tokens": [tok.piece(i)[0] for _, i, _, _ in entries],
            "token_logprobs": [max(lp, -9999.0) for _, _, lp, _ in entries],
            "top_logprobs": [{tok.piece(j)[0]: max(v, -9999.0) for j, v in top} for _, _, _, top in entries],
            "text_offset": [offset + o for o, _, _, _ in entries]}


def stops_of(value):
    if value is None:
        return []
    return [value] if isinstance(value, str) else [s for s in value if isinstance(s, str)]


def key_of(headers):
    """The API key a request sends: Authorization: Bearer KEY (OpenAI clients, ANTHROPIC_AUTH_TOKEN), x-api-key: KEY
    (Anthropic clients) or the qjet_key cookie (the built-in pages: EventSource cannot send headers)."""
    auth = headers.get("Authorization") or ""
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    if headers.get("x-api-key"):
        return headers.get("x-api-key").strip()
    for part in (headers.get("Cookie") or "").split(";"):
        name, _, value = part.strip().partition("=")
        if name == "qjet_key":
            return urllib.parse.unquote(value)
    return None


def key_allowed(headers, path):
    """Whether a request may run under server.api_key (always when no key is set)."""
    if not API_KEY or path in OPEN_PATHS:
        return True
    sent = key_of(headers)
    return sent is not None and hmac.compare_digest(sent.encode(), API_KEY.encode())


def origin_allowed(headers):
    """Whether a POST may run: browsers send Origin with every cross-origin POST, and a form or text/plain POST of
    another site's page is sent without a CORS preflight, so it would run (stop the engine, change settings, start
    generations) although the page cannot read the answer. API clients (SDKs, curl, agents) send no Origin. Allowed:
    no Origin, the server's own (the built-in UI; Host, or X-Forwarded-Host behind a reverse proxy) and those in
    TRUSTED_ORIGINS (comma-separated, e.g. https://chat.example.internal; *: any)."""
    origin = headers.get("Origin")
    if origin is None:
        return True
    trusted = {o.strip().rstrip("/").lower() for o in os.environ.get("TRUSTED_ORIGINS", "").split(",") if o.strip()}
    origin = origin.strip().rstrip("/").lower()
    if "*" in trusted or origin in trusted:
        return True
    scheme, sep, hostport = origin.partition("://")
    if not sep or scheme not in ("http", "https") or not hostport:
        return False  # ("null": a sandboxed frame or a file)
    default = ":443" if scheme == "https" else ":80"
    own = {h.split(",")[0].strip().lower() for h in (headers.get("Host"), headers.get("X-Forwarded-Host")) if h}
    norm = lambda h: h if ":" in h.rsplit("]", 1)[-1] else h + default  # noqa: E731 (an IPv6 host is in [])
    return norm(hostport) in {norm(h) for h in own}


class HTTPServer(ThreadingHTTPServer):
    # The default listen backlog of 5 refuses a burst of 6+ connections at once on Windows (llama-swap 502, issue #7).
    request_queue_size = 128
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    srv: Server = None
    protocol_version = "HTTP/1.1"
    # TCP_NODELAY: the headers and the body (and the SSE events) are separate writes; with Nagle's algorithm a write
    # after an unacknowledged one waited for the client's delayed ACK (~40 ms at the end of every response).
    disable_nagle_algorithm = True

    def log_message(self, fmt, *args):
        if self.command == "GET" and self.path.split("?")[0] in ("/health", "/metrics", "/ui/state"):
            return  # (polled by the healthcheck and the benchmarks)
        sys.stderr.write("[api] " + fmt % args + "\n")

    # ------------------------------------------------------------ plumbing

    def _json(self, code, obj, headers=None):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code, msg, kind="invalid_request_error", retry_after=None):
        headers = {"Retry-After": str(retry_after)} if retry_after else None
        if self.path.split("?")[0].startswith("/v1/messages"):
            kind = {"invalid_request_error": "invalid_request_error", "not_found": "not_found_error", "model_not_found": "not_found_error"}.get(kind, kind)
            if code == 503:
                kind = "overloaded_error"
            self._json(code, {"type": "error", "error": {"type": kind, "message": msg}}, headers)
        else:
            self._json(code, {"error": {"message": msg, "type": kind, "code": code}, "object": "error",
                              "message": msg}, headers)

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _sse(self, data, event=None):
        head = f"event: {event}\n" if event else ""
        self.wfile.write(f"{head}data: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
        self.wfile.flush()

    def _model(self, body):
        """The model's name in a response: its id, or what the request calls it while names mean nothing."""
        m = None if self.srv.switches() else body.get("model")
        return m if isinstance(m, str) and m else MODEL_NAME

    def _unauthorized(self):
        self.close_connection = True  # (a POST's body is not read)
        self._error(401, "a valid API key is required (server.api_key): send it as Authorization: Bearer KEY or "
                         "x-api-key: KEY", "authentication_error")

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if not key_allowed(self.headers, path or "/"):
            return self._unauthorized()
        if path == "/health":
            if self.srv.engine.on_demand:  # (the service is up: a request loads the engine and waits for it)
                refused = self.srv.engine.refused
                self._json(200, {"status": self.srv.engine.on_demand, **({"refused": refused[1]} if refused else {})})
            elif self.srv.engine.ready.is_set():
                self._json(200, {"status": "ok"})
            else:
                refused = self.srv.engine.refused  # (the last load; it tries again)
                self._json(503, {"status": self.srv.engine.state(), **({"refused": refused[1]} if refused else {})})
        elif path == "/metrics":
            body = "".join(f"{k} {v}\n" for k, v in sorted(self.srv.engine.metrics.items())).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/v1/models" or path.startswith("/v1/models/"):
            others = self.srv.model_cards()
            r = self.srv.resolved
            card = model_card(MODEL_NAME, f"{self.srv.model.name} ({r.profile})" if r else MODEL_NAME, self.srv.max_tokens, self.srv.abilities)
            if self.srv.switches():
                card["loaded"] = self.srv.engine.ready.is_set()
            cards = [card, *others]  # (the model in use first)
            if path == "/v1/models":
                return self._json(200, {"object": "list", "data": cards, "has_more": False, "first_id": cards[0]["id"],
                                        "last_id": cards[-1]["id"]})
            asked = urllib.parse.unquote(path.removeprefix("/v1/models/"))
            if self.srv.switches():  # (an alias too)
                try:
                    to = self.srv.named(asked)
                except ApiError as e:
                    return self._error(e.code, str(e), e.kind)
                asked = MODEL_NAME if to == r.profile else self.srv.names()[0].ids[to]
            one = next((c for c in cards if c["id"].casefold() == asked.casefold()), None)
            self._json(200, one) if one else self._error(404, f"no model {asked!r} here (GET /v1/models)", "model_not_found")
        elif path.startswith("/v1/responses/"):
            r = self.srv.responses.get(path.rsplit("/", 1)[1])
            self._json(200, r) if r else self._error(404, "no such response", "not_found")
        elif path == "/admin/concurrency":
            if not self.srv.engine.ready.is_set():
                e = self.srv.engine.not_ready()
                return self._error(e.code, str(e), e.kind)
            self._json(200, self.srv.engine.config)
        elif path == "/admin/engine":
            self._json(200, self.engine_settings())
        elif path == "/admin/config":
            self._json(200, self.config_settings())
        elif path == "/version":
            self._json(200, {"version": "q27-phase6"})
        elif path in ("/ui", "/chat"):
            body = (UI_PAGE if path == "/ui" else CHAT_PAGE).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
        elif path == "/ui/state":
            self._json(200, dict(HUB.init(), tick=HUB.tick()))
        elif path == "/ui/stream":
            self.ui_stream()
        else:
            self._error(404, "not found", "not_found")

    def ui_stream(self):
        """Server-sent events of the stats UI: "init" (configuration, sample history, log), then "tick" (the
        requests, VRAM, last GPU sample) every second and "log" (new entries) as they come."""
        self._sse_start()
        try:
            init = dict(HUB.init(), tick=HUB.tick())
            self._sse(init, "init")
            seen = init["log"][-1]["n"] if init["log"] else 0
            last = time.time()
            while True:
                HUB.wait(1.0)
                new = HUB.log_since(seen)
                if new:
                    seen = new[-1]["n"]
                    self._sse(new, "log")
                if time.time() - last >= 1.0:
                    last = time.time()
                    self._sse(HUB.tick(), "tick")
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_DELETE(self):
        path = self.path.split("?")[0].rstrip("/")
        if not key_allowed(self.headers, path or "/"):
            return self._unauthorized()
        if not origin_allowed(self.headers):
            return self._error(403, "cross-origin request (TRUSTED_ORIGINS lists origins to allow)", "permission_error")
        rid = path.removeprefix("/v1/responses/")
        if rid == path or not self.srv.responses.delete(rid):
            return self._error(404, "no such response", "not_found")
        self._json(200, {"id": rid, "object": "response", "deleted": True})

    def do_HEAD(self):
        self.send_response(200 if self.srv.engine.ready.is_set() or self.srv.engine.on_demand else 503)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        if not key_allowed(self.headers, self.path.split("?")[0].rstrip("/")):
            return self._unauthorized()
        if not origin_allowed(self.headers):
            self.close_connection = True  # (the body is not read)
            return self._error(403, "cross-origin request: a web page of another site cannot use this server "
                                    "(TRUSTED_ORIGINS lists origins to allow)", "permission_error")
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("the request body must be a JSON object")
        except (ValueError, json.JSONDecodeError) as e:
            return self._error(400, f"bad JSON: {e}")
        path = self.path.split("?")[0].rstrip("/")
        if DUMP_DIR:  # (debug: the requests as clients send them; a failed write does not fail the request)
            name = f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**9:09d}{path.replace('/', '_')}.json"
            try:
                d = pathlib.Path(DUMP_DIR)
                d.mkdir(parents=True, exist_ok=True)
                (d / name).write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
            except OSError as e:
                log(f"API_DUMP_DIR: {e}")
        routes = {"/v1/chat/completions": self.chat, "/v1/completions": self.completions, "/v1/responses": self.responses_api,
                  "/v1/messages": self.messages, "/v1/messages/count_tokens": self.count_tokens,
                  "/tokenize": self.tokenize, "/detokenize": self.detokenize, "/admin/concurrency": self.concurrency,
                  "/admin/engine": self.engine_control, "/admin/engine/plan": self.engine_plan,
                  "/admin/settings": self.settings_change}
        fn = routes.get(path)
        if fn is None:
            return self._error(404, "not found", "not_found")
        HUB.local.meta = request_meta(path, self.headers, body) if path in GENERATE else None
        entered = False
        try:
            if path in USE_MODEL:
                self.srv.enter(body.get("model"))
                entered = True
            self.srv.local.model_gen = self.srv.model_gen
            fn(body)
        except ApiError as e:
            HUB.http_error(path, e.code, str(e))
            self._error(e.code, str(e), e.kind, e.retry_after)
        except (AnthropicError, ValueError, KeyError, TypeError) as e:
            self._error(400, f"{type(e).__name__}: {e}" if not isinstance(e, (AnthropicError, ValueError)) else str(e))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, ClientGone):
            log(f"{path}: client disconnected")
            self.close_connection = True
        except Exception as e:  # noqa: BLE001 - report instead of dropping the connection
            traceback.print_exc()
            try:
                self._error(500, f"{type(e).__name__}: {e}", "api_error")
            except OSError:
                pass
        finally:
            if entered:
                self.srv.gate.leave()

    # ------------------------------------------------------------ OpenAI chat completions

    def chat(self, body):
        if (body.get("n") or 1) != 1:
            raise ApiError(400, "n > 1 is not supported")
        nlp = logprobs_of(body, chat=True)
        kwargs = template_kwargs(body, self.srv.thinking_default, self.srv.efforts, self.srv.profile_kwargs)
        thinking = kwargs.get("enable_thinking", True) is not False
        tools = body.get("tools") or None
        choice = tool_choice_of(body.get("tool_choice"), tools)
        parse_tools = tools is not None and choice[0] != "none"
        messages = normalize_messages(body.get("messages"))
        ids, images = self.srv.render(messages, tools, kwargs, body.get("mm_processor_kwargs"))
        left = self.srv.limit(len(ids))
        max_new = body.get("max_completion_tokens") or body.get("max_tokens") or self.srv.defaults.get("max_tokens") or left
        if max_new <= 0:
            raise ApiError(400, "max_tokens must be positive")
        stream = bool(body.get("stream"))
        keep = (lambda: self._keepalive_comment()) if stream else None
        grammar = self.srv.constrain(lambda: structured.chat_format(body), choice, tools, thinking,
                                     given=body.get("tools"), single=body.get("parallel_tool_calls") is False)
        sampling = dict(sampling_of(body, defaults=self.srv.defaults), logprobs=nlp, **token_controls_of(body, self.srv.vocab, min(max_new, left)),
                        **self.srv.budget(body, thinking))
        gen = Generation(self.srv, ids, min(max_new, left), sampling,
                         stops_of(body.get("stop")), images, self.connection, keep, None if grammar else self.srv.force(choice, thinking),
                         grammar, marked=True)
        parser = self.srv.parser(thinking, tools if parse_tools else None)
        rid, created, model = f"chatcmpl-{gen.rid[4:]}", int(time.time()), self._model(body)
        single_call = body.get("parallel_tool_calls") is False or choice[0] == "named"
        if stream:
            return self._chat_stream(gen, parser, rid, created, model, body, single_call)
        reasoning, content, calls = [], [], []
        for piece in gen:
            for kind, v in parser.feed(piece):
                (reasoning if kind == "reasoning" else content if kind == "content" else calls).append(v)
        for kind, v in parser.finish():
            (reasoning if kind == "reasoning" else content if kind == "content" else calls).append(v)
        if single_call:
            calls = calls[:1]
        lps = {"content": chat_logprobs(self.srv.tok, gen.take_logprobs())} if nlp >= 0 else None
        msg = {"role": "assistant", "content": "".join(content) or (None if calls else "")}
        if thinking:
            msg["reasoning_content"] = msg["reasoning"] = "".join(reasoning)
        finish = gen.finish
        if calls:
            msg["tool_calls"] = [openai_call(c) for c in calls]
            finish = "tool_calls"
        self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": model,
                         "choices": [{"index": 0, "message": msg, "finish_reason": finish, "logprobs": lps,
                                      "stop_reason": gen.stop_sequence}],
                         "usage": gen.usage, **gen.timing_fields})

    def _keepalive_comment(self):
        self.wfile.write(b": keep-alive\n\n")
        self.wfile.flush()

    def _chat_stream(self, gen, parser, rid, created, model, body, single_call):
        self._sse_start()

        want_lp = gen.sampling_logprobs >= 0
        pending = []  # logprobs of the text out of the generation the chunks have not carried yet

        def chunk(delta, finish=None, **extra):
            lps = None
            if want_lp:
                pending.extend(gen.take_logprobs())
                lps = {"content": chat_logprobs(self.srv.tok, pending)} if pending else None
                pending.clear()
            self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                       "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": lps}], **extra})

        chunk({"role": "assistant", "content": ""})
        ncalls = 0

        def send(events):
            nonlocal ncalls
            sent = False
            for kind, v in events:
                if kind == "reasoning":
                    chunk({"reasoning_content": v, "reasoning": v})
                elif kind == "content":
                    chunk({"content": v})
                elif not (single_call and ncalls):
                    chunk({"tool_calls": [openai_call(v, ncalls)]})
                    ncalls += 1
                else:
                    continue
                sent = True
            if want_lp and not sent:  # (text the parser holds or drops: its tokens still go out, as vLLM sends them)
                pending.extend(gen.take_logprobs())
                if pending:
                    chunk({})

        try:
            for piece in gen:
                send(parser.feed(piece))
            send(parser.finish())
        except ApiError as e:
            self._sse({"error": {"message": str(e), "type": e.kind, "code": e.code}})
            self.wfile.write(b"data: [DONE]\n\n")
            return
        include_usage = (body.get("stream_options") or {}).get("include_usage")  # (timings go on the last chunk)
        chunk({}, "tool_calls" if ncalls else gen.finish, **({} if include_usage else gen.timing_fields))
        if include_usage:
            self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                       "choices": [], "usage": gen.usage, **gen.timing_fields})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    # ------------------------------------------------------------ OpenAI completions

    def completions(self, body):
        prompt = body.get("prompt", "")
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], (str, list)):
            if len(prompt) != 1:
                raise ApiError(400, "only one prompt per request is supported")
            prompt = prompt[0]
        ids = token_ids_of(prompt, self.srv.vocab, "prompt") if isinstance(prompt, list) else self.srv.encode(prompt)
        if not ids:
            raise ApiError(400, "empty prompt")
        left = self.srv.limit(len(ids))
        max_new = min(body.get("max_tokens") or self.srv.defaults.get("max_tokens") or 16, left)
        stream = bool(body.get("stream"))
        nlp = logprobs_of(body, chat=False)
        grammar = self.srv.constrain(lambda: structured.chat_format(body), ("auto", None), None, False, raw=True)
        sampling = dict(sampling_of(body, defaults=self.srv.defaults), logprobs=nlp, **token_controls_of(body, self.srv.vocab, max_new))
        gen = Generation(self.srv, ids, max_new, sampling, stops_of(body.get("stop")),
                         None, self.connection, (lambda: self._keepalive_comment()) if stream else None, None, grammar)
        rid, created, model = f"cmpl-{gen.rid[4:]}", int(time.time()), self._model(body)
        lps = (lambda: completion_logprobs(self.srv.tok, gen.take_logprobs())) if nlp >= 0 else (lambda: None)
        if stream:
            self._sse_start()
            try:
                for piece in gen:
                    self._sse({"id": rid, "object": "text_completion", "created": created, "model": model,
                               "choices": [{"index": 0, "text": piece, "finish_reason": None, "logprobs": lps()}]})
            except ApiError as e:
                self._sse({"error": {"message": str(e), "type": e.kind, "code": e.code}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            include_usage = (body.get("stream_options") or {}).get("include_usage")
            self._sse({"id": rid, "object": "text_completion", "created": created, "model": model,
                       "choices": [{"index": 0, "text": "", "finish_reason": gen.finish, "logprobs": lps()}],
                       **({} if include_usage else gen.timing_fields)})
            if include_usage:
                self._sse({"id": rid, "object": "text_completion", "created": created, "model": model,
                           "choices": [], "usage": gen.usage, **gen.timing_fields})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        text = "".join(gen)
        self._json(200, {"id": rid, "object": "text_completion", "created": created, "model": model,
                         "choices": [{"index": 0, "text": text, "finish_reason": gen.finish, "logprobs": lps()}],
                         "usage": gen.usage, **gen.timing_fields})

    # ------------------------------------------------------------ Anthropic messages

    def _anthropic_prompt(self, body):
        messages, tools = anthropic_messages(body)
        kwargs = anthropic_template_kwargs(body, self.srv.thinking_default, self.srv.efforts, self.srv.profile_kwargs)
        ids, images = self.srv.render(normalize_messages(messages), tools, kwargs)
        return ids, images, tools, kwargs.get("enable_thinking", True) is not False

    def count_tokens(self, body):
        ids, _, _, _ = self._anthropic_prompt(body)
        self._json(200, {"input_tokens": len(ids)})

    def messages(self, body):
        if not isinstance(body.get("max_tokens"), int) or body["max_tokens"] <= 0:
            raise ApiError(400, "max_tokens: a positive integer is required")
        ids, images, tools, thinking = self._anthropic_prompt(body)
        left = self.srv.limit(len(ids), anthropic=True)
        tc = body.get("tool_choice") or {}
        choice = tool_choice_of(body.get("tool_choice"), tools)
        parse_tools = bool(tools) and choice[0] != "none"
        single_call = bool(tc.get("disable_parallel_tool_use")) or choice[0] == "named"
        stream = bool(body.get("stream"))
        keep = (lambda: self._sse({"type": "ping"}, "ping")) if stream else None
        grammar = self.srv.constrain(lambda: structured.anthropic_format(body), choice, tools, thinking,
                                     given=body.get("tools"), single=single_call)
        gen = Generation(self.srv, ids, min(body["max_tokens"], left),
                         dict(sampling_of(body, defaults=self.srv.defaults), **self.srv.budget(body, thinking, True)),
                         stops_of(body.get("stop_sequences")), images, self.connection, keep, None if grammar else self.srv.force(choice, thinking),
                         grammar, marked=True)
        parser = self.srv.parser(thinking, tools if parse_tools else None)
        mid, model = f"msg_{gen.rid[4:]}", self._model(body)
        omit = (body.get("thinking") or {}).get("display") == "omitted" if isinstance(body.get("thinking"), dict) else False

        def usage(final):
            u = {"input_tokens": len(ids) - (gen.cached if final else 0), "output_tokens": gen.tokens if final else 0,
                 "cache_creation_input_tokens": 0, "cache_read_input_tokens": gen.cached if final else 0}
            return u

        def stop_reason(ncalls):
            if ncalls:
                return "tool_use"
            if gen.stop_sequence is not None:
                return "stop_sequence"
            return STOP_REASON.get(gen.finish, "end_turn")

        if not stream:
            blocks, ncalls = [], 0
            for kind, v in [e for piece in gen for e in parser.feed(piece)] + parser.finish():
                if kind == "tool_call":
                    if single_call and ncalls:
                        continue
                    ncalls += 1
                    blocks.append({"type": "tool_use", "id": new_id("toolu_"), "name": v["name"], "input": v["arguments"]})
                    continue
                btype = "thinking" if kind == "reasoning" else "text"
                if blocks and blocks[-1]["type"] == btype:
                    blocks[-1][btype] += v
                else:
                    blocks.append({"type": btype, btype: v, **({"signature": ""} if btype == "thinking" else {})})
            if omit:
                for b in blocks:
                    if b["type"] == "thinking":
                        b["signature"], b["thinking"] = thinking_signature(b["thinking"]), ""
            self._json(200, {"id": mid, "type": "message", "role": "assistant", "model": model, "content": blocks,
                             "stop_reason": stop_reason(ncalls), "stop_sequence": gen.stop_sequence,
                             "usage": usage(True)})
            return

        self._sse_start()
        self._sse({"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": usage(False)}}, "message_start")
        state = {"index": -1, "type": None, "calls": 0, "thinking": ""}

        def close_block():
            if state["type"] == "thinking" and omit:
                self._sse({"type": "content_block_delta", "index": state["index"],
                           "delta": {"type": "signature_delta", "signature": thinking_signature(state["thinking"])}},
                          "content_block_delta")
            if state["type"] is not None:
                self._sse({"type": "content_block_stop", "index": state["index"]}, "content_block_stop")
                state["type"] = None

        def open_block(block):
            close_block()
            state["index"] += 1
            state["type"] = block["type"]
            self._sse({"type": "content_block_start", "index": state["index"], "content_block": block},
                      "content_block_start")

        def send(events):
            for kind, v in events:
                if kind == "tool_call":
                    if single_call and state["calls"]:
                        continue
                    state["calls"] += 1
                    open_block({"type": "tool_use", "id": new_id("toolu_"), "name": v["name"], "input": {}})
                    self._sse({"type": "content_block_delta", "index": state["index"],
                               "delta": {"type": "input_json_delta",
                                         "partial_json": json.dumps(v["arguments"], ensure_ascii=False)}},
                              "content_block_delta")
                    close_block()
                elif kind == "reasoning":
                    if state["type"] != "thinking":
                        open_block({"type": "thinking", "thinking": "", "signature": ""})
                        state["thinking"] = ""
                    state["thinking"] += v
                    if not omit:
                        self._sse({"type": "content_block_delta", "index": state["index"],
                                   "delta": {"type": "thinking_delta", "thinking": v}}, "content_block_delta")
                else:
                    if state["type"] != "text":
                        open_block({"type": "text", "text": ""})
                    self._sse({"type": "content_block_delta", "index": state["index"],
                               "delta": {"type": "text_delta", "text": v}}, "content_block_delta")

        try:
            for piece in gen:
                send(parser.feed(piece))
            send(parser.finish())
        except ApiError as e:
            self._sse({"type": "error", "error": {"type": "overloaded_error" if e.code == 503 else "api_error",
                                                  "message": str(e)}}, "error")
            return
        close_block()
        self._sse({"type": "message_delta", "delta": {"stop_reason": stop_reason(state["calls"]),
                                                      "stop_sequence": gen.stop_sequence},
                   "usage": usage(True)}, "message_delta")
        self._sse({"type": "message_stop"}, "message_stop")

    # ------------------------------------------------------------ OpenAI Responses API (Codex)

    def responses_api(self, body):  # (not "responses": that is the base class status table)
        if body.get("conversation"):
            raise ApiError(400, "conversation is not supported (previous_response_id is, or send the whole input)")
        previous, store = body.get("previous_response_id") or None, body.get("store") is not False
        items, new = self.srv.responses.input(body.get("input"), previous)
        body = dict(body, input=items)
        messages, tools, namespaces, custom = responses_messages(body)
        kwargs = responses_template_kwargs(body, self.srv.thinking_default, self.srv.efforts, self.srv.profile_kwargs)
        thinking = kwargs.get("enable_thinking", True) is not False
        ids, images = self.srv.render(normalize_messages(messages), tools, kwargs, body.get("mm_processor_kwargs"))
        left = self.srv.limit(len(ids))
        max_new = min(body.get("max_output_tokens") or self.srv.defaults.get("max_tokens") or left, left)
        choice = tool_choice_of(body.get("tool_choice"), tools)
        parse_tools = bool(tools) and choice[0] != "none"
        stream = bool(body.get("stream"))
        grammar = self.srv.constrain(lambda: structured.responses_format(body), choice, tools, thinking,
                                     given=body.get("tools"), single=body.get("parallel_tool_calls") is False)
        nlp = responses_logprobs_of(body)
        gen = Generation(self.srv, ids, max_new, dict(sampling_of(body, defaults=self.srv.defaults), logprobs=nlp,
                                                             **self.srv.budget(body, thinking)), (), images, self.connection,
                         (lambda: self._keepalive_comment()) if stream else None, None if grammar else self.srv.force(choice, thinking),
                         grammar, marked=True)
        parser = self.srv.parser(thinking, tools if parse_tools else None)
        resp = {"id": f"resp_{gen.rid[4:]}", "object": "response", "created_at": int(time.time()), "status": "in_progress",
                "model": self._model(body), "output": [], "instructions": body.get("instructions"),
                "parallel_tool_calls": body.get("parallel_tool_calls", True), "tool_choice": body.get("tool_choice", "auto"),
                "tools": body.get("tools") or [], "temperature": body.get("temperature"), "top_p": body.get("top_p"),
                "reasoning": body.get("reasoning"), "store": store, "previous_response_id": previous, "text": body.get("text"),
                "max_output_tokens": body.get("max_output_tokens"), "top_logprobs": body.get("top_logprobs") or 0, "usage": None, "error": None,
                "incomplete_details": None, "metadata": body.get("metadata") or {}}
        out = ResponsesOut(self._sse if stream else None, "reasoning.encrypted_content" in (body.get("include") or []),
                           namespaces, custom, body.get("parallel_tool_calls") is False or choice[0] == "named",
                           (lambda: chat_logprobs(self.srv.tok, gen.take_logprobs())) if nlp >= 0 else None)
        if stream:
            self._sse_start()
            out.ev("response.created", response=resp)
            out.ev("response.in_progress", response=resp)
        try:
            for piece in gen:
                out.feed(parser.feed(piece))
            out.feed(parser.finish())
        except ApiError as e:
            if not stream:
                raise
            out.ev("response.failed", response=dict(resp, status="failed", error={"code": "server_error", "message": str(e)}))
            return
        out.close()
        done = gen.finish == "length" and not out.ncalls
        resp.update(output=out.items, status="incomplete" if done else "completed",
                    incomplete_details={"reason": "max_output_tokens"} if done else None,
                    usage={"input_tokens": len(ids), "input_tokens_details": {"cached_tokens": gen.cached},
                           "output_tokens": gen.tokens, "output_tokens_details": {"reasoning_tokens": out.reasoning_tokens(self.srv)},
                           "total_tokens": len(ids) + gen.tokens})
        if store:  # (before the client has it: its next request may follow at once)
            self.srv.responses.add(dict(resp), new, previous)
        if stream:
            out.ev("response.incomplete" if done else "response.completed", response=resp)
            self.wfile.flush()
        else:
            text = "".join(c.get("text", "") for it in out.items if it["type"] == "message" for c in it["content"])
            self._json(200, dict(resp, output_text=text))

    # ------------------------------------------------------------ tokenizer endpoints (vLLM)

    def concurrency(self, body):
        """Admission settings (P7-14): target_seqs (1 .. MAX_SEQS), min_seq_tps (0: off), admit_kv, kv_reserve."""
        least = {"target_seqs": 1, "min_seq_tps": 0, "kv_reserve": 0}  # (admit_kv: a boolean)
        for k, v in body.items():
            if k == "admit_kv":
                ok = isinstance(v, bool)
            elif k in least:
                ok = isinstance(v, (int, float)) and not isinstance(v, bool) and v >= least[k]
                ok = ok and (k == "min_seq_tps" or float(v).is_integer())
            else:
                raise ApiError(400, f"unknown setting {k!r} (settings: admit_kv, {', '.join(least)})")
            if not ok:
                raise ApiError(400, f"{k}: bad value {v!r}")
        changes = {k: int(v) if k in ("target_seqs", "kv_reserve") else v for k, v in body.items()}
        self._json(200, self.srv.engine.configure(changes))

    def engine_settings(self):
        """GET /admin/engine: the state, the settings of the running engine and of the next start, the weights, and the
        variables that would keep what changed since the server started."""
        eng, launch = self.srv.engine, self.srv.launch
        (device, source) = HUB.plan_device()
        running = eng.cfg.get("settings") if eng.state() != "stopped" else None
        return {"state": eng.state(), "unloaded": eng.on_demand == "unloaded", "idle_unload_s": eng.idle_unload,
                "profile": self.srv.resolved.profile if self.srv.resolved else None, "switched": self.srv.switched,
                "profile_note": next((n.removeprefix("profile: ") for n in (self.srv.resolved.notes if self.srv.resolved else ())
                                      if n.startswith("profile: ")), None),
                "model_switch": bool(self.srv.setting("server.model_switch")),
                "model_switch_idle_s": self.srv.setting("server.model_switch_idle_s"),
                **self.profile_info(),
                "at_start": launch.at_start, "config_keys": CONFIG_KEYS,
                "refused": eng.refused[1] if eng.refused else None,
                "running": running, "settings": launch.settings,
                "quality_mode": bool(catalog.models().get(launch.model, {}).get("quality_mode")),
                "weights": launch.weights_choices(), "device": {"free": device[0], "total": device[1], "source": source}
                if device else None}

    def settings_change(self, body):
        """POST /admin/settings {profile, values: {key: value or null}, server: {name: value or null}, reset}: settings of
        the running server only (Reconciler.change): no file is written (the configurator does that), and they end when
        the files change or the server restarts. Applied at once, or by an engine restart when the running requests
        finish. null: as if the files had no value; reset: back to the files' settings. Needs Content-Type:
        application/json."""
        if self.headers.get_content_type() != "application/json":
            raise ApiError(415, "send the settings as JSON (Content-Type: application/json)")
        if unknown := sorted(set(body) - {"profile", "values", "server", "reset"}):
            raise ApiError(400, f"{unknown[0]}: not one of profile, values, server and reset (the server does not write the "
                                "settings files: the configurator does)")
        values, server, profile = body.get("values") or {}, body.get("server") or {}, body.get("profile")
        if not isinstance(values, dict) or not isinstance(server, dict) or not isinstance(profile, (str, type(None))):
            raise ApiError(400, "values and server: objects; profile: a name")
        if self.srv.settings_watch is None:
            raise ApiError(503, "the server is starting", "overloaded_error")
        try:
            out = self.srv.settings_watch.change(profile, values, {k if k.startswith("server.") else f"server.{k}": v for k, v in server.items()},
                                                 body.get("reset") is True)
        except config.ConfigError as e:
            raise ApiError(400, str(e)) from None
        self._json(200, dict(out, **{k: v for k, v in self.srv.settings_watch.state()["settings"].items()
                                     if k in ("temporary", "pending", "waiting")}))

    def profile_info(self):
        """For the stats page: the profiles, the settings file, and the state of following it (reconcile.py)."""
        if self.srv.resolved is None:
            return {}
        try:
            listed = [{k: e.get(k) for k in ("name", "description", "source", "family", "error")}
                      for e in self.srv.environ.config().profiles()]
        except config.ConfigError:
            listed = []
        watch = self.srv.settings_watch
        return {"profiles": listed, "families": config.FAMILY_NAMES, "file": str(config.user_path()),
                "settings_state": watch.state()["settings"] if watch else None}

    def config_settings(self):
        """GET /admin/config: the profiles, and the settings the server started with and where each came from."""
        try:
            listed = (self.srv.environ.config() if self.srv.environ else config.Config()).profiles()
        except config.ConfigError as e:
            listed = {"error": str(e)}
        watch = self.srv.settings_watch
        return {"file": str(config.user_path()), "profiles": listed,
                "settings_state": watch.state()["settings"] if watch else None,
                **(self.srv.resolved.as_json() if self.srv.resolved else {})}

    def engine_plan(self, body):
        """{"settings": {...}} (changes to the next start's settings): their memory plan and, for each setting, the
        plans of its other values."""
        settings = body.get("settings") or {}
        if not isinstance(settings, dict):
            raise ApiError(400, "settings: an object")
        device, source = HUB.plan_device()
        if device is None:
            raise ApiError(503, "the device's memory is unknown (no NVML and no engine started yet)", "overloaded_error")
        self._json(200, self.srv.launch.plan_answer(settings, device, source))

    def engine_control(self, body):
        """{"action": "start" | "stop" | "restart"}: the engine process with the settings it has (stop frees its VRAM;
        requests in flight fail with 503). Settings: POST /admin/settings, and the files.
        {"action": "switch", "profile": NAME, "force": false}: loads another profile without writing it to the file, as
        a request that names it does (503 while the model is in use; force: requests in flight fail).
        Needs Content-Type: application/json, so that a web page cannot send it with a plain form."""
        if self.headers.get_content_type() != "application/json":
            raise ApiError(415, "send the action as JSON (Content-Type: application/json)")
        action = body.get("action")
        if action == "switch":
            name = body.get("profile")
            if not isinstance(name, str) or not name:
                raise ApiError(400, "profile: the name of the profile to load")
            self.srv.enter(None, profile=name, force=body.get("force") is True)
            self.srv.gate.leave()
            return self._json(200, {"state": self.srv.engine.state(), "profile": name, "settings": self.srv.launch.settings})
        if action not in ("start", "stop", "restart"):
            raise ApiError(400, "action: start, stop, restart or switch")
        if "settings" in body or "profile" in body:
            raise ApiError(400, "settings: POST /admin/settings (the running server), or the configurator (the settings files)")
        HUB.add_log("admin", None, f"engine {action} requested", level="warn" if action != "start" else "info")
        self._json(200, {"state": self.srv.engine.control(action), "settings": self.srv.launch.settings})

    def tokenize(self, body):
        if "messages" in body:
            kwargs = template_kwargs(body, self.srv.thinking_default, self.srv.efforts, self.srv.profile_kwargs)
            ids, _ = self.srv.render(normalize_messages(body["messages"]), body.get("tools"), kwargs,
                                     body.get("mm_processor_kwargs"))
        else:
            ids = self.srv.encode(body.get("prompt", ""))
        self._json(200, {"tokens": ids, "count": len(ids), "max_model_len": self.srv.max_tokens})

    def detokenize(self, body):
        with self.srv.tok_lock:
            text = self.srv.tok.decode(token_ids_of(body.get("tokens") or [], self.srv.vocab, "tokens"))
        self._json(200, {"prompt": text})


class ResponsesOut:
    """Output items of a Responses API answer from the parser's events, with the streaming events (sse: None
    for a non-streaming answer). Reasoning goes out as reasoning_text (and, when the client asks for
    `reasoning.encrypted_content`, also in it, so that it comes back with the next request).

    take_lps (None: no logprobs) gives the logprobs entries of the generation's text out since the last call. The
    tokens out since the last events go with the events' first message text when they have some, else (reasoning, a
    tool call, held text) they are dropped: output_text.logprobs has the tokens of the message's text (and of markup
    out in the same piece, like </think> before it), not those of the reasoning or the tool calls."""

    def __init__(self, sse, encrypted, namespaces, custom, single_call, take_lps=None):
        self.sse, self.encrypted, self.namespaces, self.custom, self.single = sse, encrypted, namespaces, custom, single_call
        self.items, self.cur, self.seq, self.ncalls = [], None, 0, 0
        self.take_lps, self.pending = take_lps, []

    @staticmethod
    def _stream_lps(entries):
        """The streaming events' form (no bytes, as vLLM and OpenAI send them)."""
        return [{"token": e["token"], "logprob": e["logprob"],
                 "top_logprobs": [{"token": t["token"], "logprob": t["logprob"]} for t in e["top_logprobs"]]}
                for e in entries]

    def ev(self, kind, **kw):
        if self.sse:
            self.sse({"type": kind, "sequence_number": self.seq, **kw}, kind)
            self.seq += 1

    def _public(self, item):
        return {k: v for k, v in item.items() if not k.startswith("_")}

    def _open(self, item):
        self.close()
        self.items.append(item)
        self.cur = item
        self.ev("response.output_item.added", output_index=len(self.items) - 1, item=self._public(item))

    def close(self):
        it, idx = self.cur, len(self.items) - 1
        if it is None:
            return
        text, lps = it.pop("_text"), it.pop("_lps", [])
        if it["type"] == "reasoning":
            it["content"] = [{"type": "reasoning_text", "text": text}]
            if self.encrypted:
                it["encrypted_content"] = thinking_signature(text)
            self.ev("response.reasoning_text.done", item_id=it["id"], output_index=idx, content_index=0, text=text)
        else:
            part = {"type": "output_text", "text": text, "annotations": [], "logprobs": lps}
            self.ev("response.output_text.done", item_id=it["id"], output_index=idx, content_index=0, text=text,
                    logprobs=self._stream_lps(lps))
            self.ev("response.content_part.done", item_id=it["id"], output_index=idx, content_index=0, part=part)
            it["content"], it["status"] = [part], "completed"
        self.ev("response.output_item.done", output_index=idx, item=it)
        self.cur = None

    def feed(self, events):
        if self.take_lps:
            self.pending.extend(self.take_lps())
            if not any(kind == "content" for kind, _ in events):
                self.pending = []
        for kind, v in events:
            if kind == "reasoning":
                if self.cur is None or self.cur["type"] != "reasoning":
                    self._open({"type": "reasoning", "id": new_id("rs_"), "summary": [], "_text": ""})
                self.cur["_text"] += v
                self.ev("response.reasoning_text.delta", item_id=self.cur["id"], output_index=len(self.items) - 1,
                        content_index=0, delta=v)
            elif kind == "content":
                if self.cur is None or self.cur["type"] != "message":
                    self._open({"type": "message", "id": new_id("msg_"), "role": "assistant", "status": "in_progress",
                                "content": [], "_text": ""})
                    self.ev("response.content_part.added", item_id=self.cur["id"], output_index=len(self.items) - 1,
                            content_index=0, part={"type": "output_text", "text": "", "annotations": [], "logprobs": []})
                self.cur["_text"] += v
                lps, self.pending = self.pending, []
                self.cur.setdefault("_lps", []).extend(lps)
                self.ev("response.output_text.delta", item_id=self.cur["id"], output_index=len(self.items) - 1,
                        content_index=0, delta=v, logprobs=self._stream_lps(lps))
            elif not (self.single and self.ncalls):
                self.close()
                self.ncalls += 1
                name, args = v["name"], v["arguments"]
                idx = len(self.items)
                if name in self.custom:
                    text = args.get("input", "") if isinstance(args, dict) else str(args)
                    item = {"type": "custom_tool_call", "id": new_id("ctc_"), "call_id": new_id("call_"), "name": name,
                            "input": text, "status": "completed"}
                    self.items.append(item)
                    self.ev("response.output_item.added", output_index=idx, item=dict(item, input="", status="in_progress"))
                    self.ev("response.custom_tool_call_input.delta", item_id=item["id"], output_index=idx, delta=text)
                    self.ev("response.custom_tool_call_input.done", item_id=item["id"], output_index=idx, input=text)
                else:
                    arguments = json.dumps(args, ensure_ascii=False)
                    item = {"type": "function_call", "id": new_id("fc_"), "call_id": new_id("call_"), "name": name,
                            "arguments": arguments, "status": "completed"}
                    if name in self.namespaces:
                        item["namespace"] = self.namespaces[name]
                    self.items.append(item)
                    self.ev("response.output_item.added", output_index=idx, item=dict(item, arguments="", status="in_progress"))
                    self.ev("response.function_call_arguments.delta", item_id=item["id"], output_index=idx, delta=arguments)
                    self.ev("response.function_call_arguments.done", item_id=item["id"], output_index=idx, arguments=arguments)
                self.ev("response.output_item.done", output_index=idx, item=item)

    def reasoning_tokens(self, srv):
        text = "".join(c["text"] for it in self.items if it["type"] == "reasoning" for c in it.get("content", []))
        return len(srv.encode(text)) if text else 0


START_TIME = time.time()


def load_config():
    """Applies the global settings and the profile (config.py) to this process's environment, before anything reads
    it; returns (the config.Environ, the resolved settings, whether they are the last-good copy's). A file with an
    error: the copy of the settings that last applied (reconcile.py), else exit."""
    environ = config.Environ()
    try:
        resolved, from_copy = config.Config().resolve(), False
    except config.ConfigError as e:
        good = reconcile.last_good(config.user_path())
        if good is None:
            sys.exit(f"settings: {e}")
        try:
            resolved, from_copy = config.Config(path=good).resolve(), True
        except config.ConfigError:
            sys.exit(f"settings: {e}")
        log(f"settings: {e}; starting with the last settings that applied ({good})")
    environ.apply(resolved)
    return environ, resolved, from_copy


class SetupError(Exception):
    pass


def setup_error(e, prefix=""):
    """The SetupError of a model that cannot be served; for missing files, with the way to get them without a terminal."""
    hint = " - or in the configurator: open the preset in Settings, which downloads or prepares what is missing" if isinstance(e, FileNotFoundError) else ""
    return SetupError(f"{prefix}{e}{hint}")


def model_setup(cli=None):
    """The server's state for the model of the settings in the environment (load_config, a profile switch): the
    tokenizer, the start settings (launch.Launch) and the engine's configuration, as a namespace. cli: the command
    line (the first start; its options win over the variables). Sets the engine's derived variables
    (set_engine_env). Raises SetupError when the weights cannot be served."""
    import types

    from tokenizer import Tokenizer, fingerprint

    env = os.environ.get

    def opt(name, var, conv, default):
        v = getattr(cli, name, None)
        if v is not None:
            return v
        text = env(var)
        return conv(text) if text else default

    weights = opt("weights", "WEIGHTS", str, "gdnfp4")
    try:
        model = model_of(weights)
        path = model_dir(weights)  # (the tokenizer: other weights of the start settings must have the same)
    except (FileNotFoundError, ValueError) as e:
        raise setup_error(e, f"WEIGHTS={weights}: ") from None
    if why := gguf_check(weights):
        raise SetupError(f"WEIGHTS={weights}: {why}")
    tok = Tokenizer(path, template=template_of(weights))
    if tok.template_note:
        log(tok.template_note)
    derived = []
    try:
        derived = set_engine_env(ROOT)
        base = {"prefill_chunk": opt("prefill_chunk", "PREFILL_CHUNK", int, None),
                "min_seq_tps": opt("min_seq_tps", "MIN_SEQ_TPS", float, 0.0),
                "admit_kv": bool(opt("admit_kv", "ADMIT_KV", int, 1)), "kv_reserve": opt("kv_reserve", "KV_RESERVE_TOKENS", int, 4096),
                "decode_share": opt("decode_share", "DECODE_SHARE", float, 0.5),
                "quantum_ms": opt("quantum_ms", "SCHED_QUANTUM_MS", float, 50.0),
                "batch_decode": bool(opt("batch_decode", "BATCH_DECODE", int, 1)), **model.turns(tok), "breaks": tok.paragraph_breaks(),
                "engine_python": str(ROOT / "engine/python"), "tokenizer": str(pathlib.Path(path) / "tokenizer.json")}
        # Images by default with the vision tower in pinned host memory (no KV pool cost); the library default is off.
        spec_set = opt("spec", "SPEC", str, None)
        spec = spec_set or default_spec_of(weights)
        max_tokens = opt("max_tokens", "MAX_TOKENS", int, model.defaults["engine.max_tokens"])
        max_seqs = opt("max_seqs", "MAX_SEQS", int, 0)
        launch = Launch(base, dict(env_settings(), weights=weights,
                                   kv_dtype=opt("kv_dtype", "KV_DTYPE", str, None) or model.defaults["engine.kv_dtype"], spec=spec,
                                   max_seqs=max(1, min(max_seqs or model.defaults["engine.max_seqs"], model.max_seqs)),
                                   max_tokens=max_tokens),
                        tokenizer=fingerprint(path))
        cfg = launch.config(launch.settings)
    except (ValueError, FileNotFoundError) as e:
        for k in derived:
            os.environ.pop(k, None)
        raise setup_error(e) from None
    note = None if spec_set or os.environ.get("QJET_DRAFT_MODEL") else model.spec_note(spec)
    return types.SimpleNamespace(weights=weights, tok=tok, launch=launch, cfg=cfg, max_tokens=max_tokens,
                                 note=note, derived=derived)


def setup_from_copy(args, environ, error, from_copy):
    """The settings files name weights the server cannot serve (not downloaded yet, deleted): the model of the last
    settings that applied (reconcile.py's copy), whose change then waits for the files; else exit with the error."""
    good = None if from_copy else reconcile.last_good(config.user_path())
    if good is None:
        sys.exit(str(error))
    try:
        resolved = config.Config(environ=environ.own, path=good).resolve()  # (not the failed settings' variables)
        environ.apply(resolved)
        m = model_setup(args)
    except (config.ConfigError, SetupError):
        sys.exit(str(error))
    log(f"settings: {error}; starting with the last settings that applied ({good})")
    m.resolved = resolved
    return m


RESTART_EXIT = 75  # (Windows: the exit code that asks the launcher to start the server again, for new settings)
SCHEDULER_KEYS = {"scheduler.admit_kv": "admit_kv", "scheduler.kv_reserve_tokens": "kv_reserve",
                  "scheduler.min_seq_tps": "min_seq_tps"}
SCHEDULER_DEFAULTS = {"admit_kv": True, "kv_reserve": 4096, "min_seq_tps": 0.0}  # (model_setup's)


def follow_settings(srv, http_server, args, from_copy):
    """Applies changes of the settings files while the server runs (reconcile.py)."""
    engine = srv.engine

    def apply_now(new, keys):
        global API_KEY, MODEL_NAME
        srv.environ.apply(new)
        API_KEY = new.values.get("server.api_key") or None
        if "server.idle_unload_s" in keys:  # (else --idle-unload's stays)
            engine.idle_unload_at_start = float(new.values.get("server.idle_unload_s") or 0)
            engine.set_idle_unload(engine.idle_unload_at_start)
        sched = {SCHEDULER_KEYS[k]: new.values.get(k) for k in SCHEDULER_KEYS if k in keys}
        sched = {k: SCHEDULER_DEFAULTS[k] if v is None else v for k, v in sched.items()}
        if sched:
            engine.cfg.update(sched)  # (first: an engine that gets ready now compares with it)
            if engine.ready.is_set():
                engine.configure(sched)
        srv.defaults = dict(DEFAULTS, **{k: v for k, v in new.request_defaults().items() if v is not None})
        srv.resolved = new
        MODEL_NAME = new.model_id

    def switch(new):
        srv.switch_profile(new.profile, "save" if engine.state() == "stopped" else "restart")

    def switched(*new):
        """The profile a request switched to (None: the settings file's); with an argument, sets it."""
        if new:
            srv.switched = new[0]
        return srv.switched

    def idle():
        if srv.gate.switching():
            return False
        with engine.lock:
            return not engine.handles

    def restart_server():
        log("restarting the server for its new settings")
        engine.stopping = True
        engine.stop()
        http_server.server_close()
        if os.name == "nt":  # (execve is a new process there: the tray app and start.cmd start the server again)
            sys.stdout.flush()
            os._exit(RESTART_EXIT)
        # (the environment the server started with: the variables the files set would win over the new files)
        os.execve(sys.executable, [sys.executable] + sys.argv, dict(srv.environ.own))

    def servable(new):
        """Why a server restart for new settings would not start (weights that are not downloaded), else None; the
        change then waits instead of restarting into last-good again and again. Another models folder: not checked."""
        if (new.values.get("server.hf_home") or None) != (srv.resolved.values.get("server.hf_home") or None):
            return None
        weights = new.values.get("model.weights") or "gdnfp4"
        try:
            model_dir(weights)
        except (FileNotFoundError, ValueError) as e:
            return f"model.weights={weights}: {e}"
        return None

    def status():
        r = srv.resolved
        return {"state": engine.state(), "unloaded": engine.on_demand == "unloaded", "model": MODEL_NAME,
                "profile": r.profile if r else None, "switched": srv.switched, "host": args.host, "port": args.port, "api_key": bool(API_KEY)}

    def log_both(text, level):
        log(text)
        HUB.add_log("admin", None, text, level=level)

    rec = reconcile.Reconciler(config.user_path(), srv.environ, {
        "resolved": lambda: srv.resolved, "apply_now": apply_now, "switch": switch, "idle": idle, "switched": switched,
        "restart_server": restart_server, "servable": servable, "status": status, "log": log_both}, from_copy=from_copy)
    if not from_copy:
        try:
            reconcile.snapshot(config.user_path(), srv.resolved.profile)
        except OSError as e:
            log(f"settings: the copy in {reconcile.state_dir(config.user_path())} failed: {e}")
    srv.settings_watch = rec
    rec.write_state(force=True)
    rec.start()


def main():
    global DUMP_DIR, MODEL_NAME, API_KEY
    environ, resolved, from_copy = load_config()
    DUMP_DIR = os.environ.get("API_DUMP_DIR")
    API_KEY = os.environ.get("QJET_API_KEY") or None
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    env = os.environ.get
    ap.add_argument("--host", default=env("HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(env("PORT", 8000)))
    # (these default to the settings: the files and the variables, config.py; a profile switch drops them)
    ap.add_argument("--max-tokens", type=int, help="context limit of one request (MAX_TOKENS)")
    ap.add_argument("--prefill-chunk", type=int, help="PREFILL_CHUNK")
    ap.add_argument("--kv-dtype", choices=["bf16", "fp16", "fp8", "int8", "nvfp4", "fp8k_nvfp4v"],
                    help="default: nvfp4, int8 for Muse Glimmer, fp8 for the other models (fp16: Qwen4-35B-A3B only, which has no bf16)")
    ap.add_argument("--spec", choices=["dspine", "dflash2", "mtp", "none"],
                    help="the draft model (default: DSpine; Qwen4-35B-A3B: on, its drafter is QWEN4_SPEC's)")
    ap.add_argument("--weights",
                    help="gdnfp4 (default): GDN projections in NVFP4, attention FP8 (Phase Q, scripts/build-gdnfp4.sh); nvidia: "
                         "FP8 GDN / attention projections; quasar: every linear in NVFP4; ORG/NAME[@REVISION] of a checkpoint; "
                         "a GGUF as llama.cpp names it (ORG/NAME[@REVISION]:QUANT or a .gguf file); or a model directory")
    ap.add_argument("--max-seqs", type=int,
                    help="requests the engine can run at once (1..8; default 8, with Qwen4-35B-A3B 4); fewer run "
                         "while the KV pool is short")
    ap.add_argument("--min-seq-tps", type=float, help="start another request only if each one keeps this many tok/s (0: off)")
    ap.add_argument("--admit-kv", type=int,
                    help="1: a request waits until the KV pool has room for it (instead of suspending one later)")
    ap.add_argument("--kv-reserve", type=int, help="tokens of output per request the KV admission keeps room for")
    ap.add_argument("--decode-share", type=float, help="decode time given to running requests per second of prefill")
    ap.add_argument("--quantum-ms", type=float, help="decode turn of a request when several decode")
    ap.add_argument("--batch-decode", type=int,
                    help="1: requests in decode step together (batched speculative steps); 0: they take turns")
    ap.add_argument("--idle-unload", type=float, default=float(env("ENGINE_IDLE_UNLOAD_S") or 0),
                    help="stop the engine after this many seconds without a request, freeing its VRAM; the next "
                         "request loads it again (0: off, the engine stays ready)")
    args = ap.parse_args()
    try:
        m = model_setup(args)
    except SetupError as e:
        m = setup_from_copy(args, environ, e, from_copy)
        resolved, from_copy = m.resolved, True
    MODEL_NAME = resolved.model_id
    launch = m.launch
    HUB.start()
    if m.note:
        log(m.note)
        HUB.add_log("admin", None, m.note, level="warn")
    engine = EngineClient(m.cfg, autostart=env("ENGINE_AUTOSTART", "1") != "0",
                          idle_unload=max(0.0, args.idle_unload))
    HUB.engine_idle = engine.idle_state
    Handler.srv = Server(engine, m.tok, m.max_tokens, launch)
    Handler.srv.environ, Handler.srv.resolved, Handler.srv.derived = environ, resolved, m.derived
    Handler.srv.defaults = dict(DEFAULTS, **{k: v for k, v in resolved.request_defaults().items() if v is not None})
    log(f"settings: profile {resolved.profile}, "
        f"file {config.user_path()}" + "".join(f"; {n}" for n in resolved.notes))
    server = HTTPServer((args.host, args.port), Handler)

    def stop(*_):
        log("stopping")
        engine.stopping = True
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    follow_settings(Handler.srv, server, args, from_copy)
    log(f"serving {MODEL_NAME} on {args.host}:{args.port}{' with an API key' if API_KEY else ''} (the engine {'is loading' if engine.wanted else 'is not loaded'})")
    server.serve_forever()
    engine.stop()


if __name__ == "__main__":
    main()
