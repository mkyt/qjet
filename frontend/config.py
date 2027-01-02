"""Settings of QJet: the global settings and the profiles (TOML), the environment, and the schema of both.

A setting comes from, the later winning:
  1. the built-in default (by model family: Qwen3.8-27B "qwen3_5", Qwen4-35B-A3B "qwen4_moe"); in the Windows package,
     its package.toml (the defaults of the package: [server], and [launcher.NAME] for QJET_LAUNCHER=NAME),
  2. the global settings ([server] of the user's file),
  3. the profile: a file NAME.toml, shipped in frontend/profiles/ or the user's own in profiles/ next to the user's
     file; a profile has all its settings in its file (the rest are the built-in defaults),
  4. the environment (a variable that is set and not empty),
  5. temporary settings of the running server (the stats page, POST /admin/settings; Reconciler.change): in memory
     only, until the files change or the server restarts; they do not go over the environment,
  6. for [request_defaults] only: what a request sends (a table such as chat_template_kwargs key by key).

The user's file is QJET_CONFIG, by default config/qjet.toml in the checkout (the Windows package: qjet.toml next to
the program), and the user's profiles are in the folder profiles/ next to it (a profile is shared as its file:
`export` and `import`). A relative server.hf_home is from the folder of that file. The server always runs a profile:
the one chosen (QJET_PROFILE, or `profile` in the user's file), else the shipped one for the model and format of
WEIGHTS, else Qwen3.8-27B's. A profile's name is also its model's id in the API (Config.ids).
The files of older versions ([profiles.NAME] in the user's file, `extends`, a settings.ini) are rewritten by the
updates (migrate_config.py), not read here.

The server applies the resolved settings to its environment (apply_environ): the code reads the variables, as it
always has, and the engine process inherits them. Built-in defaults are not written there: unset variables keep
their meaning in the code (e.g. IMAGE_TOKENS: what the prefill chunk needs); the schema documents them, and the tests
check that it says what the code does.

Command line (the tray app and start.cmd use it too; --json for machines):
  python frontend/config.py show [--profile NAME]   the resolved settings and where each comes from
  python frontend/config.py list                    the profiles
  python frontend/config.py env [--profile NAME]    the variables the server would set (NAME=VALUE lines)
  python frontend/config.py set KEY VALUE [--profile NAME]   write a value into the user's file or one of the user's
                                                    profiles (unset: --unset; a shipped profile: copy it first)
  python frontend/config.py copy NAME NEW            a profile of the user's, NEW, with the settings of NAME
  python frontend/config.py export NAME             a profile's file, to share it (on standard output)
  python frontend/config.py import FILE [--name NAME] [--allow-env] [--replace]   a profile from a file into profiles/
                                                    (--allow-env: one with an [env] table, variables for the engine)
  python frontend/config.py vars [--profile NAME]   by variable: value, source, profiles (the tray app)
  python frontend/config.py schema                  the settings as Markdown tables (docs/configuration.md)
"""

import argparse
import difflib
import hashlib
import json
import os
import pathlib
import re
import sys
import tomllib

# (the Windows package's Python does not put a script's own directory there: its ._pth file)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import models  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "frontend/profiles"
PACKAGE_FILE = ROOT / "package.toml"  # (the Windows package's defaults; none in a checkout)
FAMILIES = tuple(m.family for m in models.ALL)
QWEN4 = "qwen4_moe"  # (the settings only it has)
FAMILY_NAMES = {m.family: m.name for m in models.ALL}


class ConfigError(ValueError):
    pass


class Setting:
    """One setting: its TOML key (section.name), its variable, its type and built-in default (a value, or {family:
    value}; None: unset, the code decides), what a change takes (now: at once; engine: an
    engine restart; server: a server restart) and a line of documentation."""

    def __init__(self, key, env, kind, default=None, apply="engine", doc="", choices=None, lo=None, hi=None,
                 family=None, auto=None):
        self.key, self.env, self.kind, self.default, self.apply, self.doc = key, env, kind, default, apply, doc
        self.choices, self.lo, self.hi = choices, lo, hi
        self.families = (family,) if isinstance(family, str) else family  # the models it is for (None: all)
        self.auto = auto  # what an unset value means, for the documentation (default None)
        self.section, self.name = key.split(".", 1) if "." in key else ("", key)

    def default_for(self, family):
        if isinstance(self.default, dict):
            return self.default.get(family, self.default.get("qwen3_5"))
        return self.default

    def check(self, value, where):
        """The value in its type; ConfigError names `where` and what is expected."""
        k = self.kind
        if value is None:
            return None
        bad = ConfigError(f"{where}: {self.expects()}, got {value!r}")
        if k == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, int) and value in (0, 1):
                return bool(value)
            raise bad
        if k == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                if isinstance(value, float) and value.is_integer():
                    value = int(value)
                else:
                    raise bad
        elif k == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise bad
            value = float(value)
        elif k in ("str", "choice"):
            if not isinstance(value, str):
                raise bad
            if k == "choice" and value not in self.choices:
                raise bad
        elif k == "list":
            if isinstance(value, str):
                value = [v.strip() for v in value.split(",") if v.strip()]
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise bad
        elif k == "table":
            if not isinstance(value, dict):
                raise bad
        if k in ("int", "float") and ((self.lo is not None and value < self.lo) or (self.hi is not None and value > self.hi)):
            raise bad
        return value

    def expects(self):
        k = self.kind
        if k == "choice":
            return "one of " + ", ".join(repr(c) for c in self.choices)
        rng = ""
        if self.lo is not None or self.hi is not None:
            lo = "" if self.lo is None else f"{self.lo:g}"
            hi = "" if self.hi is None else f"{self.hi:g}"
            rng = f" from {lo} to {hi}" if lo and hi else f" >= {lo}" if lo else f" <= {hi}"
        return {"bool": "true or false", "int": "an integer", "float": "a number", "str": "a string",
                "list": "a list of strings", "table": "a table"}[k] + rng

    def to_env(self, value):
        """The variable's text for a value (None: unset)."""
        if value is None:
            return None
        if self.kind == "bool":
            return "1" if value else "0"
        if self.kind == "float":
            return f"{value:g}"
        if self.kind == "list":
            return ",".join(value)
        return str(value)

    def from_env(self, text):
        """A value from the variable's text (as the code reads it); ConfigError when it does not parse."""
        k = self.kind
        try:
            if k == "bool":
                return text.strip() not in ("0", "false", "False", "off")
            if k == "int":
                return int(text)
            if k == "float":
                return float(text)
            if k == "list":
                return [v.strip() for v in text.split(",") if v.strip()]
        except ValueError:
            raise ConfigError(f"{self.env}={text!r}: {self.expects()}") from None
        return text


S = Setting
KV_DTYPES = ("nvfp4", "fp8k_nvfp4v", "fp8", "int8", "bf16", "fp16")  # (by family: launch.choices_of, catalog kv_dtypes)
SCHEMA = [
    # ---- global: the server and the machine
    S("profile", "QJET_PROFILE", "str", None, "engine", "The profile the engine starts with",
      auto="the shipped one for the model and format of `WEIGHTS`, else `qwen3.8-27b-nvfp4`"),
    S("server.host", "HOST", "str", None, "server", "Address to listen on (0.0.0.0: the network; /admin has no "
      "authentication). With Docker, the address published on the host: set it in .env", auto="0.0.0.0 run directly; "
      "127.0.0.1 with Docker and the Windows package"),
    S("server.port", "PORT", "int", 8000, "server", "Port of the API and the web UI (Docker: set it in .env)", lo=1, hi=65535),
    S("server.hf_home", "HF_HOME", "str", None, "server", "Hugging Face cache the weights are downloaded to and loaded from "
      "(Docker: ./hf, a symlink moves it)", auto="the Hugging Face default; Windows package: huggingface in its folder"),
    S("server.trusted_origins", "TRUSTED_ORIGINS", "list", None, "server", "Web origins whose pages may POST from a "
      "browser, besides the server's own (`*`: any)"),
    S("server.api_key", "QJET_API_KEY", "str", None, "now", "API key every request but /health must send (`Authorization: "
      "Bearer KEY` or `x-api-key: KEY`); unset: no key"),
    S("server.engine_autostart", "ENGINE_AUTOSTART", "bool", True, "server", "Load the engine at the start (false: at "
      "the first request, or from /ui)", auto="true; the tray app: false"),
    S("server.idle_unload_s", "ENGINE_IDLE_UNLOAD_S", "float", 0.0, "now", "Seconds without a request after which the "
      "engine frees its VRAM (0: never)", lo=0, auto="0; the tray app: 1800"),
    S("server.model_switch", "QJET_MODEL_SWITCH", "bool", False, "now", "Requests switch the model: a request whose `model` "
      "names another profile loads it, while the model in use is idle (else 503)"),
    S("server.model_switch_idle_s", "QJET_MODEL_SWITCH_IDLE_S", "float", 30.0, "now", "Seconds after the last response "
      "before a request may switch the model (0: as soon as no request runs)", lo=0),
    S("server.stats_sample_s", "STATS_SAMPLE_S", "float", 1.0, "server", "Seconds between the GPU samples of /ui (0: none)", lo=0),
    S("server.api_dump_dir", "API_DUMP_DIR", "str", None, "server", "Debugging: write every POST body to this directory"),
    S("server.wddm_margin_gib", "WDDM_MARGIN_GIB", "float", 0.6, "engine", "VRAM kept free for the display driver", lo=0),
    S("server.ram_reserve_gib", "QJET_RAM_RESERVE_GIB", "float", 2.0, "engine", "Host RAM kept available: no start if "
      "the pinned memory an engine would add leaves less", lo=0),
    S("server.load_threads", "QJET_LOAD_THREADS", "int", 8, "engine", "Threads reading the weight files ahead of the "
      "uploads", lo=1, hi=64),
    S("server.open_ui", "OPEN_UI", "bool", True, "server", "Windows package, start.cmd: open the web UI at the start"),
    # ---- profile: the model
    S("model.weights", "WEIGHTS", "str", "gdnfp4", "engine", "The weights: a weight variant of Qwen3.8-27B NVFP4 (gdnfp4, "
      "nvidia, quasar), ORG/NAME[@REVISION] of a checkpoint, a GGUF as llama.cpp names it (ORG/NAME[@REVISION]:QUANT "
      "or a .gguf file), a Basalt pack of Qwen4-35B-A3B (ORG/NAME, ORG/NAME:PACK or a .basalt file), or a model directory"),
    S("model.spec", "SPEC", "choice", models.defaults("model.spec"), "engine", "Speculative "
      "decoding: dspine, dflash2 or none (DSpine is Qwen3.8-27B's only; Qwen4-35B-A3B: dflash2, on with the drafter of "
      "model.drafter, or none; Muse Glimmer: dflash2, on with its DFlash 2 drafter, or none; dspine there means dflash2; "
      "NemoChonk: dflash2, mtp, the checkpoint's own block, or none)",
      choices=("dspine", "dflash2", "mtp", "none"), auto="dspine (dflash2 when only DFlash2 is downloaded); Muse Glimmer: "
      "dflash2 when its drafter is downloaded, else none; NemoChonk: dflash2, or mtp until its drafter is downloaded"),
    S("model.drafter", "QWEN4_SPEC", "str", None, "engine", "Qwen4-35B-A3B: the drafter, loaded alone: dflash:D (D 1..7) "
      "or mtp:D", family=QWEN4, auto="dflash:7"),
    S("model.draft_model", "QJET_DRAFT_MODEL", "str", None, "engine", "Another DFlash 2 drafter than the model's own, with spec "
      "= dflash2: ORG/NAME[@REVISION] or a folder; checked from its config and headers before it is downloaded or loaded",
      auto="the model's tested one"),
    S("model.vision", "VISION", "choice", models.defaults("model.vision"), "engine", "Image and video input: the vision tower in pinned host "
      "memory (host), in VRAM (fp8, bf16; Muse Glimmer: either keeps the checkpoint's MXFP8 / NVFP4 matrices), or none "
      "(off). NemoChonk (images only): disk, read from the checkpoint for each image, host or off",
      choices=("host", "fp8", "bf16", "disk", "off")),
    S("model.lora", "QJET_LORA", "str", None, "engine", "LoRA adapters applied beside the weights: ORG/NAME[@REVISION]"
      "[:FOLDER or FILE][*SCALE], a PEFT adapter's folder or a .gguf file; several separated by commas (not NemoChonk)",
      auto="none"),
    S("model.ple_table", "QWEN4_PLE_TABLE", "str", None, "engine", "Qwen4-35B-A3B: another n-gram table (per-layer token "
      "embedding, PLE) than the model's own: ORG/NAME[@REVISION][:QUANT] of a repository with one, or a .gguf file",
      family=QWEN4, auto="the model's own"),
    S("model.mmproj", "QJET_MMPROJ", "str", None, "engine", "A GGUF's vision tower: the mmproj GGUF file",
      auto="mmproj-BF16.gguf of the GGUF's repository"),
    S("model.served_model_name", "SERVED_MODEL_NAME", "str", None, "now", "The model's id in the API: in /v1/models, "
      "in requests and in responses", auto="the profile's name"),
    S("model.aliases", None, "list", None, "now", "Other names requests may give the model (server.model_switch)", auto="none"),
    # ---- profile: the engine and its memory
    S("engine.kv_dtype", "KV_DTYPE", "choice", models.defaults("engine.kv_dtype"), "engine", "KV cache "
      "type (the 16-bit one is fp16 for Qwen4-35B-A3B, bf16 for Qwen3.8-27B and Muse Glimmer (its global layers' type, the "
      "sliding ones are bf16); NemoChonk has none; int8: Muse Glimmer only)", choices=KV_DTYPES),
    S("engine.max_tokens", "MAX_TOKENS", "int", models.defaults("engine.max_tokens"), "engine",
      "Context limit of one request (Qwen3.8-27B at most 262,144; Qwen4-35B-A3B 1,048,576, past the VRAM with "
      "engine.kv_ram_gib; Muse Glimmer and NemoChonk 1,048,576)", lo=2048, hi=1048576),
    S("engine.max_tokens_fit", "MAX_TOKENS_FIT", "bool", True, "engine", "Lower max_tokens to what the KV pool holds "
      "(false: do not start instead)"),
    S("engine.max_seqs", "MAX_SEQS", "int", models.defaults("engine.max_seqs"), "engine", "Requests the engine can run "
      "at once; more wait (Qwen4-35B-A3B 1..32, NemoChonk 1..8, the others 1..16)", lo=1, hi=32),
    S("engine.vram_budget_gib", "VRAM_BUDGET_GIB", "float", None, "engine", "VRAM budget of the engine (only lowers the "
      "automatic one)", lo=4, auto="free VRAM minus server.wddm_margin_gib"),
    S("engine.min_kv_tokens", "MIN_KV_TOKENS", "int", 0, "engine", "Do not start if the KV pool would hold fewer tokens", lo=0,
      family="qwen3_5"),
    S("engine.kv_pool_tokens", "KV_POOL_TOKENS", "int", 0, "engine", "KV cache of all requests and the prefix cache together, "
      "in tokens (0: what the budget leaves; NemoChonk the context limit and 32,768 more)", lo=0,
      family=("qwen3_5", "muse_glimmer", "nemochonk")),
    S("engine.prefill_chunk", "PREFILL_CHUNK", "int", models.defaults("engine.prefill_chunk"), "engine",
      "Prefill chunk in tokens", lo=64, hi=16384),
    S("engine.state_host_cache", "STATE_HOST_CACHE", "float", 4.0, "engine", "GiB of pinned host memory for "
      "prefix-cache checkpoints (0: no prefix cache)", lo=0),
    S("engine.checkpoint_interval", "CHECKPOINT_INTERVAL", "int", 8192, "engine", "Distance between checkpoints inside a "
      "long prompt (a multiple of 64; 0: none)", lo=0),
    S("engine.ckpt_min_gap", "QJET_CKPT_MIN_GAP", "int", 0, "engine", "Fewer checkpoints near a prompt's end: at least "
      "this many tokens apart (0: all)", lo=0),
    S("engine.act_a4x2", "Q27_ACT_A4X2", "choice", "off", "engine", "Qwen3.8-27B NVFP4, the quality mode: two-term "
      "NVFP4 activations in every NVFP4 layer (all) or in decode / verify only (decode)",
      choices=("off", "decode", "all"), family="qwen3_5"),
    S("engine.deterministic", "Q27_DETERMINISTIC", "bool", False, "engine", "Qwen3.8-27B with a draft: every "
      "speculative step computed as plain decoding (chains, no best-first tree): the output then does not depend on "
      "other requests running at once, the draft or speculative decoding (DSpine about 8% slower)", family="qwen3_5"),
    S("engine.image_max_pixels", "IMAGE_MAX_PIXELS", "int", 4194304, "engine", "Images are resized to at most this many "
      "pixels", lo=3136),
    S("engine.image_tokens", "IMAGE_TOKENS", "int", None, "engine", "Rows of the image table in pinned host memory",
      lo=1, auto="16,384, or what engine.prefill_chunk and engine.image_max_pixels need"),
    S("engine.video_max_tokens", "VIDEO_MAX_TOKENS", "int", None, "engine", "Tokens of a video at most", lo=1,
      auto="the checkpoint's 12,288"),
    S("engine.video_max_frames", "VIDEO_MAX_FRAMES", "int", None, "engine", "Frames sampled from a video at most", lo=1,
      auto="the checkpoint's 768"),
    S("engine.idx_dtype", "QWEN4_IDX_DTYPE", "choice", "fp8", "engine", "Qwen4-35B-A3B: the indexer's keys in the KV",
      choices=("fp8", "bf16", "fp32"), family=QWEN4),
    S("engine.ple_io", "QWEN4_PLE_IO", "choice", None, "engine", "Qwen4-35B-A3B: the n-gram table read from its file "
      "as needed (ssd) or held in pinned RAM (ram, 11.5 to 21.8 GB by quantization)", choices=("ssd", "ram"), family=QWEN4, auto="ssd"),
    S("engine.experts_ram_gib", "QWEN4_EXPERTS_RAM_GIB", "float", None, "engine", "Qwen4-35B-A3B: GiB of experts in "
      "pinned host RAM instead of VRAM", lo=0, family=QWEN4, auto="0"),
    S("engine.experts_adapt", "QWEN4_EXPERTS_ADAPT", "str", None, "engine", "Qwen4-35B-A3B with experts in RAM: swap "
      "them as the routing changes (1, 0, or every:swaps[:every:swaps])", family=QWEN4, auto="1 (1:32:2:16)"),
    S("engine.experts_stage", "QWEN4_EXPERTS_STAGE", "int", None, "engine", "Qwen4-35B-A3B with experts in RAM: a "
      "prefill of at least this many tokens copies a layer's RAM experts ahead (0: never)", lo=0, family=QWEN4,
      auto="8 tokens per MiB of a layer's experts in RAM"),
    S("engine.experts_lend_gib", "QWEN4_EXPERTS_LEND", "float", None, "engine", "Qwen4-35B-A3B: GiB of VRAM experts the "
      "KV pool may borrow", lo=0, family=QWEN4, auto="0"),
    S("engine.kv_ram_gib", "QWEN4_KV_RAM_GIB", "float", None, "engine", "Qwen4-35B-A3B: GiB of pinned host RAM the KV "
      "pool goes on into past the VRAM", lo=0, family=QWEN4, auto="0"),
    S("engine.kv_stage_mib", "QWEN4_KV_STAGE_MIB", "int", None, "engine", "Qwen4-35B-A3B with engine.kv_ram_gib: MiB of "
      "VRAM prefill stages host KV pages through", lo=1, family=QWEN4, auto="one sequence's worth"),
    S("engine.ckpt_kv_ram_gib", "QJET_KV_RAM_GIB", "float", 4.0, "engine", "GiB of pinned host RAM for the KV of "
      "conversations the KV pool has no room for, which then resume without a prefill (0: they are dropped)", lo=0),
    S("engine.cache_disk_gib", "QJET_CACHE_DISK_GIB", "float", None, "engine", "GiB on disk for the prefix cache: written "
      "when the engine stops, read by the next one with the same weights and settings (0: off)", lo=0, auto="0"),
    S("engine.cache_disk_dir", "QJET_CACHE_DISK_DIR", "str", None, "engine", "Folder of engine.cache_disk_gib's files",
      auto="prefix-cache next to qjet.toml"),
    # ---- profile: scheduling
    S("scheduler.admit_kv", "ADMIT_KV", "bool", True, "now", "A waiting request starts only when the KV pool can take it"),
    S("scheduler.kv_reserve_tokens", "KV_RESERVE_TOKENS", "int", 4096, "now", "Output tokens per request admit_kv keeps "
      "room for", lo=0),
    S("scheduler.min_seq_tps", "MIN_SEQ_TPS", "float", 0.0, "now", "Start another request only if each keeps this many "
      "tok/s (0: off)", lo=0),
    S("scheduler.decode_share", "DECODE_SHARE", "float", 0.5, "engine", "Seconds of decoding per second of prefill", lo=0),
    S("scheduler.sched_quantum_ms", "SCHED_QUANTUM_MS", "float", 50.0, "engine", "Decode turn of a request", lo=1),
    S("scheduler.batch_decode", "BATCH_DECODE", "bool", True, "engine", "Requests in decode step together"),
    # ---- profile: the defaults of a request (the request's own values win)
    S("request_defaults.temperature", None, "float", 1.0, "now", "Sampling temperature", lo=0),
    S("request_defaults.top_p", None, "float", 0.95, "now", "top_p", lo=0, hi=1),
    S("request_defaults.top_k", None, "int", models.defaults("request_defaults.top_k"), "now", "top_k (0 or less: none)"),
    S("request_defaults.min_p", None, "float", 0.0, "now", "min_p", lo=0, hi=1),
    S("request_defaults.presence_penalty", None, "float", 0.0, "now", "presence_penalty", lo=-2, hi=2),
    S("request_defaults.frequency_penalty", None, "float", 0.0, "now", "frequency_penalty", lo=-2, hi=2),
    S("request_defaults.max_tokens", None, "int", None, "now", "Output tokens of a request that sets none (OpenAI chat "
      "and Responses; Anthropic requests always set it; completions: 16)", lo=1, auto="up to the context limit"),
    S("request_defaults.reasoning_effort", None, "choice", None, "now", "reasoning_effort of a request that does not set "
      "its reasoning (none, off: no reasoning)", choices=("none", "off", "minimal", "low", "medium", "high", "xhigh", "max"), auto="the model's default"),
    S("request_defaults.chat_template_kwargs", None, "table", None, "now", "chat_template_kwargs, merged key by key "
      "under the request's own"),
]
BY_KEY = {s.key: s for s in SCHEMA}
BY_ENV = {s.env: s for s in SCHEMA if s.env}
SECTIONS = ("model", "engine", "scheduler", "request_defaults")  # (the tables of a profile, besides env)
PROFILE_META = ("description",)
# {the name of a shipped profile up to v0.16.0: today's}: read as today's in the settings, not in requests.
RENAMED = {"qwen3.8-27b": "qwen3.8-27b-nvfp4", "qwen4-35b": "qwen4-35b-gguf", "qwen4-35b-1m": "qwen4-35b-gguf-1m",
           "muse-glimmer-30b": "muse-glimmer-30b-nvfp4", "nemochonk-nano": "nemochonk-nano-mxfp4"}
PROFILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
OLD_FORMAT = ("the format of an older version: run the update (scripts/serve.sh update; the Windows package: update.cmd), "
              "or frontend/migrate_config.py (Docker: docker compose run --rm serve python frontend/migrate_config.py; "
              "the Windows package: python\\python.exe app\\frontend\\migrate_config.py)")


def is_global(s):
    return s.section == "server" or s.key == "profile"


# ------------------------------------------------------------ files


def user_path(environ=None):
    environ = os.environ if environ is None else environ
    return pathlib.Path(environ.get("QJET_CONFIG") or ROOT / "config/qjet.toml")


def user_profile_dir(path):
    """The folder of the user's profiles: profiles/ next to the user's file."""
    return pathlib.Path(path).parent / "profiles"


def profile_path(path, name):
    if not PROFILE_NAME.fullmatch(name or ""):
        raise ConfigError(f"{name!r}: a profile's name is letters, digits, '.', '-' and '_' (it is a file's name)")
    return user_profile_dir(path) / f"{name}.toml"


def read_toml(path):
    """The table of a TOML file ({} when it does not exist); ConfigError with the file's name when it does not parse."""
    try:
        text = pathlib.Path(path).read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        return {}
    except UnicodeDecodeError as e:
        raise ConfigError(f"{path}: not UTF-8 ({e})") from None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None


def suggest(name, names):
    close = difflib.get_close_matches(name, list(names), n=1)
    return f" (did you mean {close[0]!r}?)" if close else ""


def check_profile(data, where):
    """Checks a profile's table (unknown keys, types); returns it with values in their types."""
    out = {}
    for k, v in data.items():
        if k == "extends":
            raise ConfigError(f"{where}: extends: {OLD_FORMAT} (a profile has all its settings in its file)")
        if k in PROFILE_META:
            if not isinstance(v, str):
                raise ConfigError(f"{where}.{k}: a string")
            out[k] = v
        elif k == "env":
            if not isinstance(v, dict) or not all(isinstance(x, (str, int, float, bool)) for x in v.values()):
                raise ConfigError(f"{where}.env: a table of variables (strings or numbers)")
            out[k] = {str(n): ("1" if x is True else "0" if x is False else str(x)) for n, x in v.items()}
        elif k in SECTIONS:
            if not isinstance(v, dict):
                raise ConfigError(f"{where}.{k}: a table ([{k}])")
            sec = {}
            for name, value in v.items():
                s = BY_KEY.get(f"{k}.{name}")
                if s is None:
                    names = [x.name for x in SCHEMA if x.section == k]
                    raise ConfigError(f"{where}.{k}: unknown setting {name!r}{suggest(name, names)}")
                sec[name] = s.check(value, f"{where}.{k}.{name}")
            out[k] = sec
        else:
            raise ConfigError(f"{where}: unknown key {k!r}{suggest(k, SECTIONS + PROFILE_META + ('env',))}")
    return out


class Config:
    """The shipped profiles, the user's file and profiles, and the environment; resolve() gives the settings of a
    profile."""

    def __init__(self, environ=None, path=None, profile_dir=PROFILE_DIR, package=None, temporary=None):
        """temporary: {profile, or None for [server]: {key: value (None: as if the files had none)}} over the files'
        values (Environ.temporary)."""
        self.environ = dict(os.environ if environ is None else environ)
        self.path = pathlib.Path(path) if path else user_path(self.environ)
        self.user = read_toml(self.path)
        package = PACKAGE_FILE if package is None else package  # (False: none)
        self.package = self.read_package(pathlib.Path(package) if package else None)
        self.shipped = {}
        for f in sorted(pathlib.Path(profile_dir).glob("*.toml")):
            self.shipped[f.stem] = check_profile(read_toml(f), f.stem)
        if "profiles" in self.user:
            raise ConfigError(f"{self.path}: [profiles.NAME] is {OLD_FORMAT} (each profile is now a file in "
                              f"{user_profile_dir(self.path)})")
        unknown = set(self.user) - {"profile", "server"}
        if unknown:
            k = sorted(unknown)[0]
            hint = suggest(k, ("profile", "server"))
            if k in SECTIONS:
                hint = f" (a profile's [{k}] goes in its own file, {user_profile_dir(self.path)}/NAME.toml)"
            raise ConfigError(f"{self.path}: unknown key {k!r}{hint}")
        if "profile" in self.user and not isinstance(self.user["profile"], str):
            raise ConfigError(f"{self.path}: profile: the name of a profile")
        self.server = {}
        for name, value in (self.user.get("server") or {}).items():
            s = BY_KEY.get(f"server.{name}")
            if s is None:
                raise ConfigError(f"{self.path}: [server] unknown setting {name!r}"
                                  f"{suggest(name, [x.name for x in SCHEMA if x.section == 'server'])}")
            self.server[name] = s.check(value, f"{self.path}: server.{name}")
        self.users, self.files = {}, {}
        for f in sorted(user_profile_dir(self.path).glob("*.toml")):
            if f.stem in self.shipped:
                raise ConfigError(f"{f}: {f.stem!r} is the name of a shipped profile: rename the file (a profile of "
                                  f"yours has a name of its own; the update, or frontend/migrate_config.py, does it)")
            if not PROFILE_NAME.fullmatch(f.stem):
                raise ConfigError(f"{f}: a profile's name is letters, digits, '.', '-' and '_'")
            self.users[f.stem] = check_profile(read_toml(f), str(f))
            self.files[f.stem] = f
        for name in self.shipped:
            self.files[name] = pathlib.Path(profile_dir) / f"{name}.toml"
        self.temporary = temporary or {}
        for profile, values in self.temporary.items():
            self.overlay(profile, values)
        if self.global_value("server.model_switch") and (clash := self.id_clash()):
            raise ConfigError(clash)

    def overlay(self, profile, values):
        """Puts temporary values over a profile's table, or [server]'s (None)."""
        if profile is None:
            for key, value in values.items():
                name = key.split(".", 1)[1]
                self.server.pop(name, None)
                if value is not None:
                    self.server[name] = value
            return
        for tables in (self.users, self.shipped):
            if profile in tables:
                data = tables[profile] = {k: dict(v) if isinstance(v, dict) else v for k, v in tables[profile].items()}
                for key, value in values.items():
                    section, name = key.split(".", 1)
                    data.setdefault(section, {}).pop(name, None)
                    if value is not None:
                        data[section][name] = value

    def read_package(self, path):
        """The package's defaults: {server key: value}, [launcher.NAME] over [server]."""
        data = read_toml(path) if path else {}
        unknown = set(data) - {"server", "launcher"}
        if unknown:
            raise ConfigError(f"{path}: unknown key {sorted(unknown)[0]!r}")
        tables = [data.get("server") or {}]
        launcher = self.env_value("QJET_LAUNCHER")
        if launcher:
            tables.append(((data.get("launcher") or {}).get(launcher) or {}))
        out = {}
        for table in tables:
            for name, value in table.items():
                s = BY_KEY.get(f"server.{name}")
                if s is None:
                    raise ConfigError(f"{path}: unknown server setting {name!r}")
                out[name] = s.check(value, f"{path}: server.{name}")
        return out

    # ------------------------------------------------------------ profiles

    def env_value(self, name):
        """A variable of the environment, None when unset or empty (as the engine's qjet_env)."""
        v = self.environ.get(name)
        return v if v else None

    def global_value(self, key):
        """A [server] setting in effect: the environment's, the file's, the package's, or the built-in default."""
        s = BY_KEY[key]
        if (text := self.env_value(s.env)) is not None:
            return s.from_env(text)
        return self.server.get(s.name, self.package.get(s.name, s.default))

    def hf_home(self):
        """The models folder (a relative one of a file: from the folder of the user's file), or None."""
        home = self.global_value("server.hf_home")
        if home and not self.env_value("HF_HOME") and not os.path.isabs(os.path.expanduser(home)):
            home = os.path.normpath(os.path.join(self.path.parent, home))
        return home

    def canonical(self, name):
        """A profile's name today, for one of an older version (RENAMED)."""
        return name if name in self.users or name in self.shipped else RENAMED.get(name, name)

    def chosen(self):
        """(the profile chosen by QJET_PROFILE or `profile` of the user's file, "environment" or "global"), or
        (None, "default")."""
        if name := self.env_value("QJET_PROFILE"):
            return name, "environment"
        return (self.user["profile"], "global") if self.user.get("profile") else (None, "default")

    def profile_name(self):
        """The profile to run: the one chosen, else the shipped one for WEIGHTS of the environment, else the default
        model's."""
        if name := self.chosen()[0]:
            return self.canonical(name)
        weights = self.env_value("WEIGHTS")
        return base_profile(weights, self.hf_home()) if weights else models.DEFAULT.facts["default_profile"]

    def table(self, name):
        name = self.canonical(name)
        if name in self.users:
            return self.users[name], "user"
        if name in self.shipped:
            return self.shipped[name], "shipped"
        raise ConfigError(f"no profile {name!r}{suggest(name, self.names())} (profiles: {', '.join(self.names())})")

    def ids(self):
        """{profile: (its model's id in the API, [its aliases])}: the profile's name, unless it sets
        model.served_model_name. SERVED_MODEL_NAME of the environment is for the profile the settings choose: every
        profile has an id of its own."""
        env = self.env_value("SERVED_MODEL_NAME")
        home = self.profile_name() if env else None
        out = {}
        for name in self.names():
            m = self.table(name)[0].get("model") or {}
            out[name] = ((env if name == home else None) or m.get("served_model_name") or name, m.get("aliases") or [])
        return out

    def id_clash(self, changed=None):
        """What to say when two profiles have a name in the API in common (ids; upper and lower case are the same),
        else None. changed: {profile: its table} over the files'."""
        saved, self.users = self.users, {**self.users, **(changed or {})}
        try:
            owner = {}
            for profile, (own, aliases) in self.ids().items():
                for name in (own, *aliases):
                    other = owner.setdefault(name.casefold(), profile)
                    if other != profile:
                        return (f"the profiles {other} and {profile} have the same name in the API, {name!r}: with "
                                f"server.model_switch each needs its own (model.served_model_name, model.aliases)")
            return None
        finally:
            self.users = saved

    def names(self):
        return sorted(set(self.shipped) | set(self.users))

    def own_name(self, name):
        """The profile of the user's that changes to `name` go into: itself, or for a shipped one a new copy
        NAME-custom (None: custom), -2, -3... if that name is taken."""
        name = name and self.canonical(name)
        if name in self.users:
            return name
        base = f"{name}-custom" if name else "custom"
        new, n = base, 1
        while new in self.users or new in self.shipped:
            n += 1
            new = f"{base}-{n}"
        return new

    def profiles(self):
        """[{name, description, source, file, error}] of every profile."""
        out = []
        for name in self.names():
            data, source = self.table(name)
            entry = {"name": name, "description": data.get("description", ""), "source": source,
                     "file": str(self.files[name])}
            try:
                r = self.resolve(name)
                entry["weights"], entry["family"] = r.values["model.weights"], r.family
            except ConfigError as e:
                entry["error"] = str(e)
            out.append(entry)
        return out

    # ------------------------------------------------------------ resolving

    def resolve(self, profile=None):
        """The settings of a profile (default: the chosen one) with the global settings and the environment."""
        chosen, chosen_by = self.chosen()
        home_profile = self.profile_name()
        name = home_profile if profile is None else self.canonical(profile)
        asked = chosen if profile is None else profile  # (None: nobody chose it)
        layers = []  # (source, {key: value}, {env name: text})
        layers.append(("package", {f"server.{k}": v for k, v in self.package.items()}, {}))
        layers.append(("global", {f"server.{k}": v for k, v in self.server.items()}, {}))
        data, _ = self.table(name)
        vals = {f"{sec}.{k}": v for sec in SECTIONS for k, v in (data.get(sec) or {}).items()}
        changed = self.temporary.get(name) or {}
        if asked is None and "model.spec" not in changed:  # (the drafter that is downloaded, models' default_spec: a
            # chosen profile's own is required)
            vals.pop("model.spec", None)
        layers.append((f"profile {name}", vals, data.get("env") or {}))
        values, sources, raw = {}, {}, {}
        for source, vals, env in layers:
            for k, v in vals.items():
                if k == "request_defaults.chat_template_kwargs" and isinstance(values.get(k), dict):
                    v = dict(values[k], **v)  # (key by key, as a request's own over the profile's)
                values[k], sources[k] = v, source
            raw.update(env)
        for k in (*changed, *(self.temporary.get(None) or {})):
            if k in sources:
                sources[k] = "temporary"
        envset, shadowed = {}, []
        for s in SCHEMA:
            if s.env and s.key != "profile" and (text := self.env_value(s.env)) is not None:
                envset[s.key] = text
                quiet = ("default", "package", f"profile {name}" if asked is None else None)  # (nobody wrote those)
                if sources.get(s.key, "default") not in quiet and s.from_env(text) != values[s.key]:
                    shadowed.append(f"{s.key}: {s.env}={masked(s.key, text)} of the environment over "
                                    f"{masked(s.key, toml_value(values[s.key]))} of the {sources[s.key]}")
                values[s.key], sources[s.key] = s.from_env(text), "environment"
        home = self.hf_home()
        if home:
            values["server.hf_home"] = home
        weights = values.get("model.weights", BY_KEY["model.weights"].default)
        fam = family_of(weights, home)
        notes = shadowed
        if asked and asked != name:
            notes.append(f"profile: {asked} is called {name} now: write the new name")
        if sources.get("model.weights") == "environment":
            if asked is None:
                notes.append(f"profile: none chosen: {name}, the shipped one for WEIGHTS={weights}")
            elif (of := family_of((data.get("model") or {}).get("weights", BY_KEY["model.weights"].default), home)) != fam:
                notes.append(f"profile: {name} is for {FAMILY_NAMES[of]}, and WEIGHTS={weights} of the environment is "
                             f"{FAMILY_NAMES[fam]}: its settings may not suit it (without a profile chosen: "
                             f"{base_profile(weights, home)})")
            if values.get("server.model_switch"):
                notes.append("server.model_switch: requests cannot switch the model, and any name is answered: WEIGHTS of "
                             "the environment sets it for every profile (set the weights in a profile instead)")
        old = values.get("engine.kv_dtype")
        if kv := models.of(fam).renamed_kv.get(old):
            values["engine.kv_dtype"] = kv
            notes.append(f"engine.kv_dtype: {FAMILY_NAMES[fam]} has no {old.upper()} KV cache; {old} is read as {kv} (set {kv} "
                         f"in the {sources['engine.kv_dtype']})")
        for s in SCHEMA:
            if s.key not in values:
                values[s.key], sources[s.key] = s.default_for(fam), "default"
            elif s.families and fam not in s.families and sources[s.key] not in ("default",) and values[s.key] is not None:
                notes.append(f"{s.key}: only for {' and '.join(FAMILY_NAMES.get(f, f) for f in s.families)} (ignored "
                             f"with {weights})")
        if values.get("model.draft_model") and sources["model.spec"] == "default" and "dflash2" in models.of(fam).specs:
            values["model.spec"] = "dflash2"  # (models' start_spec)
        if values.get("model.draft_model") and (why := unused_drafter(values, sources)):
            notes.append(f"model.draft_model: not used, {why}")
        values["profile"], sources["profile"] = name, chosen_by
        served = values["model.served_model_name"] if sources["model.served_model_name"] != "environment" or name == home_profile \
            else (data.get("model") or {}).get("served_model_name")  # (as ids())
        return Resolved(name, fam, values, sources, raw, envset, notes, served or name)


def unused_drafter(values, sources):
    """Why the DFlash 2 drafter model.draft_model names is not loaded with these settings, or None."""
    spec, drafter = values.get("model.spec"), values.get("model.drafter") or ""
    if sources.get("model.spec", "default") != "default" and spec not in ("dflash2", None):
        return f"the speculative decoding is {spec} (set spec = dflash2)"
    return f"the drafter is {drafter} (model.drafter)" if drafter.startswith(("mtp", "none")) else None


SECRET_KEYS = ("server.api_key",)


def masked(key, value):
    """A secret setting's value as shown (its last 4 characters; nothing of a short one), any other as it is. Of a
    variable of [env] ("env.NAME", reconcile.diff) only whether it is set: it may be a token."""
    if key.startswith("env."):
        return None if value is None else "(set)"
    if key in SECRET_KEYS and value:
        return "..." + str(value)[-4:] if len(str(value)) >= 16 else "(set)"
    return value


class Resolved:
    """The settings of one profile: values and sources by key, the family, the profile's raw variables ([env]), and
    model_id, its model's id in the API."""

    def __init__(self, profile, family, values, sources, raw_env, from_env, notes, model_id=None):
        self.profile, self.family, self.values, self.sources = profile, family, values, sources
        self.model_id = model_id or profile
        self.raw_env, self.from_env, self.notes = raw_env, from_env, notes

    def __getitem__(self, key):
        return self.values[key]

    def request_defaults(self):
        return {s.name: self.values[s.key] for s in SCHEMA if s.section == "request_defaults"}

    def environ(self):
        """{variable: text or None (unset)} that the server sets for this profile: the values of the global settings
        and the profile (the built-in defaults stay unset: the code has them), and the profile's [env] (the
        environment's own variables are left as they are)."""
        out = {}
        for s in SCHEMA:
            if not s.env or s.key == "profile" or self.sources[s.key] in ("environment",):
                continue
            out[s.env] = s.to_env(self.values[s.key]) if self.sources[s.key] != "default" else None
        for k, v in self.raw_env.items():
            out[k] = v
        return out

    def as_json(self):
        return {"profile": self.profile, "model_id": self.model_id, "family": self.family, "notes": self.notes,
                "settings": [{"key": s.key, "value": masked(s.key, self.values[s.key]), "source": self.sources[s.key],
                              "env": s.env, "apply": s.apply} for s in SCHEMA],
                "env": self.raw_env}


def family_of(weights, hf_home=None):
    """The model of weights (models.ALL's families): from the model's config when it is downloaded (in hf_home,
    default: the one paths.py has), else the name."""
    try:
        sys.path.insert(0, str(ROOT))
        from qjet import paths

        hub = paths.HF_HUB
        try:
            if hf_home:
                paths.HF_HUB = pathlib.Path(hf_home) / "hub"
            if not (paths.gguf_path(weights) or (paths.engine_target(weights) / "config.json").is_file()):
                return models.named(weights).family
            t = paths.model_type(weights)
            return t if t in FAMILIES else "qwen3_5"
        finally:
            paths.HF_HUB = hub
    except (FileNotFoundError, ValueError, ImportError, KeyError, OSError):
        return models.named(weights).family


# ------------------------------------------------------------ the server's environment


class Environ:
    """The server process's environment under a profile: what the environment had at the start (its own variables
    always win) and what the current profile set; switch() changes the profile in place."""

    def __init__(self, environ=None):
        self.environ = os.environ if environ is None else environ
        for s in SCHEMA:  # (an empty variable is unset, as compose passes the unset ones)
            if s.env and self.environ.get(s.env) == "":
                del self.environ[s.env]
        self.own = {k: v for k, v in self.environ.items()}
        self.applied = {}
        self.temporary = {}  # Config's: settings of the running server that are in no file (replaced, never changed in place)

    def config(self):
        """The settings the server follows: the files, its temporary settings and the environment it started with."""
        return Config(environ=self.own, temporary=self.temporary)

    def apply(self, resolved):
        """Sets the variables of a resolved profile, and unsets those the previous profile set that it does not. The
        others stay: the engine's defaults (launch.set_engine_env) are there when a change of the files applies."""
        want = {k: v for k, v in resolved.environ().items() if k not in self.own and v is not None}
        for k in self.applied:
            if k not in want:
                self.environ.pop(k, None)
        self.environ.update(want)
        self.applied = want
        paths = sys.modules.get("qjet.paths")  # (it reads HF_HOME at its import, which resolving may have done)
        if paths is not None and self.environ is os.environ:
            paths.HF_HUB = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface")) / "hub"
        return self.applied


# ------------------------------------------------------------ writing the settings (the configurator)


def files_hash(path, profile):
    """A hash of qjet.toml and the preset's file of the user's (what the page read), to notice a change by hand."""
    h = hashlib.sha256()
    for p in (pathlib.Path(path), profile_path(path, profile) if profile else None):
        if p is not None:
            try:
                h.update(p.read_bytes())
            except OSError:
                h.update(b"-")
    return h.hexdigest()[:16]


def effect(keys):
    """What applying a change of these settings takes: "now", "engine" (the engine restarts) or "server" (the server
    restarts). "profile" (another profile chosen) and "env.NAME" (a variable of its [env]) restart the engine. The
    server's reconcile.py and the screens that say what Apply does use this one function."""
    order = {"now": 0, "engine": 1, "server": 2}
    worst = "now"
    for k in keys:
        s = BY_KEY.get(k)
        a = s.apply if s else "engine" if k == "profile" or k.startswith("env.") else "now"
        if order[a] > order[worst]:
            worst = a
    return worst


def write_settings(path, request):
    """Writes {profile, values: {key: value or null}, server: {name: value or null}, save_as, base}: the server's
    settings into [server], `profile` chosen, the preset's values into it (a shipped preset is copied first, to
    save_as or NAME-custom). Returns {profile, written, effect, hash}."""
    path = pathlib.Path(path)
    profile = request.get("profile")
    if request.get("base") and request["base"] != files_hash(path, profile):
        raise ConfigError("the settings files changed since they were read: read them again to see the change")
    values = {k: v for k, v in (request.get("values") or {}).items()}
    server = {f"server.{k}" if not k.startswith("server.") else k: v for k, v in (request.get("server") or {}).items()}
    for key, value in {**values, **server}.items():  # (all checked before anything is written)
        s = BY_KEY.get(key)
        if s is None:
            raise ConfigError(f"unknown setting {key!r}")
        if value is not None:
            s.check(value, key)
    written = []
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# QJet's settings (docs/configuration.md). The configurator writes the values it changes.\n",
                        encoding="utf-8", newline="")
    cfg = Config(environ={}, path=path)  # (the files only: the environment does not choose what is written)
    profile = profile and cfg.canonical(profile)
    check_ids(cfg, profile, values, server, request.get("save_as"))
    if values and profile:
        if profile not in cfg.users:
            new = request.get("save_as") or cfg.own_name(profile)
            copy_profile(path, profile, new)
            written.append(f"copy of {profile} as {new}")
            profile = new
    if profile and not values and not server and profile == cfg.user.get("profile"):
        path.touch()  # (chosen again: a server that a request switched to another profile goes back to it, reconcile.py)
    if profile and profile != Config(environ={}, path=path).user.get("profile"):
        set_value(path, "profile", profile)
        written.append("profile")
    for key, value in values.items():  # (first: with server.model_switch the user's file is checked with their names)
        set_value(path, key, value, profile)
        written.append(key)
    for key, value in server.items():
        set_value(path, key, value)
        written.append(key)
    keys = list(values) + list(server) + (["profile"] if "profile" in written else [])
    return {"profile": profile, "written": written, "effect": effect(keys),
            "hash": files_hash(path, profile)}


def check_ids(cfg, profile, values, server, save_as=None):
    """ConfigError when the files would give two profiles one name in the API, with requests switching the model, after
    write_settings' change."""
    on = server.get("server.model_switch", cfg.global_value("server.model_switch"))
    names = {k.split(".")[1]: v for k, v in values.items() if k in ("model.served_model_name", "model.aliases")}
    if not on or not (names or "server.model_switch" in server):
        return
    changed = {}
    if profile and names:
        target = profile if profile in cfg.users else save_as or cfg.own_name(profile)
        table = cfg.table(profile)[0]
        changed[target] = dict(table, model=dict(table.get("model") or {}, **names))
    if clash := cfg.id_clash(changed):
        raise ConfigError(clash)


def apply_environ(environ=None):
    """For the scripts the server starts or that run beside it (download_weights.py, plan.py): this process's
    environment under the chosen profile, as the server has it. Returns the resolved settings."""
    env = Environ(environ)
    resolved = Config(environ=env.environ).resolve()
    env.apply(resolved)
    return resolved


# ------------------------------------------------------------ writing the user's file


def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{toml_key(k)} = {toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"no TOML for {v!r}")


def toml_key(k):
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k)


HEADER = re.compile(r"^\s*\[\s*([^\[\]]+?)\s*\]\s*(#.*)?$")


def header_keys(header):
    """The keys of a table header's text (profiles."qwen3.8-27b".engine: profiles, qwen3.8-27b, engine)."""
    try:
        d = tomllib.loads(f"[{header}]\n")
    except tomllib.TOMLDecodeError:
        return None
    keys = []
    while d:
        k = next(iter(d))
        keys.append(k)
        d = d[k]
    return keys


def edit_text(text, table, key, value):
    """The text with `key` of `table` (its keys, as a tuple; (): the top level) set to value (None: removed), keeping
    the other lines and their comments."""
    table = tuple(table)
    lines = text.splitlines()
    start, end = 0, len(lines)
    if table:
        start = None
        for i, line in enumerate(lines):
            m = HEADER.match(line)
            if m and header_keys(m.group(1)) == list(table):
                start = i + 1
                break
    if start is not None:
        for j in range(start, len(lines)):
            if HEADER.match(lines[j]) or lines[j].lstrip().startswith("[["):
                end = j
                break
    key_re = re.compile(rf"^\s*{re.escape(toml_key(key))}\s*=")
    if start is not None:
        for j in range(start, end):
            if key_re.match(lines[j]):
                if value is None:
                    del lines[j]
                else:
                    lines[j] = f"{toml_key(key)} = {toml_value(value)}"
                return "\n".join(lines) + "\n"
    if value is None:
        return text
    line = f"{toml_key(key)} = {toml_value(value)}"
    if start is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += ([""] if lines else []) + [f"[{'.'.join(toml_key(k) for k in table)}]", line]
    else:
        at = end
        while at > start and not lines[at - 1].strip():
            at -= 1
        lines.insert(at, line)
    return "\n".join(lines) + "\n"


def edit_top(text, key, value):
    """The text with a top-level key set (None: removed), before the first table."""
    lines = text.splitlines()
    first = next((i for i, l in enumerate(lines) if HEADER.match(l)), len(lines))
    new = edit_text("\n".join(lines[:first]) + "\n", (), key, value).rstrip("\n").splitlines()
    rest = lines[first:]
    return "\n".join(new + ([""] if rest and new and new[-1].strip() else []) + rest) + "\n"


def read_file_text(path):
    try:
        return pathlib.Path(path).read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        return ""


def write_checked(path, text, check):
    """Writes text to path through a temporary file that check(tmp) reads first."""
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"the change would make {path} unreadable: {e}") from None
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="")  # (as read: Windows' text mode would make a CRLF "\r\r\n")
    try:
        check(tmp)
    except ConfigError:
        tmp.unlink()
        raise
    os.replace(tmp, path)


def check_profile_file(target):
    return lambda tmp: check_profile(read_toml(tmp), str(target))


def set_value(path, key, value, profile=None):
    """Writes a setting: a global one into the user's file, or one of a profile into the file of that profile of the
    user's (profiles/NAME.toml, made if missing; a shipped profile is not changed: copy_profile it first). Checks the
    value and the result; returns the file's new text."""
    path = pathlib.Path(path)
    s = BY_KEY.get(key)
    if s is None and key not in PROFILE_META:
        raise ConfigError(f"unknown setting {key!r}{suggest(key, list(BY_KEY) + list(PROFILE_META))}")
    if s is not None:
        value = s.check(value, key)
    elif value is not None and not isinstance(value, str):
        raise ConfigError(f"{key}: a string")
    if key == "profile" or (s is not None and is_global(s)):
        if key == "profile":
            if value is not None:
                Config(environ={}, path=path).table(value)  # (exists)
            text = edit_top(read_file_text(path), "profile", value)
        else:
            text = edit_text(read_file_text(path), ("server",), s.name, value)
        write_checked(path, text, lambda tmp: Config(environ={}, path=tmp))
        return text
    if not profile:
        raise ConfigError(f"{key}: a setting of a profile (--profile NAME)")
    if profile in Config(environ={}, path=path).shipped:
        raise ConfigError(f"{profile!r} is a shipped profile, which an update replaces: copy it to a profile of yours "
                          f"first (config.py copy {profile} NEW)")
    target = profile_path(path, profile)
    text = read_file_text(target)
    if key in PROFILE_META:
        text = edit_top(text, key, value)
    else:
        section, name = key.split(".", 1)
        text = edit_text(text, (section,), name, value)
    write_checked(target, text, check_profile_file(target))
    return text


def copy_profile(path, name, new, description=None):
    """A profile of the user's, `new`, with the file of profile `name` (its comments too), but its names in the API,
    which are one profile's; returns its file."""
    cfg = Config(environ={}, path=path)
    data, _ = cfg.table(name)  # (exists)
    name = cfg.canonical(name)
    if new in cfg.shipped or new in cfg.users:
        raise ConfigError(f"there is a profile {new!r} already")
    target = profile_path(path, new)
    text = f"# A copy of the profile {name}.\n" + read_file_text(cfg.files[name])
    text = edit_top(text, "description", description or (data.get("description") or name) + " (changed)")
    for key in ("served_model_name", "aliases"):
        if key in (data.get("model") or {}):
            text = edit_text(text, ("model",), key, None)
    write_checked(target, text, check_profile_file(target))
    return target


def rename_profile(path, name, new):
    """Another name for a profile of the user's: its file, and `profile` of the user's file when it is the chosen one.
    Returns its new file."""
    path = pathlib.Path(path)
    cfg = Config(environ={}, path=path)
    target = profile_path(path, new)
    if name not in cfg.users:
        cfg.table(name)  # (exists)
        raise ConfigError(f"{name!r} is a shipped profile: only yours can be renamed")
    if new == name:
        return target
    if os.environ.get("QJET_PROFILE") == name:
        raise ConfigError(f"QJET_PROFILE={name} of the environment chooses this profile: change it there first")
    if other := next((n for n in cfg.names() if n != name and n.casefold() == new.casefold()), None):
        raise ConfigError(f"there is a profile {other!r} already")
    if cfg.global_value("server.model_switch"):
        cfg.users[new] = cfg.users.pop(name)
        if clash := cfg.id_clash():
            raise ConfigError(clash)
    cfg.files[name].rename(target)
    if cfg.user.get("profile") == name:
        try:
            set_value(path, "profile", new)
        except Exception:
            target.rename(cfg.files[name])
            raise
    return target


def summary(data):
    """What to look at in a profile from someone else: the weights it downloads, the memory it takes, its [env]."""
    model, engine = data.get("model") or {}, data.get("engine") or {}
    out = [f"weights: {model.get('weights', BY_KEY['model.weights'].default)} (downloaded at the start if missing)"]
    for k in ("spec", "draft_model", "mmproj"):
        if k in model:
            out.append(f"{k}: {model[k]}")
    for k in ("max_tokens", "max_seqs", "kv_dtype", "kv_ram_gib", "experts_ram_gib", "experts_lend_gib"):
        if k in engine:
            out.append(f"{k}: {engine[k]}" + (" (GiB of pinned host RAM)" if k.endswith("_ram_gib") else ""))
    for k, v in (data.get("env") or {}).items():
        out.append(f"[env] {k} = {v} (a variable for the engine, not checked)")
    return out


def import_profile(path, file, name=None, allow_env=False, replace=False):
    """Copies a profile's file into the user's profiles, checked first; returns (name, its file, summary lines)."""
    file = pathlib.Path(file)
    if not file.is_file():
        raise ConfigError(f"{file}: no such file")
    data = check_profile(read_toml(file), str(file))
    name = name or file.stem
    cfg = Config(environ={}, path=path)
    if name in cfg.shipped:
        raise ConfigError(f"{name!r} is the name of a shipped profile: import it under another (--name NAME)")
    if name in cfg.users and not replace:
        raise ConfigError(f"there is a profile {name!r} of yours already ({cfg.files[name]}): --replace, or --name NAME")
    if cfg.global_value("server.model_switch") and (clash := cfg.id_clash({name: data})):
        raise ConfigError(clash)
    if data.get("env") and not allow_env:
        raise ConfigError(f"{file} sets variables for the engine ([env]: {', '.join(data['env'])}), which nothing "
                          f"checks: look at them, then import it with --allow-env")
    target = profile_path(path, name)
    write_checked(target, read_file_text(file), check_profile_file(target))
    return name, target, summary(data)


def is_gguf(weights):
    """Whether weights name a GGUF or a Basalt pack ("ORG/NAME:QUANT" or a .gguf/.basalt file)."""
    from qjet import gguf_names

    w = str(weights or "")
    return ":" in re.sub(r"^[A-Za-z]:[\\/]", "", w) or w.lower().endswith(gguf_names.FILES)


def base_profile(weights, hf_home=None):
    """The shipped profile for the model and format of these weights."""
    return models.of(family_of(weights, hf_home)).profile(is_gguf(weights))


# ------------------------------------------------------------ by variable (the tray app)


def vars_answer(cfg, profile=None):
    """The settings of a profile by variable, as the tray app shows them: {variable: {value (text, null: unset),
    source, in_file}}, with the chosen profile and the profiles."""
    r = cfg.resolve(profile)
    out = {}
    for s in SCHEMA:
        if s.env:
            src = r.sources[s.key]
            value = r.values[s.key] if s.key != "profile" else r.profile
            out[s.env] = {"value": masked(s.key, s.to_env(value)), "source": src, "global": is_global(s),
                          "in_file": src == "global" or src.startswith("profile ")}
    return {"file": str(cfg.path), "profile": r.profile, "chosen": cfg.profile_name(), "family": r.family,
            "notes": r.notes, "profiles": cfg.profiles(), "vars": out}


# ------------------------------------------------------------ documentation


def schema_markdown():
    """The settings as Markdown, one table per table of the files, with their meaning in detail (settings_doc.py):
    the sections "Global settings" and "Profile settings" of docs/configuration.md."""
    from settings_doc import DETAILS

    # (which model a setting is for, where the family alone does not say all)
    only_for = {"model.mmproj": "both (GGUF weights)", "model.lora": "all but NemoChonk", "engine.act_a4x2": "Qwen3.8-27B: NVFP4 weights"}
    titles = {"model": "`[model]`: the model", "engine": "`[engine]`: memory and the engine",
              "scheduler": "`[scheduler]`: requests at once", "request_defaults": "`[request_defaults]`: a request's options"}
    out = ["## Global settings", "",
           "The top level and `[server]` of the file: the server and the machine, the same whatever profile runs, for "
           "both models.", "",
           "**Key** is the name in the file (under `[server]`, except `profile`). **Variable** is the environment "
           "variable of the same setting, which wins over the file: for `.env` with Docker, the shell, or a test run; "
           "the code reads the variables, and the server sets them from the file.", ""]

    def table(rows, keyed, model_column):
        out.extend(["| Key | Variable | " + ("Models | " if model_column else "") + "Default | Takes effect | Meaning |",
                    "| --- | --- | " + ("--- | " if model_column else "") + "--- | --- | --- |"])
        for s in rows:
            if s.auto is not None:
                d = s.auto
            elif isinstance(s.default, dict):
                d = "; ".join(f"{FAMILY_NAMES.get(f, f)} `{toml_value(v) if v is not None else 'auto'}`"
                              for f, v in s.default.items())
            else:
                d = "unset" if s.default is None else f"`{toml_value(s.default)}`"
            apply = {"now": "at once", "engine": "engine restart", "server": "server restart"}[s.apply]
            if s.section == "request_defaults":
                apply = "the next request"
            meaning = DETAILS.get(s.key) or (s.doc + ("" if s.kind != "choice" else f": {', '.join(f'`{c}`' for c in s.choices)}"))
            meaning = re.sub(r"(?<!\\)[|]", r"\\|", meaning)  # (a | of the text, not one already escaped)
            which = ""
            if model_column:
                which = only_for.get(s.key) or ", ".join(FAMILY_NAMES[f] for f in s.families or ()) or "both"
                which += " | "
            out.append(f"| `{keyed(s)}` | {f'`{s.env}`' if s.env else ''} | {which}{d} | {apply} | {meaning} |")
        out.append("")

    table([s for s in SCHEMA if is_global(s)], lambda s: s.key.replace("server.", ""), False)
    out += ["## Profile settings", "",
            "The tables of a profile's file (`[model]` and so on; the top level has `description`). Each setting but `[request_defaults]` also has a variable, which wins over every profile. "
            "**Models** says which model a setting is for: a setting of the other model's is ignored (the server's "
            "log and `config.py show` say so), and a default that differs by model is given for each.", ""]
    for sec in ("model", "engine", "scheduler", "request_defaults"):
        out += [f"### {titles[sec]}", ""]
        table([s for s in SCHEMA if s.section == sec], lambda s: s.name, True)
    return "\n".join(out)


# ------------------------------------------------------------ command line


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="the user's file (default: QJET_CONFIG, else config/qjet.toml)")
    ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("show")
    p.add_argument("--profile")
    sub.add_parser("list")
    p = sub.add_parser("env")
    p.add_argument("--profile")
    p = sub.add_parser("set")
    p.add_argument("key")
    p.add_argument("value", nargs="?")
    p.add_argument("--profile")
    p.add_argument("--unset", action="store_true")
    p = sub.add_parser("copy")
    p.add_argument("name")
    p.add_argument("new")
    p = sub.add_parser("export")
    p.add_argument("name")
    p = sub.add_parser("import")
    p.add_argument("file")
    p.add_argument("--name")
    p.add_argument("--allow-env", action="store_true")
    p.add_argument("--replace", action="store_true")
    p = sub.add_parser("vars")
    p.add_argument("--profile")
    sub.add_parser("schema")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "schema":
            print(schema_markdown())
            return 0
        path = pathlib.Path(a.config) if a.config else user_path()
        if a.cmd == "vars":
            print(json.dumps(vars_answer(Config(path=path), a.profile)))
            return 0
        if a.cmd == "copy":
            target = copy_profile(path, a.name, a.new)
            print(json.dumps({"ok": True, "file": str(target)}) if a.json else f"{a.new}: {target}")
            return 0
        if a.cmd == "export":
            cfg = Config(path=path)
            cfg.table(a.name)  # (exists)
            sys.stdout.flush()  # (the file's bytes as they are, whatever the console's encoding)
            sys.stdout.buffer.write(cfg.files[cfg.canonical(a.name)].read_bytes())
            sys.stdout.buffer.flush()
            return 0
        if a.cmd == "import":
            name, target, lines = import_profile(path, a.file, a.name, a.allow_env, a.replace)
            if a.json:
                print(json.dumps({"ok": True, "name": name, "file": str(target), "summary": lines}))
            else:
                print(f"profile {name}: {target}")
                for line in lines:
                    print(f"  {line}")
                print(f"choose it with: python frontend/config.py set profile {name}")
            return 0
        if a.cmd == "set":
            if a.unset:
                value = None
            elif a.value is None:
                raise ConfigError("set: a value (or --unset)")
            else:
                try:
                    value = tomllib.loads(f"v = {a.value}")["v"]
                except tomllib.TOMLDecodeError:
                    value = a.value  # (a bare string)
            set_value(path, a.key, value, a.profile)
            print(json.dumps({"ok": True, "file": str(path)}) if a.json else f"{a.key} written to {path}")
            return 0
        cfg = Config(path=path)
        if a.cmd == "list":
            listed = cfg.profiles()
            if a.json:
                print(json.dumps({"profile": cfg.profile_name(), "file": str(cfg.path), "profiles": listed}))
            else:
                for e in listed:
                    mark = "*" if e["name"] == cfg.profile_name() else " "
                    print(f"{mark} {e['name']:24} {e['source']:8} {e.get('error') or e['description']}")
            return 0
        r = cfg.resolve(a.profile)
        if a.cmd == "env":
            env = r.environ()
            if a.json:
                print(json.dumps(env))
            else:
                for k, v in env.items():
                    if v is not None:
                        print(f"{k}={v}")
            return 0
        if a.json:
            print(json.dumps(r.as_json()))
        else:
            print(f"profile: {r.profile}  id in the API: {r.model_id}  model family: {r.family}  file: {cfg.path}")
            for s in SCHEMA:
                if s.key == "profile":
                    continue
                v = r.values[s.key]
                print(f"  {s.key:36} {'unset' if v is None else toml_value(v):28} {r.sources[s.key]}")
            for k, v in r.raw_env.items():
                print(f"  env.{k:32} {v:28} profile")
            for n in r.notes:
                print(f"note: {n}")
        return 0
    except ConfigError as e:
        if a.json:
            print(json.dumps({"error": str(e)}))
        else:
            print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
