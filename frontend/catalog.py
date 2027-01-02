"""What the configurator knows of the models and the settings: a file per model in frontend/models/ (its limits, the
choices it takes, the checkpoints known to work, with what was measured) and, for every setting of config.SCHEMA, how a
screen shows it (UI). Screens are built from these, not written per model: a new model is a file there, beside its
adapter (models/__init__.py), and its rows in the schema. The tests check both against the code (test_catalog.py).

A model's file:
  family, name, summary (lines for its card), base_repos (Hugging Face repositories its derivatives name as their base
  model), default_profile (the shipped profile a choice of the model starts from), profiles (the shipped profile of each
  format, safetensors and gguf: what weights run with when no profile is chosen), max_tokens,
  vram_max_tokens (the longest context without host RAM, when lower), max_seqs = [low, high], kv_dtypes, kv_note (what the
  types mean for the model, under the choice), specs,
  drafters (model.drafter values), video (false: images only), [split] (experts split between VRAM and host RAM: moe_plan.py), [pool] (pool_plan.py), host_ram (whether host RAM can take KV or weights), quality_mode (engine.act_a4x2),
  [kv_bytes_per_token] (by engine.kv_dtype: the labels of the choice; plan.py sizes the KV in host RAM from it, moe_plan.py the KV), vocabulary and added_tokens
  (digests of the tokenizer: qjet/gguf_tokenizer.py's vocabulary_digest; basalt_tokenizer: both, as Basalt packs write it), [templates] ({digest: name} of the chat
  templates known), [files] (GB another choice downloads: dspine, dflash2, mtp, mmproj) and [[checkpoints]]: weights
  (the WEIGHTS value), label, repo, format (nvfp4, gguf), size_gb, vram_gib (GiB of VRAM the weights take: plan.py
  sizes the context the VRAM holds from it, against the default checkpoint's), dense_gib, experts_gib, cpu_experts
  (MXFP4 experts, which the CPU computes) and speeds ([[GiB of experts in host RAM, tok/s]]) with [split], quality, decode, measured (QJet measured
  it; the configurator's Models page lists the measured ones and those in the folder), tested (the repository's commit it was measured at), default,
  profile.
"""

import config
import models as adapters

# How a screen shows each setting: label, group, level (basic: the first screen; advanced: a model's settings; dev:
# only in the list of all settings, where every setting can be changed), unit, and requires (the setting means something only when another has a value:
# {key: value} or {key: "!value"}, "!" for "not", ">0" for a positive number).
UI = {
    "profile": ("Preset", "model", "basic", None, None),
    "server.host": ("Address to listen on", "server", "basic", None, None),
    "server.port": ("Port", "server", "basic", None, None),
    "server.hf_home": ("Models folder", "server", "basic", None, None),
    "server.api_key": ("API key", "server", "basic", None, None),
    "server.trusted_origins": ("Trusted web origins", "server", "dev", None, None),
    "server.engine_autostart": ("Load the model at the start", "server", "advanced", None, None),
    "server.idle_unload_s": ("Free the VRAM after idle", "server", "basic", "s", None),
    "server.model_switch": ("Requests can switch the model", "server", "basic", None, None),
    "server.model_switch_idle_s": ("Keep a model after its last response", "server", "basic", "s", {"server.model_switch": True}),
    "server.stats_sample_s": ("GPU sampling interval", "server", "dev", "s", None),
    "server.api_dump_dir": ("Write requests to a folder", "server", "dev", None, None),
    "server.wddm_margin_gib": ("VRAM kept for the display", "server", "advanced", "GiB", None),
    "server.ram_reserve_gib": ("Host RAM kept free", "server", "advanced", "GiB", None),
    "server.load_threads": ("Threads reading the weights", "server", "dev", None, None),
    "server.open_ui": ("Open the stats page at the start", "server", "dev", None, None),
    "model.weights": ("Weights", "model", "basic", None, None),
    "model.spec": ("Speculative decoding", "speculative", "advanced", None, None),
    "model.drafter": ("Drafter", "speculative", "advanced", None, None),
    "model.draft_model": ("DFlash 2 drafter from", "speculative", "advanced", None, None),
    "model.vision": ("Images and video", "multimodal", "basic", None, None),
    "model.lora": ("LoRA adapters", "model", "advanced", None, None),
    "model.ple_table": ("N-gram table (PLE) from", "model", "advanced", None, None),
    "model.mmproj": ("Vision tower file (GGUF)", "multimodal", "dev", None, None),
    "model.served_model_name": ("Model name in the API", "model", "advanced", None, None),
    "model.aliases": ("Other names in the API", "model", "advanced", None, {"server.model_switch": True}),
    "engine.kv_dtype": ("KV cache type", "memory", "advanced", None, None),
    "engine.max_tokens": ("Context per request", "memory", "basic", "tokens", None),
    "engine.max_tokens_fit": ("Lower the context to what fits", "memory", "dev", None, None),
    "engine.max_seqs": ("Requests at once", "memory", "basic", None, None),
    "engine.vram_budget_gib": ("VRAM budget", "memory", "advanced", "GiB", None),
    "engine.min_kv_tokens": ("Smallest KV pool to start", "memory", "advanced", "tokens", None),
    "engine.kv_pool_tokens": ("KV cache of all requests together", "memory", "advanced", "tokens", None),
    "engine.prefill_chunk": ("Prefill chunk", "memory", "dev", "tokens", None),
    "engine.state_host_cache": ("Prefix cache in host RAM", "memory", "advanced", "GiB", None),
    "engine.checkpoint_interval": ("Prefix cache checkpoint interval", "memory", "dev", "tokens", None),
    "engine.ckpt_min_gap": ("Smallest gap between checkpoints", "memory", "advanced", "tokens", {"engine.state_host_cache": ">0"}),
    "engine.act_a4x2": ("Quality mode", "quality", "advanced", None, None),
    "engine.deterministic": ("Bit-identical output", "quality", "advanced", None, None),
    "engine.image_max_pixels": ("Largest image", "multimodal", "advanced", "pixels", {"model.vision": "!off"}),
    "engine.image_tokens": ("Image table rows", "multimodal", "dev", "tokens", {"model.vision": "!off"}),
    "engine.video_max_tokens": ("Tokens of a video at most", "multimodal", "advanced", "tokens", {"model.vision": "!off"}),
    "engine.video_max_frames": ("Frames of a video at most", "multimodal", "advanced", None, {"model.vision": "!off"}),
    "engine.idx_dtype": ("Sparse attention index keys", "memory", "advanced", None, None),
    "engine.ple_io": ("n-gram table read from", "memory", "advanced", None, None),
    "engine.experts_ram_gib": ("Experts in host RAM", "offload", "advanced", "GiB", None),
    "engine.experts_adapt": ("Move experts as the routing changes", "offload", "dev", None, {"engine.experts_ram_gib": ">0"}),
    "engine.experts_stage": ("Expert staging threshold", "offload", "dev", None, {"engine.experts_ram_gib": ">0"}),
    "engine.experts_lend_gib": ("VRAM experts the KV may borrow", "offload", "advanced", "GiB", None),
    "engine.kv_ram_gib": ("KV cache in host RAM", "offload", "advanced", "GiB", None),
    "engine.kv_stage_mib": ("Prefill staging range", "offload", "dev", "MiB", {"engine.kv_ram_gib": ">0"}),
    "engine.cache_disk_gib": ("Prefix cache on disk", "memory", "advanced", "GiB", {"engine.state_host_cache": ">0"}),
    "engine.cache_disk_dir": ("Folder of the prefix cache on disk", "memory", "dev", None, {"engine.cache_disk_gib": ">0"}),
    "engine.ckpt_kv_ram_gib": ("Waiting conversations' KV in host RAM", "offload", "advanced", "GiB", None),
    "scheduler.admit_kv": ("Start a request only when its KV fits", "scheduler", "advanced", None, None),
    "scheduler.kv_reserve_tokens": ("Output tokens kept free per request", "scheduler", "advanced", "tokens", None),
    "scheduler.min_seq_tps": ("Slowest speed per request", "scheduler", "advanced", "tok/s", None),
    "scheduler.decode_share": ("Decoding during a long prefill", "scheduler", "dev", None, None),
    "scheduler.sched_quantum_ms": ("Decode turn", "scheduler", "dev", "ms", None),
    "scheduler.batch_decode": ("Batched decoding", "scheduler", "dev", None, None),
    "request_defaults.temperature": ("Temperature", "sampling", "advanced", None, None),
    "request_defaults.top_p": ("top_p", "sampling", "advanced", None, None),
    "request_defaults.top_k": ("top_k", "sampling", "advanced", None, None),
    "request_defaults.min_p": ("min_p", "sampling", "advanced", None, None),
    "request_defaults.presence_penalty": ("Presence penalty", "sampling", "advanced", None, None),
    "request_defaults.frequency_penalty": ("Frequency penalty", "sampling", "advanced", None, None),
    "request_defaults.max_tokens": ("Output tokens by default", "sampling", "advanced", "tokens", None),
    "request_defaults.reasoning_effort": ("Reasoning by default", "sampling", "advanced", None, None),
    "request_defaults.chat_template_kwargs": ("Chat template options", "sampling", "dev", None, None),
}
# A line under a setting's control, where the label does not say what changes (Settings, and Get started's last step).
HELP = {
    "server.model_switch": "On: GET /v1/models lists every downloaded model, and a request that names another one loads "
                           "it (10 to 30 s; 503 while the model loaded is in use). Off: only the model in use is "
                           "listed, and it answers whatever name a request sends.",
}
# The server's variables that are no settings, so the configurator does not have them: test_catalog.py compares them with
# compose.yaml and docs/configuration.md ("Other variables"). A variable that a user should choose goes into
# config.SCHEMA and UI instead.
ENV_ONLY = {
    "where things are, or set by the program that starts the server": (
        "QJET_CONFIG", "SERVE_TAG", "QJET_DEVICE_FREE_BYTES"),
    "tuning of Qwen3.8-27B's drafts": (
        "Q27_DRAFT_BLOCK", "Q27_DRAFT_WINDOW", "Q27_DRAFT_QUANT", "Q27_DRAFT_VOCAB", "Q27_SPEC_ADAPT", "Q27_SPEC_ADAPT_BATCH",
        "Q27_SPEC_ADAPT_BATCH_ALPHA", "Q27_SPEC_ADAPT_HYST", "Q27_SPEC_ADAPT_PERIOD", "Q27_SPEC_CUT", "Q27_SPEC_TREE",
        "Q27_SPEC_EXTEND", "Q27_BATCH_DEV_ROWS"),
    "the engine's internals": (
        "QJET_ATTN_FP8", "QJET_ATTN_FP4_STAGE", "QJET_ATTN_TC_F8", "Q27_LM_HEAD_A4X2", "Q27_MLP_FUSED", "QJET_NVDEC_WAKE",
        "QJET_ROW_READ_THREADS", "QJET_ROW_READ_SPLIT", "QJET_ROW_READ_STATS"),
}
GROUPS = ("server", "model", "memory", "offload", "speculative", "multimodal", "quality", "scheduler", "sampling")
LEVELS = ("basic", "advanced", "dev")


def models():
    """{family: the model's file as a dict}, in the order the screens list them (config.FAMILIES)."""
    return {m.family: m.facts for m in adapters.ALL}


def known_checkpoints():
    """{weights: (family, checkpoint)} of every model's checkpoints known to work."""
    return {c["weights"]: (fam, c) for fam, m in models().items() for c in m.get("checkpoints", [])}


KV_NAMES = {"nvfp4": "NVFP4", "fp8k_nvfp4v": "FP8 K + NVFP4 V", "fp8": "FP8", "int8": "INT8", "bf16": "BF16", "fp16": "FP16"}


def kv_labels(model):
    """{engine.kv_dtype value: how the page names it, with its size} of a model's KV types."""
    return {t: f"{KV_NAMES[t]}, {model.facts['kv_bytes_per_token'][t] / 1024:.3g} KiB per token" for t in model.kv_dtypes}


def setting_ui(key):
    """How a screen shows a setting: {label, group, level, unit, requires, help}."""
    label, group, level, unit, requires = UI[key]
    return {"label": label, "group": group, "level": level, "unit": unit, "requires": requires, "help": HELP.get(key)}


def applies(key, family):
    """Whether a setting means something for a model (config.Setting.families)."""
    s = config.BY_KEY[key]
    return not s.families or family in s.families


def schema_json(family=None):
    """The settings as the configurator's page builds its rows from: the schema's facts and the UI's, only those of
    `family` when given."""
    model = adapters.BY_FAMILY.get(family)
    rows = []
    for s in config.SCHEMA:
        if family and not applies(s.key, family):
            continue
        images_only = model is not None and not model.video
        if images_only and s.key.startswith("engine.video_"):
            continue
        if s.key == "model.lora" and model is not None and not model.lora:
            continue
        choices = model.choices(s.key, s.choices) if model else s.choices
        rows.append({"key": s.key, "env": s.env, "kind": s.kind, "choices": list(choices) if choices else None,
                     "lo": s.lo, "hi": s.hi, "apply": s.apply, "families": s.families, "global": config.is_global(s),
                     "default": s.default_for(family) if family else s.default, "auto": s.auto, "doc": s.doc, **setting_ui(s.key),
                     **({"labels": kv_labels(model), "help": model.facts["kv_note"]} if model and s.key == "engine.kv_dtype" else {}),
                     **({"label": "Images"} if images_only and s.key == "model.vision" else {})})
    return rows
