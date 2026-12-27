"""Qwen4-35B-A3B (libqwen4, GGUFs): Qwen's chat format, images and videos with its own reasoning efforts. Its drafter is
the one QWEN4_SPEC names, DFlash 2 by default, on or off with SPEC."""

import os

import chat
from models.base import Model


class Qwen4(Model):
    family = "qwen4_moe"
    name_pattern = "qwen4"
    # KV: FP8 passes its quality gate (about FP16's KL against llama.cpp, NVFP4 +35%). 4 requests: each beyond the first
    # has a parking area of about 87 MiB taken from the KV.
    defaults = {"model.spec": "dflash2", "model.vision": "host", "model.served_model_name": "qwen4-35b-a3b",
                "engine.kv_dtype": "fp8", "engine.max_tokens": 262144, "engine.max_seqs": 4, "request_defaults.top_k": 20}
    renamed_kv = {"bf16": "fp16"}  # (what fp16 was called up to v0.15.0)
    planner = None
    efforts = chat.QWEN4_EFFORT

    def engine_files(self, weights, path, gguf, spec, env):
        # The GGUF, the vision tower of the mmproj GGUF next to it, and one drafter (the other's VRAM goes to the KV).
        # The n-gram table: model.ple_table's file (else the engine finds the model's own).
        from qwen27b.paths import qwen4_spec_drafts, table_path

        if value := os.environ.get("QWEN4_PLE_TABLE"):
            env["QWEN4_PLE_TABLE"] = str(table_path(value))
        return str(gguf), qwen4_spec_drafts(gguf) or None if spec != "none" else None

    def drafter(self, spec):
        from qwen27b.paths import QWEN4_DFLASH2

        return QWEN4_DFLASH2  # (the MTP GGUF is a file of the model's repository: scripts/download_weights.py)

    def has_draft(self, spec, weights):
        from qwen27b import paths

        return paths.qwen4_drafts(paths.gguf_path(weights)) is not None
