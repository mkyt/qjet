"""Qwen4-35B-A3B (libqwen4: GGUFs and the NVFP4 release): Qwen's chat format, images and videos with its own reasoning efforts. Its drafter is
the one QWEN4_SPEC names, DFlash 2 by default, on or off with SPEC."""

import os

import chat
from models.base import Model


class Qwen4(Model):
    family = "qwen4_moe"
    name_pattern = "qwen4"
    # KV: FP8 passes its quality gate (about FP16's KL against llama.cpp, NVFP4 +35%). 4 requests: each beyond the first
    # has a parking area of about 87 MiB taken from the KV.
    defaults = {"model.spec": "dflash2", "model.vision": "host",
                "engine.kv_dtype": "fp8", "engine.max_tokens": 262144, "engine.max_seqs": 4, "engine.prefill_chunk": 5376,
                "request_defaults.top_k": 20}
    renamed_kv = {"bf16": "fp16"}  # (what fp16 was called up to v0.15.0)
    planner = "pool"
    efforts = chat.QWEN4_EFFORT

    def engine_files(self, weights, path, gguf, spec, env):
        # The GGUF, the vision tower of the mmproj GGUF next to it (the release: its own), and one drafter (the other's
        # VRAM goes to the KV). The n-gram table: model.ple_table's file, else the model's own, which the engine finds;
        # for the release, that of the tested GGUF.
        from qjet.paths import engine_source, qwen4_spec_drafts, release_table, table_path

        source = str(gguf) if gguf else engine_source(weights)
        if value := os.environ.get("QWEN4_PLE_TABLE"):
            env["QWEN4_PLE_TABLE"] = str(table_path(value))
        elif not gguf:
            env["QWEN4_PLE_TABLE"] = str(release_table())
        if spec != "none" and self.own_draft():
            return source, str(self.draft_dir("dflash2"))
        return source, qwen4_spec_drafts(source) or None if spec != "none" else None

    def own_draft(self):
        """Whether the drafter is model.draft_model's (model.drafter unset or dflash:D)."""
        return bool(os.environ.get("QJET_DRAFT_MODEL")) and (os.environ.get("QWEN4_SPEC") or "dflash").startswith("dflash")

    def drafter(self, spec):
        from qjet.checkpoints import QWEN4_DFLASH2

        return QWEN4_DFLASH2  # (the MTP GGUF is a file of the model's repository, or in the release: scripts/download_weights.py)

    def has_draft(self, spec, weights):
        from qjet import paths

        if self.own_draft():
            return super().has_draft("dflash2", weights)
        return paths.qwen4_drafts(paths.gguf_path(weights) or paths.engine_source(weights)) is not None
