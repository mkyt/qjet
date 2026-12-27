"""Qwen3.8-27B (libq27): Qwen's chat format, images and videos as base.Model has them; DSpine or DFlash 2 as drafter."""

from models.base import Model


class Qwen38(Model):
    family = "qwen3_5"
    gguf_profile = "qwen3.8-27b-gguf"
    defaults = {"model.spec": None, "model.vision": "host", "model.served_model_name": "qwen3.8-27b",
                "engine.kv_dtype": "nvfp4", "engine.max_tokens": 262144, "engine.max_seqs": 8, "engine.prefill_chunk": 2048,
                "request_defaults.top_k": 20}

    def default_spec(self, downloaded):
        """dspine; dflash2 when only DFlash2 is downloaded (a checkout updated from before DSpine became the default,
        whose weights folder has DFlash2 alone: the server still starts, and logs how to get DSpine)."""
        from qwen27b.paths import DFLASH2, DSPINE

        return "dflash2" if not downloaded(DSPINE) and downloaded(DFLASH2) else "dspine"

    def spec_note(self, spec):
        if spec == "dflash2":
            return ("the DSpine draft (the default) is not downloaded, so the DFlash2 draft is used: "
                    "scripts/download-weights.sh gets DSpine (4.1 GB), or set SPEC=dflash2 to keep DFlash2")
        return None

    def engine_files(self, weights, path, gguf, spec, env):
        from qwen27b.paths import DRAFTS, snapshot

        return str(path), str(snapshot(*DRAFTS[spec])) if spec in DRAFTS else None

    def has_draft(self, spec, weights):
        from qwen27b import paths

        try:
            return (paths.snapshot(*paths.DRAFTS.get(spec, paths.DSPINE)) / "config.json").is_file()
        except FileNotFoundError:
            return False
