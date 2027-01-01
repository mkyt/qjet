"""NemoChonk Nano 95B A7B (Mistral 5 Nano; libnemochonk: the release or a GGUF): Mistral's chat format
(nemochonk_chat.py), images without videos, a DFlash 2 drafter or the checkpoint's MTP block, experts split between VRAM and host
RAM (moe_plan.py)."""

import os

import nemochonk_chat
from models.base import Model


class NemoChonk(Model):
    family = "nemochonk"
    name_pattern = "nemochonk"
    # KV: FP8, what the release is trained for. Context: its KV takes VRAM from the experts, and they RAM from a PC with
    # 32 GB for the server. Prefill: a pass reads the experts in host memory once, so the longest one.
    defaults = {"model.spec": "dflash2", "model.vision": "disk",
                "engine.kv_dtype": "fp8", "engine.max_tokens": 131072, "engine.max_seqs": 8, "engine.prefill_chunk": 16384,
                "request_defaults.top_k": 0}
    visions = ("disk", "host", "off")
    extra_weights = ("nemochonk",)  # (the release beside a GGUF)
    planner = "split"
    lora = False
    marks = nemochonk_chat.NEMOCHONK_MARKS
    efforts = nemochonk_chat.NEMOCHONK_EFFORT
    own_reasoning = (nemochonk_chat.THINK, nemochonk_chat.THINK_END)
    pad_tokens = ("[IMG]", None, None, None)  # (its lines' ends are part of the image)

    def prefill_chunk(self, model):
        """The engine takes a shorter one when host memory is short. A GGUF runs in chunks as the other models."""
        return 2048 if str(model).endswith(".gguf") else self.defaults["engine.prefill_chunk"]

    def default_spec(self, downloaded):
        """dflash2; the checkpoint's MTP block while the drafter is not downloaded (weights from before it was the default)."""
        return "dflash2" if downloaded(self.drafter("dflash2")) else "mtp"

    def spec_note(self, spec):
        if spec == "mtp":
            return ("the DFlash 2 drafter (the default) is not downloaded, so the checkpoint's MTP block drafts: "
                    "scripts/download-weights.sh gets the drafter (1.1 GB), or set SPEC=mtp to keep the MTP block")
        return None

    def engine_files(self, weights, path, gguf, spec, env):
        from qwen27b.paths import engine_source

        env["NEMOCHONK_DRAFTS"] = os.environ.get("NEMOCHONK_DRAFTS") if spec != "none" else "0"
        if spec == "dflash2":  # (the engine leaves the MTP block out)
            return engine_source(weights), str(self.draft_dir(spec))
        return engine_source(weights), "mtp" if spec != "none" else None

    def drafter(self, spec):
        from qwen27b.paths import NEMOCHONK_DFLASH2

        return NEMOCHONK_DFLASH2 if spec == "dflash2" else None  # (the MTP block: the checkpoint's own)

    def has_draft(self, spec, weights):
        return super().has_draft(spec, weights) if spec == "dflash2" else True

    def template(self, path, gguf):
        """Always the server's own template, in the model directory (paths.NEMOCHONK_TEMPLATE)."""
        return path

    # ------------------------------------------------------------ chat format

    def turns(self, tok):
        return {"im_start": tok.token_id("[INST]"), "user": None}

    def parser(self, thinking, tools):
        return nemochonk_chat.NemoChonkParser(thinking, tools, marked=True)

    def force(self, choice, thinking, token_id, encode):
        """None: a forced call is grammar()'s, as the model may reason before it or not."""
        return None

    def reasoning(self, token_id, encode):
        return [token_id(nemochonk_chat.THINK)], token_id(nemochonk_chat.THINK_END)

    def grammar(self, spec, choice, tools, thinking, token_id, strict=(), single=False):
        """One grammar from the first token on, `[THINK]...[/THINK]` included, since the model chooses whether to reason.
        Without thinking too: the model has no such mode (the prompt asks for low effort and the parser leaves the
        reasoning out), and an answer whose grammar forbids the reasoning is whitespace and repeated words."""
        import structured

        mode, name = choice
        forced = mode in ("required", "named")
        ids = [token_id(t) for t in (nemochonk_chat.THINK, nemochonk_chat.THINK_END, nemochonk_chat.CALL, nemochonk_chat.ARGS)]
        listed = structured.tool_list(tools, strict, name) if tools and mode != "none" else []
        held = any(schema for _, schema in listed)
        if spec is None and not forced:  # (text is free: the grammar starts at the first call)
            return (structured.nemochonk_calls_grammar(ids, listed, single), [ids[2]]) if held else None
        return structured.nemochonk_grammar(None if forced else spec, ids, listed), None

    # ------------------------------------------------------------ images

    def image_processor(self, path):
        import imageproc

        return imageproc.NemoChonkImageProcessor(path)

    def add_image(self, x, proc, raw, size):
        """A token per cell and one per line's end; the engine resizes the image itself."""
        gh, gw = proc.cells(size, x.max_pixels)
        x.rows(raw + repr((gh, gw)).encode(), gh, gw + 1, ("image", raw, None, proc.norm), vocab=262144)
