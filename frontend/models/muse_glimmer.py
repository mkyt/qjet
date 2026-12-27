"""Muse Glimmer 1.5 30B (libglimmer): messages with recipients (glimmer_chat.py), Lanczos-resized images, videos with
their own marks; its DFlash 2 as drafter."""

import hashlib

import glimmer_chat
from glimmer_chat import EOM, MESSAGE, START
from models.base import Model, pair_key


class MuseGlimmer(Model):
    family = "muse_glimmer"
    name_pattern = "glimmer"
    # KV: FP8 for its global layers (KL to SGLang as BF16's, NVFP4 +10%), with which 1M tokens fit with 8 requests.
    defaults = {"model.spec": None, "model.vision": "host", "model.served_model_name": "muse-glimmer-1.5-30b",
                "engine.kv_dtype": "fp8", "engine.max_tokens": 1048576, "engine.max_seqs": 8, "request_defaults.top_k": 64}
    marks = glimmer_chat.GLIMMER_MARKS
    efforts = glimmer_chat.GLIMMER_EFFORT
    pad_tokens = ("<|patch|>", "<|video|>", "<|image_start|>", "<|image_end|>", "<|vid_start|>", "<|vid_frame_separator|>",
                  "<|vid_end|>")

    def default_spec(self, downloaded):
        from qwen27b.paths import GLIMMER_DFLASH2

        return "dflash2" if downloaded(GLIMMER_DFLASH2) else "none"

    def engine_files(self, weights, path, gguf, spec, env):
        from qwen27b.paths import GLIMMER_DFLASH2, snapshot

        return str(path), str(snapshot(*GLIMMER_DFLASH2)) if spec != "none" else None

    def has_draft(self, spec, weights):
        from qwen27b import paths

        try:
            return (paths.snapshot(*paths.GLIMMER_DFLASH2) / "config.json").is_file()
        except FileNotFoundError:
            return False

    # ------------------------------------------------------------ chat format

    def turns(self, tok):
        return {"im_start": tok.token_id(START), "user": tok.encode("user")[0]}

    def parser(self, thinking, tools):
        return glimmer_chat.GlimmerParser(thinking, tools, marked=True)

    def history(self, thinking):
        return None if thinking else glimmer_chat.with_empty_reasoning

    def answer_start(self, thinking, token_id, encode):
        """Thinking off (its template has no switch): an empty reasoning message after the generation prompt, so the
        output starts with the next message (`<|start|>assistant to=...`)."""
        return [] if thinking else encode(" to=self") + [token_id(MESSAGE), token_id(EOM)]

    def force(self, choice, thinking, token_id, encode):
        """After the first message, the reasoning: its <|eom|>. A required call is grammar()'s."""
        text = glimmer_chat.forced_call(*choice)
        return None if text is None else (token_id(EOM) if thinking else None, encode(text))

    def grammar(self, spec, choice, tools, thinking, token_id):
        """The messages after the reasoning: the answer to the user, or tool calls."""
        import structured
        from chat import tool_schemas

        if choice[0] == "named" or (spec is None and choice[0] != "required"):
            return None
        ids = [token_id(t) for t in (START, MESSAGE, EOM)]
        g = (structured.glimmer_calls_grammar(ids, list(tool_schemas(tools))) if choice[0] == "required" else
             structured.grammar(spec, glimmer=(ids, bool(tools) and choice[0] == "auto")))
        return g, ids[2] if thinking else None

    # ------------------------------------------------------------ images and videos

    def image_processor(self, path):
        import imageproc

        return imageproc.GlimmerImageProcessor(path)

    def video_processor(self, path):
        import videoproc

        return videoproc.GlimmerVideoProcessor(path)

    def add_image(self, x, proc, raw, size):
        """Its template writes one <|patch|>: <|image_start|>, the rows, <|image_end|>."""
        x.out.append(x.pads[2])
        super().add_image(x, proc, raw, size)
        x.srcs[-1] += (proc.resample,)
        x.out.append(x.pads[3])

    def add_video(self, x, proc, raw, plan):
        """<|vid_start|>, per pair its time and tokens, a separator; <|vid_end|> after the last. The tower averages a
        pair's output over pool x pool patches."""
        start, separator, end = x.pads[4:]
        pairs, gh, gw = plan.grid
        key = hashlib.sha256(raw).digest()
        x.out.append(start)
        for g in range(pairs):
            x.out.extend(x.encode(f"Time: {plan.times[g]:.1f}s"))
            x.rows(pair_key(key, plan, g), gh // (2 * proc.pool), gw // (2 * proc.pool), ("video", len(x.videos), g, proc.norm))
            x.out.append(separator if g < pairs - 1 else end)
