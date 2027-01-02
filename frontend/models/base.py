"""What the frontend asks of a model (models/__init__.py). The defaults here are those of Qwen's chat format and image
processing, which two of the models share.

Only the standard library is imported at the top: config.py, plan.py and the configurator import this without the
server's packages."""

import functools
import hashlib
import os
import pathlib
import re
import tomllib

import chat


class Expansion:
    """A prompt's ids while its images and videos are expanded (server.Images.prepare). spans: (first position, rows,
    columns) of each image and each pair of video frames; srcs: what the engine process encodes for each span
    (worker.Scheduler._decode); videos: (encoded video, videoproc.Plan)."""

    def __init__(self, pads, max_pixels, encode):
        self.pads, self.max_pixels, self.encode = pads, max_pixels, encode
        self.out, self.spans, self.srcs, self.videos = [], [], [], []

    def rows(self, key, rows, cols, source, **kw):
        """A span of rows * cols tokens whose ids follow from `key` (bytes: the prefix cache compares ids)."""
        from qjet.image_tokens import image_token_ids

        self.spans.append((len(self.out), rows, cols))
        self.srcs.append(source)
        self.out.extend(image_token_ids(key, rows * cols, **kw))


class Model:
    # ------------------------------------------------------------ start settings

    family = None          # the model_type of its checkpoints (paths.model_type), the names of its two files here
    name_pattern = None    # what its weights are called, for weights that are not downloaded
    defaults = {}          # {setting key: built-in default} where the models differ (config.SCHEMA)
    visions = ("host", "fp8", "bf16", "off")  # the values of VISION, as the pages list them
    renamed_kv = {}        # {a KV_DTYPE value of an older version: today's}
    extra_weights = ()     # weights offered beside the profile's own
    # Who sizes its memory before a start: the engine library ("engine", q27lib.Engine.plan), or the numbers in the
    # model's file: moe_plan.py ("split": experts between VRAM and host RAM), pool_plan.py ("pool": the KV takes what is left).
    planner = "engine"

    @functools.cached_property
    def facts(self):
        """Its FAMILY.toml."""
        with open(pathlib.Path(__file__).with_name(self.family + ".toml"), "rb") as f:
            return tomllib.load(f)

    name = property(lambda self: self.facts["name"])
    max_context = property(lambda self: self.facts["max_tokens"])
    max_seqs = property(lambda self: self.facts["max_seqs"][1])
    kv_dtypes = property(lambda self: self.facts["kv_dtypes"])
    specs = property(lambda self: self.facts["specs"])
    video = property(lambda self: self.facts.get("video", True))

    def choices(self, key, every):
        """What it takes of the values `every` of a setting (its key in config.SCHEMA), as the pages list them."""
        if key == "model.vision":
            return tuple(self.visions)
        if key == "model.drafter":
            return tuple(self.facts.get("drafters") or every or ()) or None
        own = {"model.spec": self.specs, "engine.kv_dtype": self.kv_dtypes}.get(key)
        return every if own is None else tuple(v for v in every if v in own)

    def is_named(self, weights):
        return bool(self.name_pattern and re.search(self.name_pattern, weights or "", re.I))

    def profile(self, gguf):
        """The shipped profile weights of this format run with when none is chosen."""
        return self.facts["profiles"]["gguf" if gguf else "safetensors"]

    def default_spec(self, downloaded):
        """SPEC when unset. downloaded(pin): whether a checkpoint of qjet.paths is there."""
        return self.defaults["model.spec"]

    def start_spec(self, downloaded):
        """SPEC when unset, for these variables: naming a DFlash 2 drafter (model.draft_model) asks for it."""
        named = os.environ.get("QJET_DRAFT_MODEL") and "dflash2" in self.specs
        return "dflash2" if named else self.default_spec(downloaded)

    def spec_note(self, spec):
        """What to tell about a spec the default chose (default_spec), or None."""
        return None

    def prefill_chunk(self, model):
        """PREFILL_CHUNK when unset. model: the file or directory the engine opens."""
        return self.defaults.get("engine.prefill_chunk", 2048)

    # ------------------------------------------------------------ weights

    lora = True  # LoRA adapters (model.lora)

    def engine_files(self, weights, path, gguf, spec, env):
        """(model, draft) as q27_create takes them, for weights whose model directory is `path` (gguf: their GGUF file,
        or None); draft None: no speculative decoding. May add to `env`, the variables the engine starts with.
        FileNotFoundError when a file is missing."""
        raise NotImplementedError

    def drafter(self, spec):
        """The checkpoint (of qjet.paths) that is the drafter of spec, or None: the model's own weights have it."""
        return None

    def draft_dir(self, spec):
        """The folder of the drafter of spec: the one model.draft_model names instead of the model's own DFlash 2 drafter,
        when the engine runs it (ValueError: why not), else drafter()'s. FileNotFoundError when it is not downloaded."""
        from qjet import drafters, paths

        name = os.environ.get("QJET_DRAFT_MODEL")
        if not name or spec != "dflash2":
            return paths.snapshot(*self.drafter(spec))
        path = paths.draft_path(name)
        if why := drafters.problem(path, self.facts["drafter"], name):
            raise ValueError(why)
        return path

    def has_draft(self, spec, weights):
        """Whether the drafter of spec is downloaded."""
        try:
            return (self.draft_dir(spec) / "config.json").is_file()
        except (FileNotFoundError, ValueError):
            return False

    def template(self, path, gguf):
        """Where its chat template comes from: the GGUF (its tokenizer.chat_template), else the model directory."""
        return gguf or path

    # ------------------------------------------------------------ chat format

    marks = chat.MARKS                # {control token: the character the detokenizer writes for it, for the parser}
    efforts = chat.REASONING_EFFORT   # {a request's reasoning_effort: the template's}
    own_reasoning = None              # the control tokens around the reasoning, of a model that opens it whatever is asked

    def turns(self, tok):
        """The token that opens a message and the one after it in a user's (None: the mark itself opens a user message),
        where the scheduler puts checkpoints (worker.Scheduler.checkpoints)."""
        return {"im_start": tok.token_id("<|im_start|>"), "user": tok.encode("user")[0]}

    def parser(self, thinking, tools):
        """The parser of a chat answer (tools None: calls stay text)."""
        return chat.OutputParser(thinking, tools, marked=True)

    def history(self, thinking):
        """A function over the rendered conversation, or None (Tokenizer.prompt_ids: post)."""
        return None

    def answer_start(self, thinking, token_id, encode):
        """Ids after the generation prompt that the template does not write."""
        return []

    def force(self, choice, thinking, token_id, encode):
        """The output a tool choice ((mode, name), chat.tool_choice_of) forces, (the token it comes after or None: at
        once, ids), or None: the start of a call, after the reasoning's end and a blank line as the template renders it."""
        text = chat.forced_call(*choice)
        if text is None:
            return None
        return (token_id(chat.THINK_END), encode("\n\n" + text)) if thinking else (None, encode(text))

    def reasoning(self, token_id, encode):
        """(The ids an output that reasons starts with, after the generation prompt; the token that ends the reasoning), for
        the thinking budget."""
        return [], token_id(chat.THINK_END)

    def grammar(self, spec, choice, tools, thinking, token_id, strict=(), single=False):
        """The grammar of a chat answer, (llguidance grammar, the tokens it comes after, one after the other, or None: from
        the first), or None. spec: the format asked for (structured.*_format) or None. While the model may call tools
        (tool_choice auto) it may do that instead; a forced call has no format. strict: the names of the tools whose calls
        must follow their schema (single: one call at most); a forced call of one of them is the grammar's, not force()'s.
        ValueError: the format or a schema cannot be used."""
        import structured

        mode, name = choice
        after = [token_id(chat.THINK_END)] if thinking else []
        marks = (token_id(chat.TOOL_START), token_id(chat.TOOL_END)) if tools and mode != "none" else None
        listed = structured.tool_list(tools, strict, name) if marks and (name in strict if name else strict) else None
        if mode in ("required", "named"):
            return listed and (structured.qwen_calls_grammar(marks, listed, single or mode == "named", lead_ws=thinking),
                               after or None)
        if spec is None:  # (text is free: the grammar starts at the first call)
            return listed and (structured.qwen_calls_grammar(marks, listed, single, opened=True), after + [marks[0]])
        return structured.grammar(spec, lead_ws=thinking, calls=marks, tools=listed, single=single), after or None

    # ------------------------------------------------------------ images and videos

    pad_tokens = ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>")

    def pads(self, tok):
        """The ids of pad_tokens: what the template writes for an image, for a video (None: no videos), then the marks
        add_image and add_video write."""
        return tuple(t and tok.token_id(t) for t in self.pad_tokens)

    def image_processor(self, path):
        import imageproc

        return imageproc.ImageProcessor(path)

    def video_processor(self, path):
        import videoproc

        return videoproc.VideoProcessor(path)

    def add_image(self, x, proc, raw, size):
        """Adds an image (encoded bytes, its (width, height)) to the Expansion x, in place of its pad: a token per 2 x 2
        patches; the template writes the marks around it."""
        rsize = proc.size(size, x.max_pixels)
        grid = proc.grid(rsize)
        x.rows(raw + repr((list(grid), x.max_pixels)).encode(), grid[1] // 2, grid[2] // 2, ("image", raw, rsize, proc.norm))

    def add_video(self, x, proc, raw, plan):
        """Adds a video with its videoproc.Plan: each pair of frames is an image after its time as text."""
        _, _, vstart, vend = x.pads
        pairs, gh, gw = plan.grid
        key = hashlib.sha256(raw).digest()
        for g in range(pairs):
            x.out.extend(x.encode(f"<{plan.times[g]:.1f} seconds>"))
            x.out.append(vstart)
            x.rows(pair_key(key, plan, g), gh // 2, gw // 2, ("video", len(x.videos), g, proc.norm))
            x.out.append(vend)


def pair_key(video, plan, g):
    """The key of pair g of a video (its digest): the pair's own frames, as plans of other options may share the grid."""
    return video + repr((plan.grid, plan.size, g, plan.indices[2 * g:2 * g + 2])).encode()
