"""The model directories the server reads for weights that are not one themselves (a GGUF, a Basalt pack, the releases of
NemoChonk Nano and Qwen4-35B-A3B): a tokenizer, a chat template and the configuration files, made once from what the
weights have."""

import hashlib
import json
import os
import pathlib
import shutil
import tempfile

from . import gguf_tokenizer, ggufmeta, releases

NEMOCHONK_TEMPLATE = gguf_tokenizer.TEMPLATES / "nemochonk.jinja"  # (neither ships one we use)

# Files a GGUF stands for that the server reads from a model directory, made from its header (gguf_model_dir): the
# image processing of its vision tower (Qwen3.8-27B's and Qwen4-35B-A3B's are the same ViT) and the video's.
_PREPROCESSOR = {"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5],
                 "image_std": [0.5, 0.5, 0.5], "processor_class": "Qwen3VLProcessor"}
PREPROCESSOR = dict(_PREPROCESSOR, size={"longest_edge": 16777216, "shortest_edge": 65536},
                    image_processor_type="Qwen2VLImageProcessorFast")
VIDEO_PREPROCESSOR = dict(_PREPROCESSOR, size={"longest_edge": 25165824, "shortest_edge": 4096},
                          video_processor_type="Qwen3VLVideoProcessor")
NEMOCHONK_PREPROCESSOR = {"image_processor_type": "NemoChonkImageProcessor", "patch_size": 14, "merge_size": 2,  # (tekken.json)
                          "max_image_size": 1540, "image_mean": [0.48145466, 0.4578275, 0.40821073],
                          "image_std": [0.26862954, 0.26130258, 0.27577711]}
# processor_config.json of Muse Glimmer's checkpoint, for a GGUF (which has none)
_GLIMMER_IMAGE = {"do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True,
                  "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "merge_size": 2, "patch_size": 14, "resample": 1,
                  "rescale_factor": 1 / 255, "temporal_patch_size": 2}
GLIMMER_PROCESSOR = {
    "image_processor": dict(_GLIMMER_IMAGE, image_processor_type="MuseGlimmerImageProcessor", max_image_tokens=4096),
    "processor_class": "MuseGlimmerProcessor",
    "video_processor": dict(_GLIMMER_IMAGE, do_sample_frames=True, fps=2.0, max_video_frame_tokens=256, num_frames=600,
                            return_metadata=True, video_compression_ratio=4, video_processor_type="MuseGlimmerVideoProcessor")}
GGUF_DIR_VERSION = 4  # (made again when what gguf_model_dir writes changes)


def gguf_model_dir(gguf) -> pathlib.Path:
    """The model directory the server reads for a GGUF (of any model; the engine opens the GGUF): tokenizer.json
    (gguf_tokenizer.tokenizer_json), tokenizer_config.json with the chat template, generation_config.json (the end-of-turn
    tokens and the sampling defaults), config.json (model_type and the GGUF) and the image processors' configs. Made
    once per file, under $HF_HOME/qjet/gguf/ (a temporary directory when that cannot be written)."""
    gguf = pathlib.Path(gguf)
    # (not the file's own link: huggingface_hub's leads to a blob whose name says neither the format nor the model, and
    # which has no mmproj next to it)
    gguf = gguf.parent.resolve() / gguf.name
    # Early Basalt builds cached a text-only chat template under the bare stem with the same GGUF_DIR_VERSION.
    # Keep a Basalt-only suffix so those caches are skipped without rebuilding GGUF directories.
    return _made_dir("gguf", gguf, gguf.stem + ("-v3" if gguf.suffix.lower() == ".basalt" else ""), _write_gguf_dir)


def _made_dir(kind, src, title, write):
    """The directory write(src, directory) fills, made once per state of the file src: $HF_HOME/qjet/<kind>/<title>-<key>
    (a temporary directory when that cannot be written)."""
    from . import paths  # (which makes the directories of this module)

    st = src.stat()
    key = hashlib.sha256(f"{GGUF_DIR_VERSION}\0{src}\0{st.st_size}\0{st.st_mtime_ns}".encode()).hexdigest()[:16]
    name = f"{title}-{key}"
    for base in (paths.HF_HUB.parent / "qjet" / kind, pathlib.Path(tempfile.gettempdir()) / f"qjet-{kind}"):
        out = base / name
        if (out / "config.json").is_file():
            return out
        try:
            base.mkdir(parents=True, exist_ok=True)
            tmp = pathlib.Path(tempfile.mkdtemp(dir=base, prefix=".tmp-"))
        except OSError:
            continue
        write(src, tmp)
        try:
            os.replace(tmp, out)
        except OSError:  # (another process made it first)
            shutil.rmtree(tmp, ignore_errors=True)
        return out
    raise OSError(f"cannot write the model directory of {src} ({paths.HF_HUB.parent / 'qjet'})")


def _write_gguf_dir(gguf, out):
    kv, _ = ggufmeta.header(gguf)
    mt = ggufmeta.model_type(kv)
    if mt == "nemochonk":
        return _write_nemochonk_dir(out, gguf_tokenizer.tokenizer_json(kv), {"gguf": str(gguf), "name": kv.get("general.name")})
    tokens = kv.get("tokenizer.ggml.tokens") or []
    eos = [kv["tokenizer.ggml.eos_token_id"]]
    end = "<|eot|>" if mt == "muse_glimmer" else "<|endoftext|>"
    if end in tokens and tokens.index(end) not in eos:  # (generation_config.json's second)
        eos.append(tokens.index(end))
    gen = {"eos_token_id": eos, "do_sample": True}
    for k, name in (("temp", "temperature"), ("top_k", "top_k"), ("top_p", "top_p")):
        if isinstance(v := kv.get(f"general.sampling.{k}"), (int, float)):
            gen[name] = round(v, 6) if isinstance(v, float) else v
    special = gguf_tokenizer.special_tokens(kv)
    files = {"tokenizer.json": gguf_tokenizer.tokenizer_json(kv),
             "tokenizer_config.json": dict(special, chat_template=kv.get("tokenizer.chat_template") or ""),
             "generation_config.json": gen,
             "config.json": {"model_type": mt, "gguf": str(gguf), "name": kv.get("general.name")},
             **({"processor_config.json": GLIMMER_PROCESSOR} if mt == "muse_glimmer" else
                {"preprocessor_config.json": PREPROCESSOR, "video_preprocessor_config.json": VIDEO_PREPROCESSOR})}
    for f, v in files.items():
        (out / f).write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")


def _write_nemochonk_dir(out, tokenizer, config):
    """The model directory of NemoChonk Nano: its tokenizer, the chat template (frontend/templates), the release's
    sampling defaults."""
    from . import tekken

    files = {"tokenizer.json": tokenizer,
             "tokenizer_config.json": dict(tekken.TOKENIZER_CONFIG, chat_template=NEMOCHONK_TEMPLATE.read_text(encoding="utf-8")),
             "generation_config.json": {"eos_token_id": 2, "do_sample": True, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
             "preprocessor_config.json": NEMOCHONK_PREPROCESSOR,
             "config.json": dict(config, model_type="nemochonk")}
    for f, v in files.items():
        (out / f).write_text(json.dumps(v, ensure_ascii=False, indent=None if f == "tokenizer.json" else 1), encoding="utf-8")


def nemochonk_model_dir(release) -> pathlib.Path:
    """The model directory the server reads for a NemoChonk Nano release (gguf_model_dir's counterpart); its config.json
    names the release the engine opens."""
    from . import tekken

    def write(src, out):
        spec = tekken.convert(json.loads(src.read_text(encoding="utf-8")))
        _write_nemochonk_dir(out, spec, {"release": str(src.parent), "name": "NemoChonk Nano 95B A7B"})

    return _made_dir("nemochonk", pathlib.Path(release).resolve() / "tekken.json", "nemochonk-nano-95b-a7b", write)


def qwen4_model_dir(release) -> pathlib.Path:
    """The model directory the server reads for a safetensors checkpoint of Qwen4-35B-A3B (gguf_model_dir's
    counterpart); its config.json names the directory the engine opens. The tokenizer and the chat template are
    Hugging Face's files (in tokenizer-compat/ of the release, beside its tiktoken vocabulary)."""
    release = pathlib.Path(release).resolve()
    if why := releases.qwen4_problem(releases.weight_map_of(release)):
        raise ValueError(f"{release.name}: {why}")
    if not releases.qwen4_complete(release):
        raise FileNotFoundError(f"{release} is not downloaded completely (scripts/download_weights.py --weights qwen4-nvfp4)")
    tok = next((d for d in (release / "tokenizer-compat", release) if (d / "tokenizer.json").is_file()), None)
    if tok is None:
        raise FileNotFoundError(f"{release}: no tokenizer.json (scripts/download_weights.py --weights qwen4-nvfp4)")

    def write(src, out):
        cfg = json.loads((tok / "tokenizer_config.json").read_text(encoding="utf-8"))
        if (tok / "chat_template.jinja").is_file():
            cfg["chat_template"] = (tok / "chat_template.jinja").read_text(encoding="utf-8")
        vocab = json.loads(src.read_text(encoding="utf-8"))
        for t in vocab["added_tokens"]:  # (special here only: as in the GGUFs and Qwen3.8-27B, whose ids are the same)
            if t["content"].strip("</>") in ("tool_call", "tool_response", "think"):
                t["special"] = False
        (out / "tokenizer.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        (out / "generation_config.json").write_bytes((release / "generation_config.json").read_bytes())
        for f, v in {"tokenizer_config.json": cfg, "preprocessor_config.json": PREPROCESSOR,
                     "video_preprocessor_config.json": VIDEO_PREPROCESSOR,
                     "config.json": {"model_type": "qwen4_moe", "release": str(release), "name": "Qwen4-35B-A3B"}}.items():
            (out / f).write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")

    return _made_dir("qwen4", tok / "tokenizer.json", "qwen4-35b-a3b", write)
