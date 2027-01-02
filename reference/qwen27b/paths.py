"""Where the checkpoints are: the pinned Hugging Face revisions and their local directories (no PyTorch, so the
API server can use it)."""

import hashlib
import json
import os
import pathlib
import re
import shutil
import stat
import sys
import tempfile

from . import ggufmeta

HF_HUB = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface")) / "hub"

TARGET = ("nvidia/Qwen3.8-27B-NVFP4", "dbb8f445b3145f8a4c18ddc769f032d57d32867c")
DFLASH2 = ("incoai/Qwen3.8-27B-DFlash2", "015e795645c74b1a0eeef3b570031fb62e769bc5")
DSPINE = ("tencent/Qwen3.8-27B-DSpine-b16", "5f54174d301dbca65d9aa4448dc47e56732d9a12")  # draft (SPEC=dspine)
DRAFTS = {"dflash2": DFLASH2, "dspine": DSPINE}  # SPEC value -> draft checkpoint
# allfp4 candidate (Phase Q): every linear in NVFP4 (QAT), compressed-tensors; lm_head is the BF16 original,
# so the engine takes the NVFP4 lm_head of TARGET (Q27_LM_HEAD_CKPT).
QUASAR = ("QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4", "15d2e47bffe5d8ad23928879f8f7d2f74909e259")
BF16 = ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0")  # the original (Phase Q quality reference)
# The gdnfp4 weight variant as published: scripts/build-gdnfp4.sh + scripts/export_gdnfp4.py (the GDN projections in
# NVFP4, the rest as TARGET). The serve default; scripts/download-weights.sh fetches it.
GDNFP4 = ("juzbox/Qwen3.8-27B-NVFP4-GDN", "3e686408cf61c2b579c67ab21696c9fc94e41e25")
# A GGUF (Phase G): llama.cpp blocks, read by reference/qwen27b/gguf.py (repo, revision, file). The one measured
# (docs/models/qwen3.8-27b.md); WEIGHTS takes any GGUF of the model the way llama.cpp names it (ggufmeta), this one as GGUF_TESTED.
GGUF_Q4KXL = ("unsloth/Qwen3.8-27B-GGUF", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", "Qwen3.8-27B-UD-Q4_K_XL.gguf")
GGUF_TESTED = f"{GGUF_Q4KXL[0]}@{GGUF_Q4KXL[1]}:UD-Q4_K_XL"
# Qwen4-35B-A3B (libqwen4), a GGUF named like any (WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL): the one measured
# and tested, unsloth's (the model file; the n-gram table is the second part next to it), its MTP block, and
# RadixArk's DFlash 2 drafter, which every Qwen4-35B-A3B GGUF uses. The tokenizer is made from the GGUF
# (gguf_model_dir).
QWEN4 = ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c",
         "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
QWEN4_TESTED = f"{QWEN4[0]}@{QWEN4[1]}:UD-Q4_K_XL"
# The MTP GGUF (QWEN4_SPEC=mtp:D) is pinned on its own: unsloth's updated MTP layer of 2026-12-07 (the same tensors and
# types, new weights; greedy MTP D 3 accepts 2.2-3.4 tokens per step on chat and code instead of 2.0-2.7). The model files stay at QWEN4[1]:
# the update changed only the MTP layer built into them, which the engine does not read, and moving would download 24.7 GB.
QWEN4_MTP = (QWEN4[0], "3260a77d6f04ad2a5b227b1915b6a1d148140fad", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
QWEN4_DFLASH2 = ("RadixArk/Qwen4-35B-A3B-Dflash2", "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7")
# RadixArk's safetensors release of it (NVFP4 experts, the rest BF16; the vision tower and the MTP block built in;
# qwen4_model_dir). Its n-gram table is BF16 (41 GB): the server takes QWEN4_TESTED's instead unless model.ple_table names one.
QWEN4_NVFP4 = ("RadixArk/Qwen4-35B-A3B-NVFP4", "b5e5f103d0413640b83981af5b9cb932fd0e6d53")
# Muse Glimmer 1.5 30B (libglimmer, model_type muse_glimmer): Meta's NVFP4 checkpoint (ModelOpt MIXED_PRECISION) and
# its DFlash 2 drafter (W4A16 NVFP4).
GLIMMER = ("meta-models/Muse-Glimmer-1.5-30B-NVFP4", "10be8b0abc62ea899ac715f7d9ad29517b203604")
GLIMMER_DFLASH2 = ("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "29586efd3008f8df8f0c6fd573ec283e3cd85e43")
# NemoChonk Nano 95B A7B (libnemochonk, model_type nemochonk): Mistral's release (MXFP4 experts, the rest FP8, the MTP
# block built in; params.json and tekken.json instead of Hugging Face's files: nemochonk_model_dir). GGUFs of it, unsloth's or
# ISTA's, are named like any.
NEMOCHONK = ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "001e8a39c5a0559a4da5683056bcc5547f0a2a18")
RELEASES = {"glimmer": GLIMMER, "nemochonk": NEMOCHONK, "qwen4-nvfp4": QWEN4_NVFP4}  # the other models' tested checkpoints, by their WEIGHTS value
# Its DFlash 2 drafter (SPEC=dflash2 instead of the MTP block): blocks of 16, BF16.
NEMOCHONK_DFLASH2 = ("tlwu/NemoChonk-Nano-95B-A7B-DFlash2", "9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6")
DFLASH2S = dict((DFLASH2, QWEN4_DFLASH2, GLIMMER_DFLASH2, NEMOCHONK_DFLASH2))  # the tested DFlash 2 drafters (repository: commit)
NEMOCHONK_TEMPLATE = pathlib.Path(__file__).with_name("templates") / "nemochonk.jinja"  # (neither ships one we use)
# Words in the repository names of the models served (the Windows fix of the links, unreadable_repos)
MODEL_WORDS = ("qwen3.8-27b", "qwen4-35b-a3b", "muse-glimmer-1.5-30b", "nemochonk-nano")


# Development copy on the Linux file system (gitignored): the HF cache on /mnt/d loads at ~1.1 GB/s,
# a copy here comes from the page cache. Used when present, e.g.
#   cp -L <HF cache>/models--nvidia--Qwen3.8-27B-NVFP4/snapshots/<rev>/* cache/weights/nvidia--Qwen3.8-27B-NVFP4/<rev>/
LOCAL_COPIES = pathlib.Path(__file__).resolve().parents[2] / "cache/weights"
# A local build of the gdnfp4 weight variant (scripts/build-gdnfp4.sh: a shard of NVFP4 GDN projections + links to TARGET),
# used when the published GDNFP4 is not downloaded. Its outputs are the same as the published one's.
GDNFP4_DIR = "allfp4-gdn"


def snapshot(repo: str, rev: str) -> pathlib.Path:
    local = LOCAL_COPIES / repo.replace("/", "--") / rev
    if (local / "config.json").is_file():
        return local
    path = HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    if not path.is_dir():
        raise FileNotFoundError(f"{repo}@{rev} is not in {HF_HUB} (scripts/download-weights.sh)")
    return path


def gguf_file(repo: str, rev: str, name: str) -> pathlib.Path:
    """A GGUF file of a pinned revision: the local copy (cache/weights/<repo>/<rev>/<name>) or the HF cache."""
    for base in (LOCAL_COPIES / repo.replace("/", "--") / rev, HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / rev):
        if (base / name).is_file():
            return base / name
    raise FileNotFoundError(f"{repo}@{rev}/{name} is not in {LOCAL_COPIES} or {HF_HUB}")


def draft_snapshot(spec: str | None = None) -> pathlib.Path:
    """The draft checkpoint of a SPEC value (dspine | dflash2; default $SPEC, else dspine, as the server)."""
    return snapshot(*DRAFTS[spec or os.environ.get("SPEC") or "dspine"])


WEIGHT_VARIANTS = ("gdnfp4", "nvidia", "quasar")


def qwen4_model() -> pathlib.Path:
    """The tested Qwen4-35B-A3B GGUF (QWEN4_TESTED), for the tests and scripts."""
    try:
        return gguf_file(*QWEN4)
    except FileNotFoundError:
        raise FileNotFoundError(f"{QWEN4_TESTED} is not downloaded: "
                                f"scripts/download_weights.py --weights {QWEN4_TESTED}") from None


def qwen4_tokenizer(gguf=None) -> pathlib.Path:
    """The tokenizer.json of a Qwen4-35B-A3B GGUF (default the tested one), as the server reads it."""
    return gguf_model_dir(gguf or qwen4_model()) / "tokenizer.json"


def qwen4_drafts(gguf=None, kind=None) -> str | None:
    """The drafters of a Qwen4-35B-A3B GGUF (default the tested one) downloaded, as the engine takes them
    (comma-separated: llama.cpp's MTP GGUF of its repository, the DFlash 2 directory), or None. kind "mtp" or
    "dflash": that drafter only (each takes VRAM from the KV: the MTP GGUF about 0.9 GiB and a KV layer, DFlash 2
    about 0.7 GiB). The directory of the safetensors release (qwen4_release) has the MTP block itself."""
    gguf = pathlib.Path(gguf or qwen4_model())
    out = []
    if kind in (None, "mtp") and qwen4_release(gguf):
        out.append(str(gguf))
    elif kind in (None, "mtp"):
        try:  # (a GGUF of unsloth's repository: the pinned, updated MTP GGUF when downloaded, else the one next to it)
            if QWEN4[0].replace("/", "--") in str(gguf):
                out.append(str(gguf_file(*QWEN4_MTP)))
        except FileNotFoundError:
            pass
        for d in (gguf.parent, gguf.parent.parent) if not out else ():
            found = sorted(d.glob("mtp-*.gguf")) + sorted(d.glob("*/mtp-*.gguf"))
            if found:
                out.append(str(found[0]))
                break
    if kind in (None, "dflash"):
        try:
            out.append(str(snapshot(*QWEN4_DFLASH2)))
        except FileNotFoundError:
            pass
    return ",".join(out) or None


def qwen4_spec_drafts(gguf=None, spec=None) -> str | None:
    """The drafter a server of a Qwen4-35B-A3B GGUF loads for QWEN4_SPEC (`spec`, default the variable): the one it
    names (dflash:D, mtp:D), none for none; unset: DFlash 2, or the MTP GGUF when DFlash 2 is not downloaded."""
    spec = os.environ.get("QWEN4_SPEC", "") if spec is None else spec
    name = spec.split(":")[0]
    if name == "none":
        return None
    if name in ("dflash", "mtp"):
        draft = qwen4_drafts(gguf, name)
        if name == "mtp" and not draft:
            # The engine accepts shard one itself as the MTP GGUF. Only opt
            # into this extra allocation when MTP was requested explicitly.
            target = gguf or qwen4_model()
            if "blk.40.nextn.eh_proj.weight" in ggufmeta.header(target)[1]:
                return str(target)
        return draft
    return qwen4_drafts(gguf, "dflash") or qwen4_drafts(gguf, "mtp")


def gguf_model_type(path) -> str | None:
    """The model_type of a GGUF file's header (ggufmeta.ARCHS), or None."""
    try:
        return ggufmeta.model_type(ggufmeta.header(path)[0])
    except (OSError, ValueError, KeyError):
        return None


def model_type(weights: str) -> str:
    """The model WEIGHTS name (qwen3_5: Qwen3.8-27B, qwen4_moe: Qwen4-35B-A3B, muse_glimmer: Muse Glimmer 1.5 30B,
    nemochonk: NemoChonk Nano 95B A7B): a GGUF's by its header, a checkpoint's by its config.json (the names of
    RELEASES: the tested ones), else Qwen3.8-27B's.
    FileNotFoundError when a GGUF is not downloaded."""
    gguf = gguf_path(weights)
    if gguf:
        return gguf_model_type(gguf) or "qwen3_5"
    if weights == "glimmer":
        return "muse_glimmer"
    if weights == "nemochonk":
        return "nemochonk"
    if weights == "qwen4-nvfp4":
        return "qwen4_moe"
    if weights in WEIGHT_VARIANTS:
        return "qwen3_5"
    try:
        cfg = json.loads((engine_target(weights) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, FileNotFoundError):
        return "qwen3_5"
    return cfg["model_type"] if cfg.get("model_type") in ("muse_glimmer", "nemochonk", "qwen4_moe") else "qwen3_5"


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
    (ggufmeta.tokenizer_json), tokenizer_config.json with the chat template, generation_config.json (the end-of-turn
    tokens and the sampling defaults), config.json (model_type and the GGUF) and the image processors' configs. Made
    once per file, under $HF_HOME/qjet/gguf/ (a temporary directory when that cannot be written)."""
    gguf = pathlib.Path(gguf).resolve()
    # Early Basalt builds cached a text-only chat template under the bare stem with the same GGUF_DIR_VERSION.
    # Keep a Basalt-only suffix so those caches are skipped without rebuilding GGUF directories.
    return _made_dir("gguf", gguf, gguf.stem + ("-v3" if gguf.suffix.lower() == ".basalt" else ""), _write_gguf_dir)


def _made_dir(kind, src, title, write):
    """The directory write(src, directory) fills, made once per state of the file src: $HF_HOME/qjet/<kind>/<title>-<key>
    (a temporary directory when that cannot be written)."""
    st = src.stat()
    key = hashlib.sha256(f"{GGUF_DIR_VERSION}\0{src}\0{st.st_size}\0{st.st_mtime_ns}".encode()).hexdigest()[:16]
    name = f"{title}-{key}"
    for base in (HF_HUB.parent / "qjet" / kind, pathlib.Path(tempfile.gettempdir()) / f"qjet-{kind}"):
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
    raise OSError(f"cannot write the model directory of {src} ({HF_HUB.parent / 'qjet'})")


def _write_gguf_dir(gguf, out):
    kv, _ = ggufmeta.header(gguf)
    mt = ggufmeta.model_type(kv)
    if mt == "nemochonk":
        return _write_nemochonk_dir(out, ggufmeta.tokenizer_json(kv), {"gguf": str(gguf), "name": kv.get("general.name")})
    tokens = kv.get("tokenizer.ggml.tokens") or []
    eos = [kv["tokenizer.ggml.eos_token_id"]]
    end = "<|eot|>" if mt == "muse_glimmer" else "<|endoftext|>"
    if end in tokens and tokens.index(end) not in eos:  # (generation_config.json's second)
        eos.append(tokens.index(end))
    gen = {"eos_token_id": eos, "do_sample": True}
    for k, name in (("temp", "temperature"), ("top_k", "top_k"), ("top_p", "top_p")):
        if isinstance(v := kv.get(f"general.sampling.{k}"), (int, float)):
            gen[name] = round(v, 6) if isinstance(v, float) else v
    special = ggufmeta.special_tokens(kv)
    files = {"tokenizer.json": ggufmeta.tokenizer_json(kv),
             "tokenizer_config.json": dict(special, chat_template=kv.get("tokenizer.chat_template") or ""),
             "generation_config.json": gen,
             "config.json": {"model_type": mt, "gguf": str(gguf), "name": kv.get("general.name")},
             **({"processor_config.json": GLIMMER_PROCESSOR} if mt == "muse_glimmer" else
                {"preprocessor_config.json": PREPROCESSOR, "video_preprocessor_config.json": VIDEO_PREPROCESSOR})}
    for f, v in files.items():
        (out / f).write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")


def _write_nemochonk_dir(out, tokenizer, config):
    """The model directory of NemoChonk Nano: its tokenizer, the chat template (reference/qwen27b/templates), the release's
    sampling defaults."""
    from . import tekken

    files = {"tokenizer.json": tokenizer,
             "tokenizer_config.json": dict(tekken.TOKENIZER_CONFIG, chat_template=NEMOCHONK_TEMPLATE.read_text(encoding="utf-8")),
             "generation_config.json": {"eos_token_id": 2, "do_sample": True, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
             "preprocessor_config.json": NEMOCHONK_PREPROCESSOR,
             "config.json": dict(config, model_type="nemochonk")}
    for f, v in files.items():
        (out / f).write_text(json.dumps(v, ensure_ascii=False, indent=None if f == "tokenizer.json" else 1), encoding="utf-8")


def nemochonk_release(path) -> bool:
    """Whether a directory is a NemoChonk Nano release (Mistral's files: params.json, tekken.json)."""
    try:
        p = json.loads((path / "params.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return "hybrid_layer_pattern" in p and "gdp" in p and (path / "tekken.json").is_file()


def nemochonk_complete(path) -> bool:
    """Whether every file of a NemoChonk Nano release is there (its index names the shards)."""
    try:
        index = json.loads((path / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return nemochonk_release(path) and all((path / f).is_file() for f in set(index["weight_map"].values()))


def engine_source(weights) -> str:
    """What the engine opens for a WEIGHTS value whose model directory is a made one (NemoChonk Nano, Qwen4-35B-A3B): the
    release's directory or the GGUF (first) file."""
    cfg = json.loads((engine_target(weights) / "config.json").read_text(encoding="utf-8"))
    return cfg.get("release") or cfg["gguf"]


def nemochonk_model_dir(release) -> pathlib.Path:
    """The model directory the server reads for a NemoChonk Nano release (gguf_model_dir's counterpart); its config.json
    names the release the engine opens."""
    from . import tekken

    def write(src, out):
        spec = tekken.convert(json.loads(src.read_text(encoding="utf-8")))
        _write_nemochonk_dir(out, spec, {"release": str(src.parent), "name": "NemoChonk Nano 95B A7B"})

    return _made_dir("nemochonk", pathlib.Path(release).resolve() / "tekken.json", "nemochonk-nano-95b-a7b", write)


INDEX = "model.safetensors.index.json"
_weight_maps = {}


def _weight_map(path) -> dict:
    """{tensor: shard} of a snapshot's index, {} without one (kept: Qwen4-35B-A3B's is 14 MB)."""
    f = pathlib.Path(path) / INDEX
    try:
        st = f.stat()
        key = (str(f), st.st_size, st.st_mtime_ns)
        if key not in _weight_maps:
            _weight_maps[key] = json.loads(f.read_text(encoding="utf-8"))["weight_map"]
        return _weight_maps[key]
    except (OSError, ValueError, KeyError):
        return {}


def qwen4_release(path) -> bool:
    """Whether a path is the directory of a safetensors checkpoint of Qwen4-35B-A3B (not one made for the server)."""
    try:
        cfg = json.loads((pathlib.Path(path) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return cfg.get("model_type") == "qwen4_moe" and "text_config" in cfg


def qwen4_shards(weight_map) -> list:
    """The shards the engine reads of a safetensors checkpoint of Qwen4-35B-A3B: all but those with rows of the BF16
    n-gram table alone."""
    return sorted({f for t, f in weight_map.items() if ".ngram_embedding." not in t})


def qwen4_problem(weight_map) -> str | None:
    """None if the experts of a safetensors checkpoint of Qwen4-35B-A3B are in the format the engine reads (NVFP4 as
    ModelOpt writes it), by its index; else why not."""
    if "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2" in weight_map:
        return None
    return f"its experts are not in ModelOpt's NVFP4: the server reads Qwen4-35B-A3B from GGUF files and from checkpoints like {QWEN4_NVFP4[0]}"


def qwen4_complete(path) -> bool:
    """Whether every shard the engine reads is there."""
    files = qwen4_shards(_weight_map(path))
    return bool(files) and all((pathlib.Path(path) / f).is_file() for f in files)


def qwen4_model_dir(release) -> pathlib.Path:
    """The model directory the server reads for a safetensors checkpoint of Qwen4-35B-A3B (gguf_model_dir's
    counterpart); its config.json names the directory the engine opens. The tokenizer and the chat template are
    Hugging Face's files (in tokenizer-compat/ of the release, beside its tiktoken vocabulary)."""
    release = pathlib.Path(release).resolve()
    if why := qwen4_problem(_weight_map(release)):
        raise ValueError(f"{release.name}: {why}")
    if not qwen4_complete(release):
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


# Another checkpoint of the model on the Hugging Face Hub, e.g. a fine-tune quantized like NVIDIA's (modelopt) or
# QUASAR (compressed-tensors): "org/name" (its main branch) or "org/name@revision" (a commit, branch or tag).
HF_REPO = re.compile(r"[\w.-]+/[\w.-]+(@[\w.-]+)?")


def hf_repo(weights: str):
    """(repo, revision or None) if `weights` names a Hugging Face repository (not a weight variant or an existing path)."""
    if weights in WEIGHT_VARIANTS or not HF_REPO.fullmatch(weights) or pathlib.Path(weights).exists():
        return None
    repo, _, rev = weights.partition("@")
    return repo, rev or None


def version_ref(repo: str, tag: str | None, kind: str = "weights") -> pathlib.Path:
    """The file with the commit a name without a revision stays at on this system: refs/qjet/<tag> for one of several
    files of a repository (a GGUF's quantization; kind "table": an n-gram table's; "lora": an adapter's folder or file), so
    that updating one leaves the others where they are, else refs/main."""
    refs = HF_HUB / f"models--{repo.replace('/', '--')}" / "refs"
    if not tag:
        return refs / "main"
    return refs / "qjet" / (("" if kind == "weights" else kind + "--") + re.sub(r"[^\w.-]+", "--", tag.lower()))


def commit_of(repo: str, rev: str | None = None, tag: str | None = None, kind: str = "weights") -> str:
    """The commit of a downloaded repository's commit, branch or tag (default: version_ref's, else main), through the
    cache's refs/, as huggingface_hub and scripts/download_weights.py record them. A release without a revision: the
    tested commit, as the download script takes it, unless main was downloaded."""
    if not rev and tag and (ref := version_ref(repo, tag, kind)).is_file():
        return ref.read_text(encoding="utf-8").strip()
    if not rev and not (HF_HUB / f"models--{repo.replace('/', '--')}" / "refs" / "main").is_file():
        rev = dict(RELEASES.values()).get(repo)
    rev = rev or "main"
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        ref = HF_HUB / f"models--{repo.replace('/', '--')}" / "refs" / rev
        if not ref.is_file():
            raise FileNotFoundError(f"{repo}@{rev} is not in {HF_HUB} (scripts/download_weights.py --weights {repo})")
        rev = ref.read_text(encoding="utf-8").strip()
    return rev


def repo_snapshot(repo: str, rev: str | None = None) -> pathlib.Path:
    """The downloaded snapshot of a repository at a commit, or at a branch or tag (default main)."""
    return snapshot(repo, commit_of(repo, rev))


def gguf_files(snap: pathlib.Path):
    """The .gguf files of a snapshot directory, relative ("dir/name.gguf")."""
    return sorted(str(f.relative_to(snap)).replace(os.sep, "/") for f in snap.rglob("*.gguf") if f.is_file())


def gguf_path(weights: str):
    """The GGUF file a WEIGHTS value names (ggufmeta: ORG/NAME[@REVISION]:QUANT, a .gguf path, or ORG/NAME of a
    downloaded repository of GGUF files), else None. FileNotFoundError when it is not downloaded, ValueError when the
    quantization names no single file."""
    spec = ggufmeta.parse(weights)
    if spec is None:
        repo = hf_repo(weights)
        if not repo:
            return None
        try:
            snap = repo_snapshot(*repo)
        except FileNotFoundError:
            return None
        files = gguf_files(snap)
        if (snap / "config.json").is_file() or not ggufmeta.model_files(files):
            return None
        return snap / ggufmeta.pick(files, None)
    if spec[0] == "file":
        if not spec[1].is_file():
            raise FileNotFoundError(f"{weights}: no such file")
        return spec[1]
    _, repo, rev, quant = spec
    missing = FileNotFoundError(f"{weights} is not downloaded (scripts/download_weights.py --weights {weights})")
    try:
        commit = commit_of(repo, rev, quant)
    except FileNotFoundError:
        raise missing from None
    for snap in (LOCAL_COPIES / repo.replace("/", "--") / commit,
                 HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / commit):
        files = gguf_files(snap) if snap.is_dir() else []
        if ggufmeta.model_files(files):
            try:
                return snap / ggufmeta.pick(files, quant)
            except ggufmeta.NotThere:  # (several files match, or a split file: ValueError)
                pass
    raise missing


def table_path(value: str) -> pathlib.Path:
    """The GGUF file of Qwen4-35B-A3B's n-gram table that a QWEN4_PLE_TABLE value names: a .gguf file, or
    ORG/NAME[@REVISION][:QUANT] of a downloaded repository (ggufmeta.pick_table: a repository of tables, or the table of
    a model's quantization). FileNotFoundError when it is not downloaded, ValueError when it names no single file."""
    spec = ggufmeta.parse(value)
    if spec and spec[0] == "file":
        if not spec[1].is_file():
            raise FileNotFoundError(f"model.ple_table: {value}: no such file")
        return spec[1]
    repo, rev, quant = spec[1:] if spec else (*(hf_repo(value) or (None, None)), None)
    if not repo:
        raise ValueError(f"model.ple_table: a .gguf file or ORG/NAME[@REVISION][:QUANT], not {value!r}")
    missing = f"model.ple_table: {value} is not downloaded (scripts/download_weights.py with the model's weights)"
    try:
        commit = commit_of(repo, rev, quant, "table")
    except FileNotFoundError:
        raise FileNotFoundError(missing) from None
    for snap in (LOCAL_COPIES / repo.replace("/", "--") / commit,
                 HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / commit):
        try:
            return snap / ggufmeta.pick_table(gguf_files(snap) if snap.is_dir() else [], quant)
        except ggufmeta.NotThere:
            pass
    raise FileNotFoundError(missing)


def draft_path(value: str) -> pathlib.Path:
    """The folder of the DFlash 2 drafter a QJET_DRAFT_MODEL value (model.draft_model) names: a folder, or ORG/NAME[@REVISION]
    of a downloaded repository. FileNotFoundError when it is not there, ValueError for another kind of name."""
    from qwen27b import drafters

    if parts := name_parts(value, "draft"):
        try:
            path = snapshot(parts[0], commit_of(*parts[:2]))
            drafters.files([f.name for f in path.iterdir()])
            return path
        except (FileNotFoundError, ValueError):
            raise FileNotFoundError(f"model.draft_model: {value} is not downloaded (scripts/download_weights.py with the "
                                    "model's weights)") from None
    path = pathlib.Path(value)
    if path.is_dir():
        return path
    if path.is_absolute():
        raise FileNotFoundError(f"model.draft_model: {value}: no such folder")
    raise ValueError(f"model.draft_model: {drafters.FORM}, not {value!r}")


def qwen4_table(path) -> pathlib.Path:
    """The file the n-gram table of a Qwen4-35B-A3B GGUF comes from: QWEN4_PLE_TABLE's, else the second of its two
    files, else the model's file."""
    if value := os.environ.get("QWEN4_PLE_TABLE"):
        return table_path(value)
    path = pathlib.Path(path)
    return path.with_name(pathlib.PurePosixPath(ggufmeta.parts(path.name)[-1]).name)


def gguf_problem(path) -> str | None:
    """None if the server runs a GGUF: the Qwen3.8-27B text model, Qwen4-35B-A3B, Muse Glimmer or
    NemoChonk Nano in block types the engine runs, with the model's vocabulary (ggufmeta.vocabulary_problem) and, for
    Qwen4-35B-A3B, an n-gram table (qwen4_table)."""
    try:
        kv, tensors = ggufmeta.header(path)
    except (OSError, ValueError, KeyError) as e:
        return f"{path}: {e}"
    why = ggufmeta.check(kv, tensors)
    if why:
        return why
    st = pathlib.Path(path).stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _vocab_checked:  # (the stats page asks again and again; the vocabulary is 248K tokens)
        _vocab_checked[key] = ggufmeta.vocabulary_problem(kv)
    if _vocab_checked[key]:
        return _vocab_checked[key]
    if ggufmeta.model_type(kv) == "qwen4_moe":
        try:
            table = qwen4_table(path)
        except (FileNotFoundError, ValueError) as e:
            return str(e)
        try:
            why = ggufmeta.check_table(tensors if table == pathlib.Path(path) else ggufmeta.header(table)[1])
        except (OSError, ValueError, KeyError) as e:
            return f"the n-gram table, {table.name}: {e}"
        return f"{table.name}: {why}" if why else None
    return None


_vocab_checked = {}


def downloaded_repos():
    """{weights value: snapshot} of the models' checkpoints in the cache besides the weight variants, the releases and the
    drafters (is_model, or a GGUF's header; the engine checks the rest when it plans them). model_type(weights): whose."""
    pinned = {r for r, _ in (TARGET, QUASAR, GDNFP4, BF16, DSPINE, GLIMMER, NEMOCHONK, QWEN4_NVFP4)} | set(DFLASH2S)
    out = {}
    for base in sorted(HF_HUB.glob("models--*--*")):
        repo = base.name.removeprefix("models--").replace("--", "/", 1)
        if repo in pinned:
            continue


        def name(snap, tag=None):  # (the version in use by its short name)
            try:
                return repo if commit_of(repo, None, tag) == snap.name else f"{repo}@{snap.name}"
            except FileNotFoundError:
                return f"{repo}@{snap.name}"

        for snap in sorted(base.glob("snapshots/*")):
            if is_model(snap):
                out[name(snap)] = snap
            elif not (snap / "config.json").exists():
                for f in ggufmeta.model_files(gguf_files(snap)):  # (GGUF files of the model: name:QUANT)
                    try:
                        if ggufmeta.check(*ggufmeta.header(snap / f)) is None:
                            tag = ggufmeta.file_tag(f)
                            out[f"{name(snap, tag)}:{tag}"] = snap / f
                    except (OSError, ValueError, KeyError):
                        pass
    return out


def unreadable_repos():
    """The repositories of this model whose config.json is a link this system cannot follow (Windows, with the LX
    symlinks huggingface_hub leaves under WSL on a 9p mount of the drive: scripts/download_weights.py --fix-links)."""
    return [base.name.removeprefix("models--").replace("--", "/", 1) for base in sorted(HF_HUB.glob("models--*--*"))
            if any(w in base.name.lower() for w in MODEL_WORDS) and any(os.path.lexists(s / "config.json") and not (s / "config.json").is_file()
                                                           for s in base.glob("snapshots/*"))]


def is_model(path: pathlib.Path) -> bool:
    """Whether config.json describes a quantized Muse Glimmer (its model_type), Qwen3.8-27B (the engine's dims.h) or
    Qwen4-35B-A3B (with NVFP4 experts)."""
    try:
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if cfg.get("model_type") == "qwen4_moe":
        return qwen4_problem(_weight_map(path)) is None
    text = cfg.get("text_config", cfg)
    dims = (text.get("hidden_size"), text.get("num_hidden_layers"), text.get("vocab_size"), text.get("intermediate_size"))
    quantized = "quantization_config" in cfg or (path / "hf_quant_config.json").is_file()
    return quantized and (cfg.get("model_type") == "muse_glimmer" or dims == (5120, 64, 248320, 17408))


def is_downloaded(weights) -> bool:
    """Whether the files of weights are in HF_HUB (the model's: not its drafter or vision tower)."""
    try:
        if gguf_path(weights):
            return True
        if weights == "nemochonk":  # (engine_target would make its model directory)
            return nemochonk_complete(snapshot(*NEMOCHONK))
        if weights == "qwen4-nvfp4":
            return qwen4_complete(snapshot(*QWEN4_NVFP4))
        return (engine_target(weights) / "config.json").is_file()
    except (ValueError, KeyError, OSError):
        return False


def engine_target(weights: str = "nvidia") -> pathlib.Path:
    """The model directory the engine opens for a weight variant (nvidia | gdnfp4 | quasar), a Hugging Face repository
    (hf_repo: "org/name[@revision]", downloaded) or a directory, e.g. one from scripts/quantize_proj.py. QUASAR keeps
    the BF16 original lm_head, so the engine reads TARGET's NVFP4 one (Q27_LM_HEAD_CKPT, set here); other BF16
    lm_heads are quantized at load. A GGUF (gguf_path: ORG/NAME[@REVISION]:QUANT or a .gguf file) of either model:
    the directory made from its header (gguf_model_dir), whose config.json names the GGUF the engine opens; the vision
    tower is the mmproj GGUF next to it."""
    if gguf := gguf_path(weights):  # (the engine opens the GGUF itself)
        return gguf_model_dir(gguf)
    if weights == "gdnfp4":  # Phase Q: GDN projections in NVFP4 (GPTQ), attention FP8
        try:
            return snapshot(*GDNFP4)
        except FileNotFoundError:
            path = LOCAL_COPIES / GDNFP4_DIR
            if not (path / "config.json").is_file():
                raise FileNotFoundError(f"{GDNFP4[0]}@{GDNFP4[1]} is not in {HF_HUB}: "
                                        "run scripts/download-weights.sh") from None
            return path
    if weights == "glimmer":  # Muse Glimmer 1.5 30B (libglimmer)
        return snapshot(*GLIMMER)
    if weights == "nemochonk":  # NemoChonk Nano 95B A7B (libnemochonk)
        path = snapshot(*NEMOCHONK)
        if not nemochonk_complete(path):
            raise FileNotFoundError(f"{NEMOCHONK[0]} is not downloaded completely (scripts/download_weights.py --weights nemochonk)")
        return nemochonk_model_dir(path)
    if weights == "qwen4-nvfp4":  # Qwen4-35B-A3B (libqwen4), the safetensors release
        return qwen4_model_dir(snapshot(*QWEN4_NVFP4))
    if weights not in ("nvidia", "quasar"):
        repo = hf_repo(weights)
        path = repo_snapshot(*repo) if repo else pathlib.Path(weights)
        return nemochonk_model_dir(path) if nemochonk_release(path) else qwen4_model_dir(path) if qwen4_release(path) else path
    if weights == "quasar":
        os.environ["Q27_LM_HEAD_CKPT"] = str(snapshot(*TARGET))
        return snapshot(*QUASAR)
    return snapshot(*TARGET)


# What a checkpoint's own repository is, for removal(): the weight variants and the releases.
VARIANT_REPOS = {"gdnfp4": GDNFP4, "nvidia": TARGET, "quasar": QUASAR, "bf16": BF16, **RELEASES}


def _blob_key(path: pathlib.Path):
    """What a file's bytes are, through links: the same for a blob, a symbolic link to it and a hard link to it (as
    scripts/download_weights.py --fix-links leaves them on Windows)."""
    st = path.stat()
    return st.st_dev, st.st_ino


def _freed(files) -> int:
    """The bytes that deleting these files frees: of each file whose hard links are all among them (not the shared store's
    small lists)."""
    links = {}
    for f in files:
        if f.is_file() and not f.is_symlink() and f.suffix != ".refs":
            links.setdefault(_blob_key(f), []).append(f)
    return sum(st.st_size for found in links.values() for st in [found[0].stat()] if st.st_nlink <= len(found))


def _store_files(base: pathlib.Path, keys) -> list[pathlib.Path]:
    """The files with these bytes (_blob_key) in the store that the cache's repositories share (huggingface_hub 2:
    hub/blobs/<2 digits>/<hash>, a repository's blobs being links to them) when no repository but `base` uses them, with
    their lists of links (<hash>.refs) and the links of `base`. As huggingface_hub, without a readable list a file
    stays."""
    store, out = HF_HUB / "blobs", []
    if not (store / ".huggingface-shared-blobs").is_file():
        return out
    for f in store.glob("[0-9a-f][0-9a-f]/*"):
        if not re.fullmatch("[0-9a-f]{64}", f.name) or not f.is_file() or _blob_key(f) not in keys:
            continue
        refs = f.with_name(f.name + ".refs")
        try:
            links = [HF_HUB / line for line in refs.read_text(encoding="utf-8").splitlines() if line]
        except (OSError, UnicodeError):
            continue
        links = [x for x in links if os.path.lexists(x)]
        if all(x.parent == base / "blobs" for x in links):
            out += [*links, f, refs]
    return out


def _delete(path):
    """Deletes a file, a read-only one too: huggingface_hub makes its files read-only, and Windows refuses to delete
    such a file. (The attribute belongs to the file, so hard links that stay become writable.)"""
    try:
        os.unlink(path)
    except PermissionError:
        mode = os.lstat(path).st_mode
        if mode & stat.S_IWRITE:
            raise
        os.chmod(path, mode | stat.S_IWRITE)
        try:
            os.unlink(path)
        except OSError:
            os.chmod(path, mode)
            raise


def _delete_tree(folder):
    def failed(function, path, _):
        if function not in (os.unlink, os.remove):
            raise  # (the error being handled)
        _delete(path)

    shutil.rmtree(folder, **{"onexc" if sys.version_info >= (3, 12) else "onerror": failed})


def name_parts(name: str, kind: str = "weights"):
    """(repository, revision or None, tag or None) of a name of a checkpoint (model.weights), an n-gram table (kind "table",
    model.ple_table), a LoRA adapter ("lora", one of model.lora) or a DFlash 2 drafter ("draft", model.draft_model); None for a path, a weight variant or a release."""
    if kind == "lora":
        from qwen27b import adapters
        a = adapters.Adapter(name)
        return (a.repo, a.revision, a.which) if a.repo else None
    if kind == "draft":  # (a tested drafter without a revision: the tested commit)
        r = hf_repo(name)
        return (r[0], r[1] or DFLASH2S.get(r[0]), None) if r else None
    spec = ggufmeta.parse(name)
    if spec:
        return spec[1:] if spec[0] == "repo" else None
    r = None if name in VARIANT_REPOS else hf_repo(name)
    return (*r, None) if r else None


def version_files(names, tag, kind="weights"):
    """The files among a repository's that a name stands for (name_parts' tag): an adapter's, a table's, a GGUF's parts, or
    of a safetensors checkpoint all but the documentation. NotThere / ValueError as ggufmeta.pick."""
    if kind == "lora":
        from qwen27b import adapters
        return adapters.pick(names, tag)
    if kind == "table":
        return [ggufmeta.pick_table(names, tag)]
    if kind == "draft":
        from qwen27b import drafters
        return drafters.files(names)
    if tag or ggufmeta.model_files(names) and not any(n.endswith(".safetensors") for n in names):
        return ggufmeta.parts(ggufmeta.pick(names, tag))
    found = [n for n in names if not re.search(r"\.(md|txt|pdf|png|jpe?g|gif|svg|webp|gitattributes)$|(^|/)LICENSE", n, re.I)]
    if not any(n.endswith(".safetensors") for n in found):
        raise ggufmeta.NotThere("no weights in the repository")
    return found


def local_versions(name: str, kind: str = "weights") -> dict | None:
    """The versions (commits) on this system of what a name stands for: {repo, revision (named), tag, fixed (a weight
    variant or a release: the commit this QJet was tested with), current (the commit in use, None: not downloaded),
    versions: [{commit, downloaded (time), bytes, current}], the newest download first}; None for a path."""
    fixed = VARIANT_REPOS.get(name) if kind == "weights" else None
    parts = (*fixed[:2], None) if fixed else name_parts(name, kind)
    if not parts:
        return None
    repo, rev, tag = parts
    try:
        current = commit_of(repo, rev, tag, kind)
    except FileNotFoundError:
        current = None
    out = []
    for snap in (HF_HUB / f"models--{repo.replace('/', '--')}").glob("snapshots/*"):
        names = [f.relative_to(snap).as_posix() for f in snap.rglob("*") if f.is_file()]
        try:
            files = [snap / f for f in version_files(names, tag, kind)]
        except ValueError:  # (NotThere too)
            continue
        if not all(f.is_file() for f in files) or (not tag and any(n.endswith(".incomplete") for n in names)):
            continue
        out.append({"commit": snap.name, "downloaded": max(f.stat().st_mtime for f in files),
                    "bytes": sum(f.stat().st_size for f in files), "current": snap.name == current})
    out.sort(key=lambda v: -v["downloaded"])
    return {"repo": repo, "revision": rev, "tag": tag, "fixed": bool(fixed),
            "current": current if any(v["current"] for v in out) else None, "versions": out}


def removal(weights: str, kind: str = "weights") -> dict:
    """What removing a downloaded checkpoint deletes from HF_HUB: {"repo", "paths", "bytes", "whole"}. The
    repository's folder, unless it is a GGUF repository that keeps other quantizations: then only this one's files (all
    parts) and the blobs no other file of the repository uses; its vision projector and MTP file stay with the others,
    and a file with a hard link elsewhere (download_weights.py links the same bytes) frees no bytes. The blobs in the
    store that repositories share go too when no other repository uses them (_store_files).
    Draft models and other repositories stay. ValueError for a .gguf file outside the cache, FileNotFoundError when it
    is not downloaded. ORG/NAME:QUANT of a repository of Qwen4-35B-A3B's n-gram tables: that table. ORG/NAME@COMMIT when
    the repository has other versions here: that version's files. kind: name_parts'."""
    if kind == "lora":
        parts = name_parts(weights, kind)
        if not parts:
            raise ValueError(f"{weights} is outside the models folder; delete it yourself")
        spec = ("repo", *parts)
    else:
        spec = ggufmeta.parse(weights)
    if spec and spec[0] == "file":
        raise ValueError(f"{weights} is a file outside the models folder; delete it yourself")
    if weights in VARIANT_REPOS:
        repo = VARIANT_REPOS[weights][0]
    elif spec:
        repo = spec[1]
    elif r := hf_repo(weights):
        repo = r[0]
    else:
        raise ValueError(f"{weights!r} names no checkpoint in the models folder")
    base = HF_HUB / f"models--{repo.replace('/', '--')}"
    if not base.is_dir():
        raise FileNotFoundError(f"{repo} is not in {HF_HUB}")

    def whole():
        files = [f for f in base.rglob("*") if f.is_file()]
        store = [f for f in _store_files(base, {_blob_key(f) for f in files}) if base not in f.parents]
        return {"repo": repo, "paths": [str(p) for p in [base, *store]], "bytes": _freed(files + store), "whole": True}

    if not spec:
        rev = None if weights in VARIANT_REPOS else r[1]
        if not rev or len(list(base.glob("snapshots/*"))) < 2:
            return whole()
        spec = ("repo", repo, rev, None)
    snap = base / "snapshots" / commit_of(repo, spec[2], spec[3], kind)
    files = [f.relative_to(snap).as_posix() for f in snap.rglob("*") if os.path.lexists(f) and not f.is_dir()]
    try:
        tables = [f for f in files if spec[3] and ggufmeta.is_table_file(f) and ggufmeta.file_tag(f).lower() == spec[3].lower()]
        mine = version_files(files, spec[3], kind) if kind == "lora" else tables if len(tables) == 1 \
            else ggufmeta.parts(ggufmeta.pick(files, spec[3])) if spec[3] else files
        if not mine:
            raise ggufmeta.NotThere("nothing there")
    except (ggufmeta.NotThere, ValueError):
        raise FileNotFoundError(f"{weights} is not downloaded") from None
    others = [s for s in base.glob("snapshots/*") if s != snap] if kind == "lora" or not spec[3] else \
        [(s, f) for s in base.glob("snapshots/*") for names in [gguf_files(s)]
         for f in ggufmeta.model_files(names) + [n for n in names if ggufmeta.is_table_file(n)]
         if not (s == snap and f in mine)]
    if not others:
        return whole()
    rest = [f for f in files if f not in mine]
    if any(s != snap for s in base.glob("snapshots/*")) and (repo, snap.name) != QWEN4_MTP[:2] and \
            not any(f.endswith(".safetensors") or ggufmeta.is_table_file(f) for f in rest) and not ggufmeta.model_files(rest):
        mine = files  # (what goes with a version's models only: its vision projector, an unfinished download)
    gone = [snap / f for f in mine if os.path.lexists(snap / f)]
    keys = {_blob_key(p) for p in gone if p.exists()}
    kept = {_blob_key(e) for e in base.glob("snapshots/**/*") if e.is_file() and e not in gone}
    blobs = [b for b in (base / "blobs").glob("*") if b.is_file() and _blob_key(b) in keys - kept]
    blobs = list(dict.fromkeys(blobs + _store_files(base, keys - kept)))
    return {"repo": repo, "paths": [str(p) for p in gone + blobs], "bytes": _freed(gone + blobs), "whole": False}


def remove(weights: str, kind: str = "weights") -> dict:
    """Deletes what removal(weights) lists, and the record of the version in use when it was that one; returns the list."""
    plan = removal(weights, kind)
    parts = name_parts(weights, kind)
    if parts and parts[2] and not plan["whole"]:
        ref = version_ref(parts[0], parts[2], kind)
        if ref.is_file() and ref.read_text(encoding="utf-8").strip() == commit_of(*parts, kind):
            ref.unlink()
    for p in map(pathlib.Path, plan["paths"]):
        if p.is_dir() and not p.is_symlink():
            _delete_tree(p)
        elif os.path.lexists(p):
            _delete(p)
    if not plan["whole"]:
        for snap in (HF_HUB / f"models--{plan['repo'].replace('/', '--')}").glob("snapshots/*"):  # (a version all gone)
            if not any(not f.is_dir() or f.is_symlink() for f in snap.rglob("*")):
                _delete_tree(snap)
    return plan
