"""The tokenizer.json of a GGUF's vocabulary, whether that vocabulary is the model's (the engines are built for its token
ids), and the chat templates."""

import hashlib
import json
import pathlib
import re

from . import ggufmeta

TEMPLATES = pathlib.Path(__file__).resolve().parents[1] / "frontend/templates"  # the server's own chat templates

# Token ids the engines are built for (Qwen3.8-27B and Qwen4-35B-A3B share the vocabulary): the end of a turn, the
# vision marks and the reasoning marks.
QWEN_TOKENS = {248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>", 248053: "<|vision_start|>",
               248054: "<|vision_end|>", 248056: "<|image_pad|>", 248057: "<|video_pad|>", 248068: "<think>",
               248069: "</think>"}

# The same for NemoChonk Nano: the end of a turn and the marks of its chat format
NEMOCHONK_TOKENS = {1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 9: "[TOOL_CALLS]", 32: "[ARGS]", 34: "[THINK]",
                    35: "[/THINK]", 36: "[MODEL_SETTINGS]"}

# The same for Muse Glimmer: the ends of a text and a turn, the marks of its messages, images and videos
GLIMMER_TOKENS = {200000: "<|begin_of_text|>", 200001: "<|end_of_text|>", 200007: "<|eom|>", 200008: "<|eot|>",
                  200018: "<|finetune_right_pad|>", 200022: "<|start|>", 200023: "<|message|>", 200080: "<|image_start|>",
                  200081: "<|image_end|>", 200082: "<|vid_start|>", 200083: "<|vid_end|>",
                  200087: "<|vid_frame_separator|>", 200091: "<|video|>", 200092: "<|patch|>"}


def vocabulary_problem(kv):
    """None if a GGUF's vocabulary is its model's (Qwen's, Muse Glimmer's or NemoChonk's), as the engines read it (its
    tokenizer made by tokenizer_json, the ids of QWEN_TOKENS, GLIMMER_TOKENS or NEMOCHONK_TOKENS, a chat template), else
    why not."""
    if ggufmeta.model_type(kv) == "nemochonk":  # (the server's own chat template: model_dirs.NEMOCHONK_TEMPLATE)
        tokens = kv.get("tokenizer.ggml.tokens") or []
        if kv.get("tokenizer.ggml.pre") not in TEKKEN_PATTERNS or len(tokens) != 262144:
            return f"another vocabulary than NemoChonk's (pre {kv.get('tokenizer.ggml.pre')}, {len(tokens)} tokens)"
        bad = [f"{i}: {t}" for i, t in NEMOCHONK_TOKENS.items() if tokens[i] != t]
        return f"another vocabulary than NemoChonk's (expected {', '.join(bad)})" if bad else None
    try:
        tok = tokenizer_json(kv)
    except (ValueError, KeyError) as e:
        return str(e)
    tokens = kv["tokenizer.ggml.tokens"]
    if ggufmeta.model_type(kv) == "muse_glimmer":
        bad = [f"{i}: {t}" for i, t in GLIMMER_TOKENS.items() if i >= len(tokens) or tokens[i] != t]
        if len(tokens) != 202048 or len(tok["model"]["vocab"]) != 200000 or bad:
            return f"another vocabulary than Muse Glimmer's ({len(tokens)} tokens, {len(tok['model']['vocab'])} of them " \
                   f"normal{'; expected ' + ', '.join(bad) if bad else ''})"
        return None if kv.get("tokenizer.chat_template") else "no chat template (tokenizer.chat_template)"
    if len(tokens) > 248320 or len(tok["model"]["vocab"]) != 248044:
        return f"another vocabulary than Qwen's ({len(tokens)} tokens, {len(tok['model']['vocab'])} of them normal)"
    bad = [f"{i}: {t}" for i, t in QWEN_TOKENS.items() if i >= len(tokens) or tokens[i] != t]
    if bad:
        return f"another vocabulary than Qwen's (expected {', '.join(bad)})"
    if not kv.get("tokenizer.chat_template"):
        return "no chat template (tokenizer.chat_template)"
    return None


def special_tokens(kv):
    """{bos_token: text, eos_token: ..., ...} of a GGUF's special token ids, as transformers passes them to a
    template."""
    tokens = kv.get("tokenizer.ggml.tokens") or []
    out = {}
    for name in ("bos", "eos", "unknown", "padding"):
        i = kv.get(f"tokenizer.ggml.{name}_token_id")
        if isinstance(i, int) and 0 <= i < len(tokens):
            out[{"unknown": "unk", "padding": "pad"}.get(name, name) + "_token"] = tokens[i]
    return out


# The pre-tokenizer of Qwen's byte-level BPE (Qwen3.5 / Qwen3.8 and Qwen4: llama.cpp's "qwen35" / "qwen4"), as
# tokenizer.json writes it.
QWEN_PRETOKENIZE = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
# Muse Glimmer's (llama.cpp's "inkling2")
GLIMMER_PRETOKENIZE = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
PRETOKENIZERS = {"qwen35": QWEN_PRETOKENIZE, "qwen4": QWEN_PRETOKENIZE, "inkling2": GLIMMER_PRETOKENIZE}
# Mistral's tekken vocabularies by llama.cpp's name: the pattern of the release's tekken.json (v15)
TEKKEN_PATTERNS = {"tekken-num3": (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")}
# Added tokens that are text in Qwen's tokenizers ("special": false, so decoding keeps them): the reasoning, tool call
# and code completion marks. A GGUF marks every added token as a control token.
TEXT_TOKENS = re.compile(r"</?(think|tool_call|tool_response)>|<\|fim_\w+\|>|<\|repo_name\|>|<\|file_sep\|>")


def tokenizer_json(kv):
    """A tokenizer.json (dict) of a GGUF's vocabulary, as Qwen's own: the byte-level BPE of tokenizer.ggml.tokens and
    merges, its control and user-defined tokens as added tokens (the unused padding entries are left out). ValueError
    for a vocabulary that is not Qwen's kind (another tokenizer model or pre-tokenizer). A tekken vocabulary
    (TEKKEN_PATTERNS) as the release's converted one (tekken.convert)."""
    if (pattern := TEKKEN_PATTERNS.get(kv.get("tokenizer.ggml.pre"))) and kv.get("tokenizer.ggml.model") == "gpt2":
        from . import tekken

        n = kv["tokenizer.ggml.token_type"].index(1)  # (the special tokens come first)
        tokens = kv["tokenizer.ggml.tokens"]
        return tekken.tokenizer_json(tokens[:n], tokens[n:], [m.split(" ", 1) for m in kv["tokenizer.ggml.merges"]], pattern)
    pre = kv.get("tokenizer.ggml.pre")
    if pre == "llama4" and ggufmeta.model_type(kv) == "muse_glimmer":  # (some GGUFs of Muse Glimmer say so: the same pattern)
        pre = "inkling2"
    if kv.get("tokenizer.ggml.model") != "gpt2" or pre not in PRETOKENIZERS:
        raise ValueError(f"not a vocabulary the server knows (tokenizer.ggml.model {kv.get('tokenizer.ggml.model')}, "
                         f"pre {kv.get('tokenizer.ggml.pre')})")
    tokens, types, merges = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"], kv["tokenizer.ggml.merges"]
    vocab, added = {}, []
    for i, (t, ty) in enumerate(zip(tokens, types)):
        if ty == 1:  # (normal)
            vocab[t] = i
        elif ty in (3, 4):  # (control, user-defined)
            added.append({"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": not TEXT_TOKENS.fullmatch(t)})
    if pre == "inkling2":
        bos = kv["tokenizer.ggml.bos_token_id"]
        return _glimmer_tokenizer(tokens[bos], bos, vocab, added, merges)
    byte_level = {"add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": PRETOKENIZERS[pre]}, "behavior": "Isolated",
                 "invert": False},
                dict(type="ByteLevel", **byte_level)]},
            "post_processor": dict(type="ByteLevel", **byte_level), "decoder": dict(type="ByteLevel", **byte_level),
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                      "vocab": vocab, "merges": [m.split(" ", 1) for m in merges]}}


def _glimmer_tokenizer(bos, bos_id, vocab, added, merges):
    """tokenizer_json() of Muse Glimmer: its checkpoint's file (no normalizer, the text after <|begin_of_text|>)."""
    text = {"Sequence": {"id": "A", "type_id": 0}}
    first = {"SpecialToken": {"id": bos, "type_id": 0}}
    pair = [first, text, {"SpecialToken": {"id": bos, "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}]
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": GLIMMER_PRETOKENIZE}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
            "post_processor": {"type": "TemplateProcessing", "single": [first, text], "pair": pair,
                               "special_tokens": {bos: {"id": bos, "ids": [bos_id], "tokens": [bos]}}},
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                      "vocab": vocab, "merges": [m.split(" ", 1) for m in merges]}}


def vocabulary_digest(tok):
    """(vocabulary, added tokens) of a tokenizer.json (dict, also tokenizer_json's) as two short digests: the first of
    what gives the normal token ids their meaning (model type, vocabulary, merges), the second of the added tokens'
    ids and texts. Qwen's tokenizer.json and a GGUF of Qwen's vocabulary give the same digests; the models' files
    (frontend/models/*.toml) hold their own."""
    model = tok["model"]
    merges = [m if isinstance(m, str) else " ".join(m) for m in model.get("merges", ())]
    vocab = json.dumps([model.get("type"), model.get("vocab"), merges], sort_keys=True)
    added = json.dumps(sorted((a["id"], a["content"]) for a in tok.get("added_tokens", ())))
    return hashlib.sha256(vocab.encode()).hexdigest()[:16], hashlib.sha256(added.encode()).hexdigest()[:16]


def template_digest(text):
    """A chat template's text as a short digest (the models' files name the templates they know by it)."""
    return hashlib.sha256(text.encode()).hexdigest()[:16] if isinstance(text, str) and text.strip() else None
