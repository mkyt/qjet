"""Mistral's tekken.json as a tokenizer.json of the `tokenizers` library (frontend/tokenizer.py reads that).

    python reference/qwen27b/tekken.py <model directory> <output directory>

A tekken vocabulary is a list of byte strings in merge order (the token id is the rank plus the number of special
tokens). BPE by rank equals BPE with one merge per split of a token into two tokens, ordered by the token's rank (then
the parts' ranks), as transformers' TikTokenConverter derives it.
"""

import base64
import json
import pathlib
import sys


def byte_chars():
    """GPT-2's printable character of every byte."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table, n = {b: chr(b) for b in keep}, 0
    for b in range(256):
        if b not in table:
            table[b], n = chr(256 + n), n + 1
    return table


def convert(tekken):
    """The tokenizer.json object of a parsed tekken.json."""
    cfg = tekken["config"]
    n_special = cfg["default_num_special_tokens"]
    size = cfg["default_vocab_size"] - n_special
    toks = [base64.b64decode(t["token_bytes"]) for t in tekken["vocab"][:size]]
    rank = {b: i for i, b in enumerate(toks)}
    table = byte_chars()
    text = lambda b: "".join(table[c] for c in b)  # noqa: E731
    merges = []
    for b in toks:
        if len(b) > 1:
            parts = [(rank[b[:i]], rank[b[i:]]) for i in range(1, len(b)) if b[:i] in rank and b[i:] in rank]
            merges += [[text(toks[x]), text(toks[y])] for x, y in sorted(parts)]
    special = {t["rank"]: t["token_str"] for t in tekken["special_tokens"]}
    names = [special.get(i, f"<SPECIAL_{i}>") for i in range(n_special)]
    return tokenizer_json(names, [text(b) for b in toks], merges, cfg["pattern"])


def tokenizer_json(names, tokens, merges, pattern):
    """The tokenizer.json object of a tekken vocabulary: the special tokens' names, then the others as byte characters,
    the merges as pairs and the pre-tokenizer's pattern (a GGUF holds all but the last: ggufmeta.tokenizer_json)."""
    vocab = {s: i for i, s in enumerate(names)} | {t: i + len(names) for i, t in enumerate(tokens)}
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for i, s in enumerate(names)],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": vocab, "merges": merges}}


TOKENIZER_CONFIG = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>",
                    "tokenizer_class": "TokenizersBackend", "clean_up_tokenization_spaces": False}


def main():
    src, out = map(pathlib.Path, sys.argv[1:3])
    spec = convert(json.loads((src / "tekken.json").read_text(encoding="utf-8")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    (out / "tokenizer_config.json").write_text(json.dumps(TOKENIZER_CONFIG, indent=1), encoding="utf-8")
    print(f"wrote {out}/tokenizer.json ({len(spec['model']['vocab'])} tokens, {len(spec['model']['merges'])} merges)")


if __name__ == "__main__":
    main()
