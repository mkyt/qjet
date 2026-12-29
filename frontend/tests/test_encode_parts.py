"""Long texts encoded in parts on several cores (tokenizer.py, splits_at_lines): the ids of the whole text, with the split
pattern of each supported model."""

import json
import pathlib
import random
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
tokenizers = pytest.importorskip("tokenizers")
from tokenizer import Tokenizer, parts_of, splits_at_lines  # noqa: E402

UPPER, LOWER = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
TAIL = r"\s*[\r\n]+|\s+(?!\S)|\s+"
S = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
PATTERNS = {
    "qwen": S + r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|" + TAIL,
    "qwen2": S + r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|" + TAIL,
    "glimmer": rf"[^\r\n\p{{L}}\p{{N}}]?{UPPER}*{LOWER}+{S}?|[^\r\n\p{{L}}\p{{N}}]?{UPPER}+{LOWER}*{S}?"
               r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|" + TAIL,
    "nemochonk": rf"[^\r\n\p{{L}}\p{{N}}]?{UPPER}*{LOWER}+|[^\r\n\p{{L}}\p{{N}}]?{UPPER}+{LOWER}*"
                 r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|" + TAIL,
}
WORDS = ["the", "The", "value", "don't", "'s", "x1", "12345", "\u65e5\u672c\u8a9e", "\u304c", "\u304b\u3099", "\u3099", "é", "e\u0301", " ", "  ", "\t",
         "\n", "\n\n", "\r\n", " \n", "\n ", "\n  ", "/", "//", "\n/", "!\n", "!\n/", "}\n", "\u2028", "\u3000", "\x1c", ".", "🙂", "<|end|>"]


def text_of(rng, n):
    return "".join(rng.choice(WORDS) + rng.choice(("", " ", "\n")) for _ in range(n))


def spec_of(pattern, norm):
    tok = tokenizers.Tokenizer(tokenizers.models.BPE(ignore_merges=True))
    pre = tokenizers.pre_tokenizers
    tok.pre_tokenizer = pre.Sequence([pre.Split(tokenizers.Regex(pattern), "isolated"),
                                      pre.ByteLevel(add_prefix_space=False, use_regex=False)])
    if norm:
        tok.normalizer = tokenizers.normalizers.NFC()
    tok.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(vocab_size=600, show_progress=False, special_tokens=["<|end|>"],
                                             initial_alphabet=pre.ByteLevel.alphabet())
    tok.train_from_iterator([text_of(random.Random(0), 4000)], trainer)
    return json.loads(tok.to_str())


@pytest.mark.parametrize("name", PATTERNS)
@pytest.mark.parametrize("norm", (False, True))
def test_parts_encode_as_the_whole(tmp_path, monkeypatch, name, norm):
    import tokenizer as module

    (tmp_path / "tokenizer.json").write_text(json.dumps(spec_of(PATTERNS[name], norm)), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages[0].content }}"}), encoding="utf-8")
    tok = Tokenizer(tmp_path)
    assert tok.in_parts
    monkeypatch.setattr(module.parts_of, "__defaults__", (7,))
    cuts = 0
    for seed in range(60):
        text = text_of(random.Random(seed), 300)
        parts = parts_of(text)
        cuts += len(parts) - 1
        assert "".join(parts) == text
        assert tok.encode(text) == tok.tok.encode(text, add_special_tokens=False).ids
        # and as client text, without added tokens
        assert (tok.prompt_ids([{"role": "user", "content": text}]) ==
                tok.plain.encode(text, add_special_tokens=False).ids)
    assert cuts > 1000


def test_other_rules_are_not_cut():
    good = spec_of(PATTERNS["qwen"], False)
    assert splits_at_lines(good)
    level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    for change in ({"pre_tokenizer": level}, {"pre_tokenizer": None}, {"normalizer": {"type": "Lowercase"}},
                   {"added_tokens": [dict(good["added_tokens"][0], lstrip=True)]},
                   {"added_tokens": [dict(good["added_tokens"][0], content="a\nb")]}):
        assert not splits_at_lines({**good, **change})
    for pattern in (r"\w+|\s+", r"[^x]+|" + PATTERNS["qwen"].replace(r"[\r\n]*", r"[\r\n]*\p{L}*"), r".+|" + PATTERNS["qwen"],
                    r"\n\p{L}|" + PATTERNS["qwen"]):
        spec = json.loads(json.dumps(good))
        spec["pre_tokenizer"]["pretokenizers"][0]["pattern"] = {"Regex": pattern}
        assert not splits_at_lines(spec), pattern
