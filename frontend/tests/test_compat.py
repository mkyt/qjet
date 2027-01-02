"""download_weights.py --check (compat): whether the server runs a checkpoint from its headers, a GGUF repository's
quantizations, and its tokenizer and chat template next to the model's (the digests in frontend/models/*.toml)."""

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "frontend"), str(ROOT / "frontend/tests")]

import catalog  # noqa: E402
import download_weights as dw  # noqa: E402
from qjet import checkpoints, gguf_tokenizer, ggufmeta, paths  # noqa: E402
from test_gguf_weights import qwen_vocabulary, write_gguf  # noqa: E402

DIMS = {"general.architecture": "qwen35", "qwen35.embedding_length": 5120, "qwen35.block_count": 65}


def repo(tmp_path):
    """A downloaded GGUF repository of two quantizations (one the engine runs, one with BF16 matrices) and a vision
    tower."""
    snap = tmp_path / "hub" / "models--a--M-GGUF" / "snapshots" / "c"
    snap.mkdir(parents=True)
    kv = {**DIMS, **qwen_vocabulary()}
    write_gguf(snap / "M-Q4_K_M.gguf", kv, {"blk.0.ffn_down.weight": (12, (5120, 17408))})
    write_gguf(snap / "M-Q8_K_XL.gguf", kv, {"blk.0.ffn_down.weight": (30, (5120, 17408))})
    (snap / "mmproj-BF16.gguf").write_bytes(b"x" * 10)
    return snap, kv


def test_a_gguf_repositorys_quantizations(tmp_path):
    snap, _ = repo(tmp_path)
    c = dw.compat(str(snap / "M-Q4_K_M.gguf"))
    assert c["format"] == "gguf" and c["family"] == "qwen3_5" and c["ok"] and c["quant"] == "Q4_K_M"
    assert c["mmproj"] == "mmproj-BF16.gguf" and c["download"] == 0
    q = {x["tag"]: x for x in c["quants"]}
    assert set(q) == {"Q4_K_M", "Q8_K_XL"} and q["Q4_K_M"]["checked"] and not q["Q8_K_XL"]["checked"]
    c = dw.compat(str(snap / "M-Q4_K_M.gguf"), all_quants=True)
    q = {x["tag"]: x for x in c["quants"]}
    assert q["Q8_K_XL"]["checked"] and not q["Q8_K_XL"]["ok"] and "BF16" in q["Q8_K_XL"]["why"]
    # the fake vocabulary is shaped as Qwen's but is not it
    assert c["tokenizer"]["same"] is False and not c["tokenizer"]["vocabulary"] and "spec = none" in c["tokenizer"]["text"]
    assert c["template"]["same_as"] is None and "its own" in c["template"]["text"]


def test_the_same_tokenizer_and_a_known_template(tmp_path, monkeypatch):
    snap, kv = repo(tmp_path)
    vocab, added = gguf_tokenizer.vocabulary_digest(gguf_tokenizer.tokenizer_json(kv))
    model = dict(catalog.models()["qwen3_5"], vocabulary=vocab, added_tokens=added,
                 templates={gguf_tokenizer.template_digest(kv["tokenizer.chat_template"]): "the test's"})
    monkeypatch.setattr(dw, "model_info", lambda family: model)
    c = dw.compat(str(snap / "M-Q4_K_M.gguf"))
    assert c["tokenizer"]["same"] and c["template"]["same_as"] == "the test's"
    model["added_tokens"] = "0" * 16
    c = dw.compat(str(snap / "M-Q4_K_M.gguf"))
    assert c["tokenizer"]["vocabulary"] and not c["tokenizer"]["same"] and "added tokens" in c["tokenizer"]["text"]


def test_not_a_checkpoint():
    assert "not a weight variant" in dw.compat("nothing here")["why"]
    assert "no such file" in dw.compat("/no/such/m-Q4_K_M.gguf")["why"]


def test_the_models_digests_are_those_of_the_real_files():
    # The digests in frontend/models/*.toml: of the measured checkpoints' tokenizer and templates (skipped where the
    # checkpoint is not downloaded). A GGUF's vocabulary and Qwen's tokenizer.json give the same digests.
    models = catalog.models()
    checked = 0
    for weights, fam in (("gdnfp4", "qwen3_5"), ("glimmer", "muse_glimmer")):
        try:
            d = paths.engine_target(weights) if weights != "glimmer" else paths.snapshot(*checkpoints.GLIMMER)
            tok = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError):
            continue
        assert gguf_tokenizer.vocabulary_digest(tok) == (models[fam]["vocabulary"], models[fam]["added_tokens"])
        checked += 1
    for weights, fam in ((checkpoints.GGUF_TESTED, "qwen3_5"), ("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", "qwen4_moe"),
                         ("unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL", "muse_glimmer")):
        try:
            gg = paths.gguf_path(weights)
        except FileNotFoundError:
            continue
        kv, _ = ggufmeta.header(gg)
        assert gguf_tokenizer.vocabulary_digest(gguf_tokenizer.tokenizer_json(kv)) == (models[fam]["vocabulary"], models[fam]["added_tokens"])
        assert gguf_tokenizer.template_digest(kv["tokenizer.chat_template"]) in models[fam]["templates"]
        checked += 1
    if not checked:
        pytest.skip("no measured checkpoint downloaded")
