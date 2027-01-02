"""GGUF weights named as llama.cpp names them (qjet/gguf_names.py, paths.gguf_path), their header checks,
and the chat template a GGUF brings (tokenizer.Tokenizer with a .gguf template). A small GGUF is written here; the
tests with the real file are skipped when it is not downloaded."""

import json
import os
import pathlib
import struct
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "frontend"), str(ROOT)]

from qjet import basalt, checkpoints, downloads, gguf_names, gguf_tokenizer, ggufmeta, model_dirs, paths, releases  # noqa: E402

UNSLOTH = ["Qwen3.8-27B-UD-Q4_K_XL.gguf", "Qwen3.8-27B-UD-Q4_K_M.gguf", "Qwen3.8-27B-Q8_0.gguf", "mmproj-F16.gguf",
           "imatrix_unsloth.gguf", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "Qwen3.8-27B-Q4_0.gguf",
           "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"]


def test_parse():
    assert gguf_names.parse("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL") == ("repo", "unsloth/Qwen3.8-27B-GGUF", None, "UD-Q4_K_XL")
    assert gguf_names.parse("a/b@v1.0:Q8_0") == ("repo", "a/b", "v1.0", "Q8_0")
    assert gguf_names.parse("C:\\models\\x.GGUF") == ("file", pathlib.Path("C:\\models\\x.GGUF"))
    for w in ("gdnfp4", "a/b", "a/b@main", "/models/dir"):
        assert gguf_names.parse(w) is None
    assert paths.hf_repo("a/b:Q8_0") is None  # (not a safetensors repository)


def test_pick_matches_like_llama_cpp():
    assert gguf_names.model_files(UNSLOTH) == sorted(["BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "Qwen3.8-27B-Q4_0.gguf",
                                                    "Qwen3.8-27B-Q8_0.gguf", "Qwen3.8-27B-UD-Q4_K_M.gguf",
                                                    "Qwen3.8-27B-UD-Q4_K_XL.gguf"])
    assert gguf_names.tags(gguf_names.model_files(UNSLOTH)) == ["BF16", "Q4_0", "Q8_0", "UD-Q4_K_M", "UD-Q4_K_XL"]
    assert gguf_names.pick(UNSLOTH, "UD-Q4_K_XL") == "Qwen3.8-27B-UD-Q4_K_XL.gguf"
    assert gguf_names.pick(UNSLOTH, "ud-q4_k_xl") == "Qwen3.8-27B-UD-Q4_K_XL.gguf"
    assert gguf_names.pick(UNSLOTH, "Q4_K_XL") == "Qwen3.8-27B-UD-Q4_K_XL.gguf"  # (the name ends with the tag)
    assert gguf_names.pick(UNSLOTH, "Q4_0") == "Qwen3.8-27B-Q4_0.gguf"  # (not the MTP draft)
    assert gguf_names.pick(UNSLOTH, None) == "Qwen3.8-27B-UD-Q4_K_M.gguf"  # (llama.cpp's Q4_K_M)
    assert gguf_names.pick(["x-Q6_K.gguf", "mmproj-F16.gguf"], None) == "x-Q6_K.gguf"  # (the only model file)
    both = ["m-Q4_K_XL.gguf", "m-UD-Q4_K_XL.gguf"]
    assert gguf_names.pick(both, "Q4_K_XL") == "m-Q4_K_XL.gguf" and gguf_names.pick(both, "UD-Q4_K_XL") == "m-UD-Q4_K_XL.gguf"
    with pytest.raises(gguf_names.NotThere, match="no Q6_K file.*UD-Q4_K_XL"):
        gguf_names.pick(UNSLOTH, "Q6_K")
    assert gguf_names.pick(UNSLOTH, "BF16") == "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf"  # (check() refuses it)
    assert gguf_names.parts("BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf") == [
        "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"]
    assert gguf_names.parts("m-Q8_0.gguf") == ["m-Q8_0.gguf"]
    assert gguf_names.companions(UNSLOTH + ["mmproj-BF16.gguf"], "Qwen3.8-27B-Q4_0.gguf") == [
        "mmproj-BF16.gguf", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"]
    assert gguf_names.companions(UNSLOTH, "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", mtp=False) == ["mmproj-F16.gguf"]
    with pytest.raises(ValueError, match="several"):
        gguf_names.pick(["a/m-Q8_0.gguf", "b/m-Q8_0.gguf"], "Q8_0")


def _value(v):
    if isinstance(v, str):
        b = v.encode()
        return struct.pack("<I", 8), struct.pack("<Q", len(b)) + b
    if isinstance(v, int):
        return struct.pack("<I", 4), struct.pack("<I", v)
    if isinstance(v, list):
        if all(isinstance(x, str) for x in v):
            items = b"".join(struct.pack("<Q", len(x.encode())) + x.encode() for x in v)
            return struct.pack("<I", 9), struct.pack("<IQ", 8, len(v)) + items
        return struct.pack("<I", 9), struct.pack("<IQ", 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
    raise TypeError(v)


def write_gguf(path, kv, tensors):
    """A GGUF v3 header (no tensor data): kv {key: str | int | list}, tensors {name: (type, shape row-major)}."""
    out = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(kv))]
    for k, v in kv.items():
        t, b = _value(v)
        out += [struct.pack("<Q", len(k)) + k.encode(), t, b]
    for name, (t, shape) in tensors.items():
        out += [struct.pack("<Q", len(name)) + name.encode(), struct.pack("<I", len(shape)),
                struct.pack(f"<{len(shape)}Q", *reversed(shape)), struct.pack("<IQ", t, 0)]
    path.write_bytes(b"".join(out))


KV = {"general.architecture": "qwen35", "qwen35.embedding_length": 5120, "qwen35.block_count": 65,
      "tokenizer.ggml.tokens": ["a", "b", "ab", "<|im_end|>", "[PAD4]"], "tokenizer.ggml.merges": ["a b"],
      "tokenizer.ggml.eos_token_id": 3, "tokenizer.chat_template": "{{ messages[0].content }}|{{ eos_token }}"}


def test_header_checks(tmp_path):
    f = tmp_path / "m-Q4_K_M.gguf"
    write_gguf(f, KV, {"blk.0.ffn_down.weight": (12, (5120, 17408)), "blk.64.nextn.eh_proj.weight": (3, (5120, 10240))})
    kv, tensors = ggufmeta.header(f)
    assert kv["tokenizer.ggml.tokens"][3] == "<|im_end|>" and tensors["blk.0.ffn_down.weight"] == (12, (5120, 17408))
    assert ggufmeta.check(kv, tensors) is None  # (the MTP layer's Q4_1 is not read)
    assert ggufmeta.check(kv, dict(tensors, x=(21, (1, 256)), y=(29, (1, 256)))) is None  # (IQ3_S, IQ1_M)
    assert "BF16" in ggufmeta.check(kv, dict(tensors, x=(30, (1, 256))))  # (a BF16 matrix: UD-Q8_K_XL)
    assert "not a model the server runs" in ggufmeta.check(dict(kv, **{"general.architecture": "llama"}), tensors)
    assert "split into 2 files" in ggufmeta.check(dict(kv, **{"split.count": 2}), tensors)
    assert ggufmeta.model_type(kv) == "qwen3_5"
    assert gguf_tokenizer.special_tokens(kv) == {"eos_token": "<|im_end|>"}
    with open(f, "rb") as fh:  # (the downloader reads the header through ranged requests: any read(n))
        assert ggufmeta.read_header(fh.read)[0] == kv
    with pytest.raises(ValueError, match="truncated"):
        ggufmeta.read_header(__import__("io").BytesIO(f.read_bytes()[:100]).read)


def qwen_vocabulary():
    """tokenizer.ggml.* of a vocabulary shaped as Qwen's: 248,044 normal tokens, the added ones at their ids, padding."""
    tokens = [f"t{i}" for i in range(248044)] + [f"<|x{i}|>" for i in range(248044, 248077)]
    for i, t in gguf_tokenizer.QWEN_TOKENS.items():
        tokens[i] = t
    types = [1] * 248044 + [3] * 33 + [5] * (248320 - 248077)
    tokens += [f"[PAD{i}]" for i in range(248077, 248320)]
    return {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35", "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": [], "tokenizer.ggml.eos_token_id": 248046,
            "tokenizer.chat_template": "{{ messages[0].content }}|{{ eos_token }}"}


def test_vocabulary_problem():
    kv = qwen_vocabulary()
    assert gguf_tokenizer.vocabulary_problem(kv) is None
    tokens = list(kv["tokenizer.ggml.tokens"])
    tokens[248056], tokens[248057] = tokens[248057], tokens[248056]
    assert "248056: <|image_pad|>" in gguf_tokenizer.vocabulary_problem(dict(kv, **{"tokenizer.ggml.tokens": tokens}))
    assert "248043 of them normal" in gguf_tokenizer.vocabulary_problem(
        dict(kv, **{"tokenizer.ggml.token_type": [3] + kv["tokenizer.ggml.token_type"][1:]}))
    assert "no chat template" in gguf_tokenizer.vocabulary_problem(dict(kv, **{"tokenizer.chat_template": ""}))
    assert "not a vocabulary the server knows" in gguf_tokenizer.vocabulary_problem(dict(kv, **{"tokenizer.ggml.pre": "llama-bpe"}))


def test_qwen35_gguf_model_dir(tmp_path, monkeypatch):
    # A GGUF of Qwen3.8-27B needs no other checkpoint: the server's directory is made from its header, its
    # config.json names the GGUF for the engine, and the downloader takes the repository's mmproj along.
    import launch

    hub = tmp_path / "hub"
    commit = "e" * 40
    snap = hub / "models--org--m-GGUF" / "snapshots" / commit
    snap.mkdir(parents=True)
    write_gguf(snap / "m-Q4_K_M.gguf", dict(KV, **qwen_vocabulary()), {"blk.0.ffn_down.weight": (12, (5120, 17408))})
    (hub / "models--org--m-GGUF" / "refs").mkdir()
    (hub / "models--org--m-GGUF" / "refs" / "main").write_text(commit)
    monkeypatch.setattr(paths, "HF_HUB", hub)
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    w = "org/m-GGUF:Q4_K_M"
    d = paths.engine_target(w)
    assert d.parent == tmp_path / "qjet" / "gguf" and paths.model_type(w) == "qwen3_5" and launch.family(w) == "qwen3_5"
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["model_type"] == "qwen3_5" and cfg["gguf"] == str(snap / "m-Q4_K_M.gguf")
    assert json.loads((d / "generation_config.json").read_text())["eos_token_id"] == [248046, 248044]
    assert launch.gguf_check(w) is None and launch.model_dir(w) == d
    assert gguf_names.companions(UNSLOTH, "Qwen3.8-27B-UD-Q4_K_XL.gguf", mtp=False) == ["mmproj-F16.gguf"]


@pytest.mark.skipif(os.name == "nt", reason="links need a privilege there")
def test_a_gguf_that_is_a_link_to_its_blob_keeps_its_name(tmp_path, monkeypatch):
    # (what huggingface_hub leaves, e.g. `hf download`: the engine tells a GGUF by its name)
    monkeypatch.setattr(paths, "HF_HUB", tmp_path / "hub")
    blob, snap = tmp_path / "blobs" / ("f" * 64), tmp_path / "snapshots" / "c"
    for d in (blob.parent, snap):
        d.mkdir(parents=True)
    write_gguf(blob, dict(KV, **qwen_vocabulary()), {"blk.0.ffn_down.weight": (12, (5120, 17408))})
    (snap / "m-Q4_K_M.gguf").symlink_to(blob)
    d = model_dirs.gguf_model_dir(snap / "m-Q4_K_M.gguf")
    assert d.name.startswith("m-Q4_K_M-") and json.loads((d / "config.json").read_text())["gguf"] == str(snap / "m-Q4_K_M.gguf")


QWEN4_KV = {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 2048, "qwen4exp.block_count": 41,
            "qwen4exp.expert_count": 256, "qwen4exp.ple.eos_token_id": 3, "split.count": 2, "split.no": 0,
            "general.name": "Qwen4-35B-A3B", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen4",
            "tokenizer.ggml.tokens": ["a", "b", "ab", "<|endoftext|>", "<|im_end|>", "<think>", "[PAD6]"],
            "tokenizer.ggml.token_type": [1, 1, 1, 3, 3, 3, 5], "tokenizer.ggml.merges": ["a b"],
            "tokenizer.ggml.eos_token_id": 4, "tokenizer.chat_template": "{{ messages[0].content }}|{{ eos_token }}"}
QWEN4_TENSORS = {"token_embd.weight": (20, (7, 2048)), "blk.0.ffn_down_exps.weight": (12, (256, 2048, 512)),
                 "blk.0.indexer.q_proj.weight": (30, (512, 2048)), "blk.0.ple_conv1d.weight": (1, (4, 128))}


GLIMMER_KV = {"general.architecture": "muse-glimmer", "muse-glimmer.embedding_length": 6656, "muse-glimmer.block_count": 52}


def test_fp8_matrices_of_the_27b():
    kv = {"general.architecture": "qwen35", "qwen35.embedding_length": 5120, "qwen35.block_count": 64}
    ok = {"blk.3.attn_q.weight": (43, (12288, 5120)), "blk.0.ssm_out.weight": (43, (5120, 6144))}
    assert ggufmeta.check(kv, ok) is None
    assert "F8_E4M3" in ggufmeta.check(kv, {"blk.0.ffn_down.weight": (43, (5120, 17408))})


def test_glimmer_header_checks():
    tensors = {"blk.0.ffn_down.weight": (12, (6656, 19968)), "blk.0.attn_q.weight": (14, (6656, 6656))}
    assert ggufmeta.check(GLIMMER_KV, tensors) is None and ggufmeta.model_type(GLIMMER_KV) == "muse_glimmer"
    assert "BF16" in ggufmeta.check(GLIMMER_KV, dict(tensors, x=(30, (1, 6656))))  # (unsloth's BF16)
    assert ggufmeta.check(GLIMMER_KV, dict(tensors, x=(40, (1, 6656)))) is None  # (its NVFP4 in a GGUF)
    assert 43 not in ggufmeta.ENGINE_TYPES and ggufmeta.check(GLIMMER_KV, dict(tensors, x=(43, (1, 6656))))
    assert "split into 2 files" in ggufmeta.check(dict(GLIMMER_KV, **{"split.count": 2}), tensors)
    assert "not Muse Glimmer 1.5 30B" in ggufmeta.check(dict(GLIMMER_KV, **{"muse-glimmer.block_count": 40}), tensors)
    assert gguf_names.model_files(["m-UD-Q4_K_XL.gguf", "dflash-m-Q8_0.gguf", "mmproj-m-BF16.gguf"]) == ["m-UD-Q4_K_XL.gguf"]


def glimmer_vocabulary():
    """tokenizer.ggml.* of a vocabulary shaped as Muse Glimmer's: 200,000 normal tokens, 2,048 added ones."""
    tokens = [f"t{i}" for i in range(200000)] + [f"<|x{i}|>" for i in range(200000, 202048)]
    for i, t in gguf_tokenizer.GLIMMER_TOKENS.items():
        tokens[i] = t
    return {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "inkling2", "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": [1] * 200000 + [3] * 2048, "tokenizer.ggml.merges": [],
            "tokenizer.ggml.bos_token_id": 200000, "tokenizer.ggml.eos_token_id": 200001,
            "tokenizer.chat_template": "{{ messages[0].content }}"}


def test_glimmer_gguf_model_dir(tmp_path, monkeypatch):
    import launch

    vocab = glimmer_vocabulary()
    assert gguf_tokenizer.vocabulary_problem({**GLIMMER_KV, **vocab}) is None
    tokens = list(vocab["tokenizer.ggml.tokens"])
    tokens[200023] = "<|other|>"
    assert "200023: <|message|>" in gguf_tokenizer.vocabulary_problem({**GLIMMER_KV, **vocab, "tokenizer.ggml.tokens": tokens})
    # (some GGUFs name Llama 4's pre-tokenizer, the same pattern: the same tokenizer; for another model it stays unknown)
    llama4 = {**GLIMMER_KV, **vocab, "tokenizer.ggml.pre": "llama4"}
    assert gguf_tokenizer.vocabulary_problem(llama4) is None
    assert gguf_tokenizer.tokenizer_json(llama4) == gguf_tokenizer.tokenizer_json({**GLIMMER_KV, **vocab})
    assert "expected 200023: <|message|>" in gguf_tokenizer.vocabulary_problem({**llama4, "tokenizer.ggml.tokens": tokens})
    assert "pre llama4" in gguf_tokenizer.vocabulary_problem({**llama4, "general.architecture": "qwen35"})
    hub, commit = tmp_path / "hub", "e" * 40
    snap = hub / "models--org--g-GGUF" / "snapshots" / commit
    snap.mkdir(parents=True)
    (hub / "models--org--g-GGUF" / "refs").mkdir()
    (hub / "models--org--g-GGUF" / "refs" / "main").write_text(commit)
    write_gguf(snap / "g-Q4.gguf", {**GLIMMER_KV, **vocab}, {"blk.0.ffn_down.weight": (12, (6656, 19968))})
    monkeypatch.setattr(paths, "HF_HUB", hub)
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    w = "org/g-GGUF:Q4"
    assert launch.family(w) == "muse_glimmer" and launch.gguf_check(w) is None
    d = paths.engine_target(w)
    assert json.loads((d / "config.json").read_text())["gguf"] == str(snap / "g-Q4.gguf")
    assert sorted(json.loads((d / "generation_config.json").read_text())["eos_token_id"]) == [200001, 200008]
    assert json.loads((d / "processor_config.json").read_text())["image_processor"]["max_image_tokens"] == 4096
    assert not (d / "preprocessor_config.json").exists()  # (Qwen's)


def test_glimmer_gguf_is_the_checkpoints_tokenizer():
    """tokenizer.json, processor_config.json and the end tokens made for a GGUF: the checkpoint's own."""
    try:
        gg, own = paths.gguf_path("unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL"), paths.snapshot(*checkpoints.GLIMMER)
        want = json.loads((own / "tokenizer.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        pytest.skip("not downloaded")
    kv, tensors = ggufmeta.header(gg)
    assert ggufmeta.check(kv, tensors) is None and gguf_tokenizer.vocabulary_problem(kv) is None
    assert gguf_tokenizer.tokenizer_json(kv) == want
    processor = json.loads((own / "processor_config.json").read_text())
    for part in ("image_processor", "video_processor"):
        assert model_dirs.GLIMMER_PROCESSOR[part].items() <= processor[part].items()


def test_qwen4_header_checks():
    assert ggufmeta.check(QWEN4_KV, QWEN4_TENSORS) is None and ggufmeta.model_type(QWEN4_KV) == "qwen4_moe"
    assert "BF16" in ggufmeta.check(QWEN4_KV, dict(QWEN4_TENSORS, **{"blk.0.attn_q.weight": (30, (1, 2048))}))
    for t in (13, 14, 8, 12, 23, 30):  # (Q5_K, Q6_K, Q8_0: unsloth's; Q4_K, IQ4_XS, BF16: others')
        assert ggufmeta.check(QWEN4_KV, dict(QWEN4_TENSORS, **{"token_embd.weight": (t, (7, 2048))})) is None
    table = (160003584, 128)
    one = dict(QWEN4_KV, **{"split.count": 1})  # (a model in one file, with the table or without)
    assert ggufmeta.check(one, QWEN4_TENSORS) is None
    assert ggufmeta.check(one, dict(QWEN4_TENSORS, **{"per_layer_token_embd.weight": (6, table)})) is None
    assert "Q4_K" in ggufmeta.check(one, dict(QWEN4_TENSORS, **{"per_layer_token_embd.weight": (12, table)}))
    assert "first of two" in ggufmeta.check(dict(QWEN4_KV, **{"split.count": 3}), QWEN4_TENSORS)
    assert "first of two" in ggufmeta.check(dict(QWEN4_KV, **{"split.no": 1}), QWEN4_TENSORS)
    assert "not Qwen4-35B-A3B" in ggufmeta.check(dict(QWEN4_KV, **{"qwen4exp.expert_count": 128}), QWEN4_TENSORS)
    for t in (20, 6, 7, 8, 1, 30):  # (IQ4_NL, Q5_0, Q5_1, Q8_0, F16, BF16)
        assert ggufmeta.check_table({"per_layer_token_embd.weight": (t, table)}) is None
    assert "Q5_1" in ggufmeta.check_table({"per_layer_token_embd.weight": (12, table)})
    assert "another model's" in ggufmeta.check_table({"per_layer_token_embd.weight": (20, (512, 128))})
    assert "no n-gram table" in ggufmeta.check_table({})


def test_qwen4_table_files():
    """The n-gram tables among a repository's files, by the names in use, and which one a setting names."""
    ple = [f"ple-Qwen4-35B-A3B-{t}.gguf" for t in ("BF16", "IQ4_NL", "Q8_0")]
    models = ["no-ple-Qwen4-35B-A3B-IQ4_XS.gguf", "Qwen4-35B-A3B-IQ4_XS-engram_Q8.gguf", "Simple-Q4_K_M.gguf"]
    for n in (*ple, "Qwen4-35B-A3B-PLE-Q8_0.gguf", "Qwen4-35B-A3B-ngram-IQ4_NL.gguf", "ngram/n-gram-Q8_0.gguf"):
        assert gguf_names.is_table_file(n), n
    assert not any(gguf_names.is_table_file(n) for n in models)
    assert set(gguf_names.model_files(ple + models)) == set(models)
    assert gguf_names.pick_table(ple + models, "q8_0") == ple[2]
    assert gguf_names.pick_table(ple[:1], None) == ple[0]
    with pytest.raises(ValueError, match="name one: BF16, IQ4_NL, Q8_0"):
        gguf_names.pick_table(ple, None)
    split = [f"{q}/m-{q}-0000{i}-of-00002.gguf" for q in ("UD-Q4_K_XL", "UD-Q6_K") for i in (1, 2)]
    assert gguf_names.pick_table(split, "UD-Q6_K") == split[3]
    assert gguf_names.pick_table(models[1:2], None) == models[1]  # (a model in one file: check_table looks inside)
    with pytest.raises(gguf_names.NotThere, match="BF16"):
        gguf_names.pick_table(ple, "Q5_1")


def test_qwen4_tokenizer_json():
    from tokenizers import Tokenizer as RustTokenizer

    tj = gguf_tokenizer.tokenizer_json(QWEN4_KV)
    assert tj["model"]["vocab"] == {"a": 0, "b": 1, "ab": 2} and tj["model"]["merges"] == [["a", "b"]]
    assert [(t["id"], t["content"], t["special"]) for t in tj["added_tokens"]] == [
        (3, "<|endoftext|>", True), (4, "<|im_end|>", True), (5, "<think>", False)]  # (no [PAD6])
    tok = RustTokenizer.from_str(json.dumps(tj))
    assert tok.encode("ab<think>", add_special_tokens=False).ids == [2, 5]
    with pytest.raises(ValueError, match="not a vocabulary the server knows"):
        gguf_tokenizer.tokenizer_json(dict(QWEN4_KV, **{"tokenizer.ggml.pre": "llama-bpe"}))


def test_qwen4_gguf_model_dir(tmp_path, monkeypatch):
    import launch
    from tokenizer import Tokenizer

    hub = tmp_path / "hub"
    commit = "d" * 40
    snap = hub / "models--org--q4-GGUF" / "snapshots" / commit
    (snap / "Q4").mkdir(parents=True)
    (snap / "MTP").mkdir()
    write_gguf(snap / "Q4" / "q4-Q4-00001-of-00002.gguf", QWEN4_KV, QWEN4_TENSORS)
    write_gguf(snap / "Q4" / "q4-Q4-00002-of-00002.gguf", {"split.count": 2, "split.no": 1},
               {"per_layer_token_embd.weight": (20, (160003584, 128))})
    write_gguf(snap / "MTP" / "mtp-q4-Q8_0.gguf", {}, {})
    (hub / "models--org--q4-GGUF" / "refs").mkdir()
    (hub / "models--org--q4-GGUF" / "refs" / "main").write_text(commit)
    monkeypatch.setattr(paths, "HF_HUB", hub)
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    monkeypatch.setattr(gguf_tokenizer, "vocabulary_problem", lambda kv: None)  # (a toy vocabulary: test_vocabulary_problem)
    w = "org/q4-GGUF:Q4"
    gg = snap / "Q4" / "q4-Q4-00001-of-00002.gguf"
    assert paths.gguf_path(w) == gg and paths.model_type(w) == "qwen4_moe" and launch.family(w) == "qwen4_moe"
    assert paths.model_type("gdnfp4") == "qwen3_5" and launch.family("org/other:Q4") == "qwen3_5"
    d = paths.engine_target(w)
    assert d.parent == tmp_path / "qjet" / "gguf" and paths.engine_target(w) == d  # (made once)
    assert json.loads((d / "config.json").read_text())["model_type"] == "qwen4_moe"
    assert json.loads((d / "generation_config.json").read_text())["eos_token_id"] == [4, 3]
    assert (d / "preprocessor_config.json").is_file() and (d / "video_preprocessor_config.json").is_file()
    assert launch.gguf_check(w) is None and launch.template_of(w) == gg and launch.model_of(w).defaults["engine.max_seqs"] == 4
    tok = Tokenizer(d, template=gg)
    assert tok.render([{"role": "user", "content": "ab"}]) == "ab|<|im_end|>" and tok.encode("ab") == [2]
    assert paths.qwen4_drafts(gg).split(",")[0] == str(snap / "MTP" / "mtp-q4-Q8_0.gguf")
    # (the server loads the drafter QWEN4_SPEC names alone; unset: DFlash 2, here not downloaded, so the MTP GGUF)
    mtp = str(snap / "MTP" / "mtp-q4-Q8_0.gguf")
    assert paths.qwen4_drafts(gg, "dflash") is None and paths.qwen4_drafts(gg, "mtp") == mtp
    assert paths.qwen4_spec_drafts(gg, "") == mtp and paths.qwen4_spec_drafts(gg, "mtp:2") == mtp
    assert paths.qwen4_spec_drafts(gg, "none") is None and paths.qwen4_spec_drafts(gg, "dflash:7") is None
    own = snap / "Q4" / "q4-Q4-00002-of-00002.gguf"
    assert paths.qwen4_table(gg) == own
    own.unlink()
    assert "n-gram table" in launch.gguf_check(w)
    # another table (model.ple_table): a repository of tables, a file, or none of them
    tables = hub / "models--org--tables" / "snapshots" / commit
    tables.mkdir(parents=True)
    (hub / "models--org--tables" / "refs").mkdir()
    (hub / "models--org--tables" / "refs" / "main").write_text(commit)
    monkeypatch.setenv("QWEN4_PLE_TABLE", "org/tables:Q8_0")
    assert "not downloaded" in launch.gguf_check(w)
    for name, t in (("Q8_0", 8), ("Q4_K", 12)):
        write_gguf(tables / f"q4-PLE-{name}.gguf", {}, {"per_layer_token_embd.weight": (t, (160003584, 128))})
    q8 = tables / "q4-PLE-Q8_0.gguf"
    assert paths.qwen4_table(gg) == q8 and launch.gguf_check(w) is None
    env = {}
    launch.model_of(w).engine_files(w, d, gg, "none", env)
    assert env == {"QWEN4_PLE_TABLE": str(q8)}
    monkeypatch.setenv("QWEN4_PLE_TABLE", str(q8))
    assert paths.qwen4_table(gg) == q8 and launch.gguf_check(w) is None
    monkeypatch.setenv("QWEN4_PLE_TABLE", "org/tables:Q4_K")
    assert "Q4_K" in launch.gguf_check(w)
    monkeypatch.setenv("QWEN4_PLE_TABLE", "org/tables")
    assert "name one" in launch.gguf_check(w)
    monkeypatch.setenv("QWEN4_PLE_TABLE", "nonsense")
    assert "nonsense" in launch.gguf_check(w)
    # (deleting one table leaves the other)
    gone = downloads.removal("org/tables:Q8_0")
    assert "q4-PLE-Q8_0.gguf" in str(gone) and "Q4_K" not in str(gone)


def test_qwen4_mtp_pinned(tmp_path, monkeypatch):
    """A GGUF of unsloth's Qwen4-35B-A3B repository takes the pinned, updated MTP GGUF (checkpoints.QWEN4_MTP) when it is
    downloaded, whichever commit the model files are at; before that the MTP GGUF next to the model, as for others."""
    hub = tmp_path / "hub"
    repo = hub / f"models--{checkpoints.QWEN4[0].replace('/', '--')}" / "snapshots"
    model = repo / checkpoints.QWEN4[1] / checkpoints.QWEN4[2]
    old = repo / checkpoints.QWEN4[1] / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
    for f in (model, old):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"GGUF")
    monkeypatch.setattr(paths, "HF_HUB", hub)
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    assert checkpoints.QWEN4_MTP[0] == checkpoints.QWEN4[0] and checkpoints.QWEN4_MTP[1] != checkpoints.QWEN4[1]
    assert paths.qwen4_drafts(model, "mtp") == str(old)
    new = repo / checkpoints.QWEN4_MTP[1] / checkpoints.QWEN4_MTP[2]
    new.parent.mkdir(parents=True)
    new.write_bytes(b"GGUF")
    assert paths.qwen4_drafts(model, "mtp") == str(new) == paths.qwen4_spec_drafts(model, "mtp:3")
    other = hub / "models--org--q4-GGUF" / "snapshots" / ("e" * 40)  # (another repository: its own MTP GGUF)
    (other / "MTP").mkdir(parents=True)
    (other / "MTP" / "mtp-q4-Q8_0.gguf").write_bytes(b"GGUF")
    assert paths.qwen4_drafts(other / "q4-Q4.gguf", "mtp") == str(other / "MTP" / "mtp-q4-Q8_0.gguf")


def test_qwen4_builtin_mtp(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "HF_HUB", tmp_path / "hub")
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    gg = tmp_path / "weights" / "q4.gguf"
    gg.parent.mkdir()
    write_gguf(gg, QWEN4_KV, QWEN4_TENSORS)
    assert paths.qwen4_spec_drafts(gg, "mtp:2") is None
    write_gguf(gg, QWEN4_KV, {**QWEN4_TENSORS, "blk.40.nextn.eh_proj.weight": (8, (2048, 4096))})
    assert paths.qwen4_spec_drafts(gg, "mtp:2") == str(gg)
    for mode in ("none", "", "dflash:7"):
        assert paths.qwen4_spec_drafts(gg, mode) is None
    standalone = gg.parent / "mtp-q4-Q8_0.gguf"
    write_gguf(standalone, {}, {})
    assert paths.qwen4_spec_drafts(gg, "mtp:2") == str(standalone)


def test_qwen4_release(tmp_path, monkeypatch):
    """RadixArk's safetensors release: the shards it needs, its model directory, the tested GGUF's n-gram table."""
    import launch

    hub = tmp_path / "hub"
    repo, commit = checkpoints.QWEN4_NVFP4
    snap = hub / f"models--{repo.replace('/', '--')}" / "snapshots" / commit
    (snap / "tokenizer-compat").mkdir(parents=True)
    monkeypatch.setattr(paths, "HF_HUB", hub)
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    monkeypatch.delenv("QWEN4_PLE_TABLE", raising=False)
    lm = "model.language_model."
    weight_map = {lm + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "table.safetensors",
                  lm + "layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": "a.safetensors",
                  lm + "embed_tokens.weight": "a.safetensors",
                  lm + "layers.0.mlp.experts.0.gate_proj.weight_scale_2": "b.safetensors"}
    (snap / releases.INDEX).write_text(json.dumps({"weight_map": weight_map}))
    (snap / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": {}, "quantization_config": {}}))
    (snap / "generation_config.json").write_text(json.dumps({"eos_token_id": [248046, 248044]}))
    added = [{"id": i, "content": c, "special": True} for i, c in ((1, "<|im_end|>"), (2, "<think>"), (3, "</tool_call>"))]
    compat = snap / "tokenizer-compat"
    (compat / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": {"a": 0}}, "added_tokens": added}))
    (compat / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
    (compat / "chat_template.jinja").write_text("{{ messages }}")
    w = "qwen4-nvfp4"
    assert releases.qwen4_shards(weight_map) == ["a.safetensors", "b.safetensors"] and releases.qwen4_problem(weight_map) is None
    assert "NVFP4" in releases.qwen4_problem({lm + "layers.0.mlp.experts.gate_up_proj": "a.safetensors"})
    assert paths.model_type(w) == launch.family(w) == "qwen4_moe" and not downloads.is_downloaded(w)
    with pytest.raises(FileNotFoundError, match="not downloaded completely"):
        paths.engine_target(w)
    for f in ("a", "b"):  # (not the shard of the table alone)
        (snap / f"{f}.safetensors").write_bytes(b"")
    assert downloads.is_downloaded(w)
    d = paths.engine_target(w)
    assert d == paths.engine_target(repo) and d.parent == tmp_path / "qjet" / "qwen4"  # (by its repository's name too)
    assert paths.model_type(repo) == "qwen4_moe" and paths.engine_source(w) == str(snap)
    assert json.loads((d / "tokenizer_config.json").read_text())["chat_template"] == "{{ messages }}"
    assert [t["special"] for t in json.loads((d / "tokenizer.json").read_text())["added_tokens"]] == [True, False, False]
    # the drafters: DFlash 2, the release's own MTP block without it or when asked for
    assert paths.qwen4_spec_drafts(snap, "mtp:3") == paths.qwen4_spec_drafts(snap, "") == str(snap)
    dflash = hub / f"models--{checkpoints.QWEN4_DFLASH2[0].replace('/', '--')}" / "snapshots" / checkpoints.QWEN4_DFLASH2[1]
    dflash.mkdir(parents=True)
    assert paths.qwen4_spec_drafts(snap, "") == str(dflash)
    # the n-gram table of the tested GGUF, whose model file is not needed, or model.ple_table's
    model, env = launch.model_of(w), {}
    with pytest.raises(FileNotFoundError, match="not downloaded"):
        model.engine_files(w, d, None, "none", env)
    table = hub / f"models--{checkpoints.QWEN4[0].replace('/', '--')}" / "snapshots" / checkpoints.QWEN4[1] / checkpoints.QWEN4[2].replace("00001-of", "00002-of")
    table.parent.mkdir(parents=True)
    table.write_bytes(b"")
    assert model.engine_files(w, d, None, "none", env) == (str(snap), None) and env == {"QWEN4_PLE_TABLE": str(table)}
    # (or of another version of it, when the tested one was deleted: the one in use before any other)
    moved = []
    for commit in ("1" * 40, "2" * 40):
        moved.append(table.parents[2] / commit / table.relative_to(table.parents[1]))
        moved[-1].parent.mkdir(parents=True)
        moved[-1].write_bytes(b"")
    assert paths.release_table() == table
    table.unlink()
    assert paths.release_table() == moved[0]
    ref = paths.version_ref(checkpoints.QWEN4[0], "UD-Q4_K_XL")
    ref.parent.mkdir(parents=True)
    ref.write_text("2" * 40)
    model.engine_files(w, d, None, "none", env)
    assert env == {"QWEN4_PLE_TABLE": str(moved[1])}
    other = tmp_path / "t.gguf"
    other.write_bytes(b"")
    monkeypatch.setenv("QWEN4_PLE_TABLE", str(other))
    model.engine_files(w, d, None, "none", env)
    assert env == {"QWEN4_PLE_TABLE": str(other)}
    # a fine-tune in the same format is listed; the release has its own name
    tune = hub / "models--org--tune" / "snapshots" / ("f" * 40)
    tune.mkdir(parents=True)
    for f in (releases.INDEX, "config.json"):
        (tune / f).write_text((snap / f).read_text())
    assert list(downloads.downloaded_repos()) == ["org/tune@" + "f" * 40]


def test_gguf_path(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    commit = "c" * 40
    snap = hub / "models--org--m-GGUF" / "snapshots" / commit
    snap.mkdir(parents=True)
    write_gguf(snap / "m-Q8_0.gguf", KV, {})
    (hub / "models--org--m-GGUF" / "refs").mkdir()
    (hub / "models--org--m-GGUF" / "refs" / "main").write_text(commit)
    monkeypatch.setattr(paths, "HF_HUB", hub)
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "none")
    assert paths.gguf_path("org/m-GGUF:Q8_0") == snap / "m-Q8_0.gguf"
    assert paths.gguf_path(f"org/m-GGUF@{commit}:q8_0") == snap / "m-Q8_0.gguf"
    assert paths.gguf_path("org/m-GGUF") == snap / "m-Q8_0.gguf"  # (the only model file)
    with pytest.raises(FileNotFoundError, match="not downloaded.*--weights org/m-GGUF:Q6_K"):
        paths.gguf_path("org/m-GGUF:Q6_K")
    with pytest.raises(FileNotFoundError):
        paths.gguf_path("org/other:Q8_0")
    assert paths.gguf_path(str(snap / "m-Q8_0.gguf")) == snap / "m-Q8_0.gguf"
    assert paths.gguf_path("gdnfp4") is None
    assert {k: v for k, v in downloads.downloaded_repos().items()} == {"org/m-GGUF:Q8_0": snap / "m-Q8_0.gguf"}


def basalt_metadata(table=20):
    kv = {**QWEN4_KV, "qwen4exp.block_count": 40}
    del kv["tokenizer.chat_template"]
    model = {"gguf_kv": kv, "checkpoint": {"experts": {"format": "nvfp4"}},
             "tensors": {"token_embd.weight": {"type_id": 8, "shape": [2048, 248320], "offset": 0, "bytes": 540344320},
                         ggufmeta.QWEN4_TABLE: {"type_id": table, "shape": [128, 160003584], "offset": 540344320,
                                              "bytes": 11520258048 if table == 20 else 21760487424}},
             "head_i8": {}, "dense_i8": {}, "hc_fp8": {}}
    sections = dict.fromkeys(("dense", "dense.index", "dense_i8", "head_i8", "hc_fp8", "experts.layout"), (0, 1))
    sections.update(gguf=(0, 22300831744), experts=(0, 40 * 256 * 1769488))
    return sections, model


def test_basalt_range_reader():
    sections, model = basalt_metadata(8)
    meta = json.dumps(model).encode()
    directory = bytearray()
    start = 65536
    for name, (_, size) in {**sections, "meta": (0, len(meta))}.items():
        directory.extend(struct.pack("<64sQQ48x", name.encode(), start, size))
        start += size
    header = struct.pack("<8sIIQ40x", b"BASALTMF", 2, len(sections) + 1, start)
    ranges = {(0, 65536): (header + directory).ljust(65536, b"\0"), (start - len(meta), len(meta)): meta}
    pack = basalt.read(lambda off, n: ranges.pop((off, n)), start)
    assert not ranges
    assert basalt.header(*pack)[1][ggufmeta.QWEN4_TABLE][0] == 8
    with pytest.raises(ValueError, match="truncated"):
        basalt.read(lambda off, n: b"", start)


@pytest.mark.parametrize("kind", ["STQ", "EXL3", "MXFP8"])
def test_basalt_unsupported(kind):
    sections, model = basalt_metadata()
    model["checkpoint"]["experts"]["format"] = kind.lower()
    assert kind in basalt.problem(sections, model)


def test_basalt_stq_pack():
    """The published STQ packs name their checkpoint's experts nvfp4; only the table "stq" tells them apart."""
    sections, model = basalt_metadata()
    model["stq"] = {"avg_bpw": 3.0}
    sections["experts"] = (0, 12236881920)
    assert basalt.problem(sections, model) == "unsupported Basalt expert type: STQ"


def test_basalt_pool_and_template():
    sections, model = basalt_metadata()
    for name in ("dense_i8", "head_i8", "hc_fp8"):
        del sections[name], model[name]
    model["tensors"]["output.weight"] = model["tensors"]["token_embd.weight"]
    model["tensors"]["blk.0.attn_qkv.weight"] = {"type_id": 14, "shape": [2048, 8192], "bytes": 13762560,
                                                "offset": 12060602368}
    model["gguf_kv"]["tokenizer.chat_template"] = "embedded"
    assert basalt.header(sections, model)[0]["tokenizer.chat_template"] == "embedded"
    del model["tensors"]["output.weight"]
    assert "output.weight" in basalt.problem(sections, model)


def test_basalt_bad_range_and_missing_section():
    sections, model = basalt_metadata()
    model["tensors"]["token_embd.weight"]["offset"] = -1
    assert "tensor range" in basalt.problem(sections, model)
    del sections["hc_fp8"]
    assert "hc_fp8" in basalt.problem(sections, model)


def test_basalt_tools_and_media(tmp_path):
    from tokenizer import Tokenizer

    kv, _ = basalt.header(*basalt_metadata())
    (tmp_path / "tokenizer.json").write_text(json.dumps(gguf_tokenizer.tokenizer_json(QWEN4_KV)), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": kv["tokenizer.chat_template"]}),
                                                    encoding="utf-8")
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Inspect this"}]}
    tool = {"type": "function", "function": {"name": "inspect_file", "parameters": {"type": "object"}}}
    text = Tokenizer(tmp_path).render([user], tools=[tool], enable_thinking=False)
    assert "inspect_file" in text and "<|image_pad|>" in text and "Inspect this" in text
    assert text.endswith("<|im_start|>assistant\n<think></think>")


def test_tokenizer_takes_the_gguf_template(tmp_path):
    from tokenizer import Tokenizer

    try:
        own = paths.engine_target("gdnfp4")
    except FileNotFoundError as e:
        pytest.skip(str(e))
    f = tmp_path / "m.gguf"
    write_gguf(f, KV, {})
    tok = Tokenizer(own, template=f)
    assert tok.template_path == f and tok.template_note is None
    assert tok.render([{"role": "user", "content": "hi"}]) == "hi|<|im_end|>"
    kv = {k: v for k, v in KV.items() if k != "tokenizer.chat_template"}
    write_gguf(f, kv, {})
    f.touch()
    tok = Tokenizer(own, template=f)  # (no template in the GGUF: the directory's, with a note)
    assert "no chat template" in tok.template_note
    assert tok.render([{"role": "user", "content": "hi"}]) == Tokenizer(own).render([{"role": "user", "content": "hi"}])


def test_the_tested_gguf():
    # The pinned UD-Q4_K_XL: the server takes it alone, with unsloth's template (it merges system messages).
    import launch
    from tokenizer import Tokenizer, fingerprint

    try:
        gg = paths.gguf_path(checkpoints.GGUF_TESTED)
        own = launch.model_dir(checkpoints.GGUF_TESTED)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    assert gg.name == "Qwen3.8-27B-UD-Q4_K_XL.gguf" and json.loads((own / "config.json").read_text())["gguf"] == str(gg)
    assert launch.gguf_check(checkpoints.GGUF_TESTED) is None and launch.template_of(checkpoints.GGUF_TESTED) == gg
    assert json.loads((own / "generation_config.json").read_text())["eos_token_id"] == [248046, 248044]
    tok = Tokenizer(own, template=gg)
    msgs = [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "c"}]
    assert "a\nb" in tok.render(msgs)
    try:  # (the same tokenizer as the original checkpoint's)
        assert fingerprint(own) == fingerprint(paths.engine_target("gdnfp4"))
    except FileNotFoundError:
        pass
