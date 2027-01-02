"""DFlash 2 drafters by name (model.draft_model): what the engines take, from config.json and the headers
(qjet/drafters.py), and how the settings, the models and the download find them."""

import json
import pathlib
import struct
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "frontend"), str(ROOT), str(ROOT / "scripts")]
import config  # noqa: E402
import launch  # noqa: E402
import models  # noqa: E402
from qjet import checkpoints, drafters, paths  # noqa: E402

DIMS = {m.family: m.facts["drafter"] for m in models.ALL}


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    for k in ("QJET_DRAFT_MODEL", "SPEC", "QWEN4_SPEC", "WEIGHTS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(paths, "HF_HUB", tmp_path / "hub")
    monkeypatch.setattr(paths, "LOCAL_COPIES", tmp_path / "copies")


def drafter(family, flash=(), **top):
    """(config, tensors) of a drafter of the model's shape, with other values in config.json (flash: in dflash_config)."""
    d = DIMS[family]
    c = {"architectures": ["DFlash2DraftModel"], "hidden_size": d["hidden"], "vocab_size": d["vocab"], "num_hidden_layers": d["layers"],
         "num_attention_heads": d["heads"], "num_key_value_heads": d["kv_heads"], "head_dim": d["head_dim"], "intermediate_size": d["inter"],
         "sliding_window": d["window"], "is_causal": d["causal"], "rms_norm_eps": d["eps"],
         "rope_parameters": {"rope_theta": d["theta"], "rope_type": "default"}, "hidden_act": "silu",
         "dflash_config": {"block_size": d["block"], "mask_token_id": d["mask"], "target_layer_ids": d["taps"], "conv_kernel_size": 2,
                           "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16, **dict(flash)}, **top}
    if family == "nemochonk":
        c["dflash_config"].setdefault("tap_mode", "readout")
    return c, {k: ("BF16", v) for k, v in drafters.shapes(d).items()}


def write(folder, c, tensors):
    """The drafter's files with empty contents: the checks read the headers."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(c))
    h = json.dumps({k: {"dtype": t, "shape": s, "data_offsets": [0, 0]} for k, (t, s) in tensors.items()}).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h)
    return folder


def why(family, c, tensors):
    return drafters.check(c, tensors, DIMS[family])[0]


@pytest.mark.parametrize("family", DIMS)
def test_the_shape_the_engine_has(family):
    c, t = drafter(family)
    assert drafters.check(c, t, DIMS[family]) == (None, [])
    other = next(f for f in DIMS if f != family)
    assert "another model" in why(other, c, t)
    for k in t:  # (every tensor counts)
        assert k in why(family, c, {n: v for n, v in t.items() if n != k})
    assert "F16" in why(family, c, t | {"fc.weight": ("F16", t["fc.weight"][1])})


@pytest.mark.parametrize("family, flash, top, word", [
    ("nemochonk", {"tap_mode": "block_readout"}, {}, "features read another way"),
    ("nemochonk", {}, {"no_rope_layers": [4]}, "rotary"),
    ("nemochonk", {}, {"num_attention_heads": 24}, "heads 24 (needs 16)"),
    ("nemochonk", {"mask_token_id": 500}, {}, "mask token 500"),
    ("nemochonk", {}, {"is_causal": False}, "causal"),
    ("nemochonk", {"block_size": 8}, {}, "blocks of 8 (needs 16 or more)"),
    ("qwen3_5", {"block_size": 16}, {}, "blocks of 16 (needs 8)"),
    ("qwen3_5", {"target_hidden_reduction": "next_layer_mix"}, {}, "features read another way"),
    ("qwen3_5", {"target_layer_ids": [1, 16, 31, 46, 61]}, {}, "features of the layers"),
    ("qwen3_5", {"selector_top_k": 8}, {}, "top-k"),
    ("qwen3_5", {}, {"rms_norm_eps": 1e-5}, "epsilon"),
    ("muse_glimmer", {"output_multiplier": 0.196}, {}, "output scores"),
    ("muse_glimmer", {"final_logit_softcapping": 20.0}, {}, "output scores"),
    ("muse_glimmer", {}, {"rope_parameters": {"rope_theta": 1e4}}, "theta"),
    ("qwen4_moe", {}, {"vocab_size": 143499}, "vocabulary"),
    ("qwen3_5", {"selected_prefix_code_bridge": {}}, {}, "DSpine"),
    ("qwen3_5", {}, {"speculators_model_type": "dflash2"}, "speculators"),
    ("qwen3_5", {}, {"architectures": ["Qwen3ForCausalLM"]}, "not a DFlash 2"),
])
def test_refused(family, flash, top, word):
    assert word in why(family, *drafter(family, flash, **top))


def test_taken_with_notes():
    c, t = drafter("qwen4_moe", {"block_size": 16, "selector_top_k": 32, "feature_tap_mode": "attn_mix"})
    assert drafters.check(c, t, DIMS["qwen4_moe"]) == (None, ["trained with blocks of 16: the first 8 are used"])
    c, t = drafter("nemochonk", {"tap_mode": None, "flavor": "x"})
    no, notes = drafters.check(c, t, DIMS["nemochonk"])
    assert no is None and "does not say how the features are read" in notes[0] and "flavor" in notes[1]
    c, t = drafter("qwen3_5")  # (values beside dflash_config, a copy of the head)
    c.update(block_size=c["dflash_config"].pop("block_size"), rope_theta=c.pop("rope_parameters")["rope_theta"])
    assert why("qwen3_5", c, t | {"lm_head.weight": ("BF16", [1, 1])}) is None
    assert "does not know (mask_embedding" in why("qwen3_5", c, t | {"mask_embedding": ("BF16", [5120])})


def test_nvfp4_layers():
    def pack(t, names):
        t = dict(t)
        for n in names:
            rows, cols = t[n][1]
            t.update({n: ("U8", [rows, cols // 2]), n + "_scale": ("F8_E4M3", [rows, cols // 16]), n + "_scale_2": ("F32", []),
                      n.replace(".weight", ".input_scale"): ("F32", [])})
        return t
    mlp = [f"layers.{i}.mlp.{k}_proj.weight" for i in range(5) for k in ("gate", "up", "down")]
    c, t = drafter("qwen3_5")
    assert why("qwen3_5", c, pack(t, mlp)) is None
    assert "different formats" in why("qwen3_5", c, pack(t, [mlp[0]]))
    assert "another layout" in why("qwen3_5", c, {k: v for k, v in pack(t, mlp).items() if not k.endswith("_scale_2")})
    c4, t4 = drafter("qwen4_moe")
    assert "BF16 ones" in why("qwen4_moe", c4, pack(t4, mlp))
    packed = {k.replace(".weight", ".weight_packed"): v for k, v in t.items()}
    assert "quantized with compressed-tensors" in why("qwen3_5", {**c, "quantization_config": {"quant_method": "compressed-tensors"}}, packed)


def test_the_files_of_a_repository():
    assert drafters.files(["README.md", "config.json", "model.safetensors", "x/model.safetensors"]) == ["config.json", "model.safetensors"]
    index = json.dumps({"weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors"}})
    names = ["config.json", drafters.INDEX, "m-1.safetensors", "m-2.safetensors", "old.safetensors"]
    assert drafters.files(names, lambda: index) == names[:4]
    for bad, word in ((["a.gguf"], "GGUF"), (["model.safetensors"], "no config.json"), (["config.json"], "no model.safetensors"),
                      (["config.json", drafters.INDEX, "m-1.safetensors"], "m-2.safetensors")):
        with pytest.raises(ValueError, match=word):
            drafters.files(bad, lambda: index)


@pytest.mark.parametrize("family", DIMS)
def test_engine_files(family, monkeypatch, tmp_path):
    # The drafter of model.draft_model instead of the model's own, a folder or a downloaded repository.
    m = models.of(family)
    monkeypatch.setattr(paths, "engine_source", lambda w: "model")
    monkeypatch.setattr(paths, "table_path", lambda v: "table")
    files = lambda spec: m.engine_files("w", tmp_path, "m.gguf", spec, {})[1]  # noqa: E731
    own = write(tmp_path / "own", *drafter(family))
    monkeypatch.setenv("QJET_DRAFT_MODEL", str(own))
    assert files("dflash2") == str(own) and files("none") is None and m.has_draft("dflash2", "w")
    assert m.start_spec(lambda pin: False) == "dflash2"
    snap = write(tmp_path / f"hub/models--org--d/snapshots/{'a' * 40}", *drafter(family))
    monkeypatch.setenv("QJET_DRAFT_MODEL", f"org/d@{'a' * 40}")
    assert files("dflash2") == str(snap)
    monkeypatch.setenv("QJET_DRAFT_MODEL", "org/d")
    with pytest.raises(FileNotFoundError, match="org/d is not downloaded"):
        files("dflash2")
    assert not m.has_draft("dflash2", "w")
    (snap.parents[1] / "refs").mkdir()
    (snap.parents[1] / "refs/main").write_text("a" * 40)
    assert files("dflash2") == str(snap)
    monkeypatch.setenv("QJET_DRAFT_MODEL", str(write(tmp_path / "bad", *drafter(family, {"mask_token_id": 1}))))
    with pytest.raises(ValueError, match="model.draft_model: .*bad: .*mask token 1"):
        files("dflash2")
    monkeypatch.setenv("QJET_DRAFT_MODEL", "nonsense")
    with pytest.raises(ValueError, match="ORG/NAME"):
        files("dflash2")


def test_other_specs_keep_their_drafter(monkeypatch, tmp_path):
    monkeypatch.setenv("QJET_DRAFT_MODEL", str(write(tmp_path / "own", *drafter("qwen3_5"))))
    dspine = tmp_path / "hub/models--tencent--Qwen3.8-27B-DSpine-b16/snapshots" / checkpoints.DSPINE[1]
    dspine.mkdir(parents=True)
    assert models.of("qwen3_5").engine_files("w", tmp_path, None, "dspine", {})[1] == str(dspine)
    nemo = models.of("nemochonk")
    monkeypatch.setattr(paths, "engine_source", lambda w: "model")
    assert nemo.engine_files("w", tmp_path, None, "mtp", {}) == ("model", "mtp") and nemo.has_draft("mtp", "w")
    monkeypatch.setenv("QWEN4_SPEC", "mtp:3")
    assert not models.of("qwen4_moe").own_draft()


def test_the_tested_drafter_without_a_revision():
    assert paths.name_parts("tlwu/NemoChonk-Nano-95B-A7B-DFlash2", "draft") == (*checkpoints.NEMOCHONK_DFLASH2, None)
    assert paths.name_parts("tlwu/NemoChonk-Nano-95B-A7B-DFlash2@main", "draft")[1] == "main"
    assert paths.name_parts("org/d", "draft") == ("org/d", None, None) and paths.name_parts("/hf/d", "draft") is None


def test_settings(tmp_path):
    def resolved(text, **env):
        (tmp_path / "qjet.toml").write_text(text)
        return config.Config(environ=env, path=tmp_path / "qjet.toml").resolve()
    r = resolved("", WEIGHTS="nemochonk", QJET_DRAFT_MODEL="org/d")
    assert r["model.spec"] == "dflash2" and r.sources["model.spec"] == "default" and not any("draft_model" in n for n in r.notes)
    r = resolved("", WEIGHTS="nemochonk", QJET_DRAFT_MODEL="org/d", SPEC="mtp")
    assert r["model.spec"] == "mtp" and any("not used, the speculative decoding is mtp" in n for n in r.notes)
    r = resolved("", WEIGHTS="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", QJET_DRAFT_MODEL="org/d", QWEN4_SPEC="mtp:3")
    assert any("the drafter is mtp:3" in n for n in r.notes)


def test_start_settings(monkeypatch):
    monkeypatch.setattr(launch, "family", lambda w: "nemochonk")
    monkeypatch.setenv("WEIGHTS", "nemochonk")
    for here, spec in ((False, "mtp"), (True, "dflash2")):  # (the MTP block until the drafter is downloaded, with a note)
        monkeypatch.setattr(launch, "downloaded", lambda pin: here)
        assert launch.env_settings()["spec"] == launch.default_spec_of("nemochonk") == spec
        assert bool(models.of("nemochonk").spec_note(spec)) == (not here)
    monkeypatch.setattr(launch, "downloaded", lambda pin: False)
    monkeypatch.setenv("QJET_DRAFT_MODEL", "org/d")
    assert launch.env_settings()["spec"] == launch.default_spec_of("nemochonk") == "dflash2"


@pytest.fixture
def hub(monkeypatch):
    """download_weights.py on a Hub of these repositories: hub({repo: (config, tensors, other files)}) -> main(args)."""
    import download_weights as dw

    def make(repos):
        content = {}
        for repo, (c, t, more) in repos.items():
            h = json.dumps({k: {"dtype": d, "shape": s, "data_offsets": [0, 0]} for k, (d, s) in t.items()}).encode()
            content[repo] = {"config.json": json.dumps(c).encode(), "model.safetensors": struct.pack("<Q", len(h)) + h, **{n: b"x" for n in more}}

        def get(url, headers=None):
            repo, _, name = url.removeprefix(dw.HF + "/").partition("/resolve/")
            data = content[repo][name.partition("/")[2]]
            if r := (headers or {}).get("Range"):
                a, b = r.removeprefix("bytes=").split("-")
                data = data[int(a):int(b) + 1]
            return data
        monkeypatch.setattr(dw, "get", get)
        monkeypatch.setattr(dw, "commit_of", lambda repo, rev: rev if len(rev) == 40 else "c" * 40)
        monkeypatch.setattr(dw, "files_of", lambda repo, rev: [(n, len(b), None) for n, b in content[repo].items()])

        def main(*args):
            monkeypatch.setattr(sys, "argv", ["download_weights.py", *args])
            dw.main()
        return main
    return make


def test_download(hub, monkeypatch, capsys):
    good, bad = drafter("nemochonk"), drafter("nemochonk", {"tap_mode": "block_readout"})
    release = ({}, {}, ())
    main = hub({checkpoints.NEMOCHONK[0]: release, checkpoints.NEMOCHONK_DFLASH2[0]: (*good, ()), "org/d": (*good, ("README.md", "optimizer.bin")), "org/bad": (*bad, ())})

    def planned():
        main("--weights", "nemochonk", "--dry-run")
        return [x for x in capsys.readouterr().out.splitlines() if "would download" in x and "mistralai" not in x]
    assert len(planned()) == 1  # (the default)
    monkeypatch.setenv("SPEC", "none")
    assert planned() == []
    monkeypatch.setenv("SPEC", "dflash2")
    assert len(planned()) == 1
    monkeypatch.setenv("QJET_DRAFT_MODEL", "org/d")
    assert planned() == ["org/d@ccccccc: would download config.json, model.safetensors"]
    monkeypatch.delenv("SPEC")  # (naming one asks for it)
    assert len(planned()) == 1
    monkeypatch.setenv("SPEC", "mtp")
    assert planned() == []
    monkeypatch.setenv("SPEC", "dflash2")
    monkeypatch.setenv("QJET_DRAFT_MODEL", "org/bad")
    with pytest.raises(SystemExit, match="model.draft_model: org/bad@ccccccc: .*features read another way"):
        planned()


def test_check_draft(hub, capsys, tmp_path):
    good = drafter("nemochonk")
    main = hub({checkpoints.NEMOCHONK_DFLASH2[0]: (*good, ()), "org/d": (*good, ())})

    def check(name, family="nemochonk"):
        main("--check-draft", name, "--family", family, "--json")
        return json.loads(capsys.readouterr().out)
    c = check("org/d")
    assert c["event"] == "extra" and c["ok"] and c["download"] == c["bytes"] > 0 and not c["tested"]
    assert check(checkpoints.NEMOCHONK_DFLASH2[0])["tested"]
    assert "another model" in check("org/d", "qwen3_5")["why"]
    assert check(str(write(tmp_path / "here", *good)))["ok"] and check(str(tmp_path / "none"))["missing"]
    assert "ORG/NAME" in check("nonsense")["why"]


@pytest.mark.parametrize("family, pin", [("qwen3_5", checkpoints.DFLASH2), ("qwen4_moe", checkpoints.QWEN4_DFLASH2), ("muse_glimmer", checkpoints.GLIMMER_DFLASH2),
                                         ("nemochonk", checkpoints.NEMOCHONK_DFLASH2)])
def test_the_tested_drafters(family, pin, monkeypatch):
    # The dimensions of the models' files against the real drafters, where they are downloaded.
    monkeypatch.undo()
    try:
        folder = paths.snapshot(*pin)
    except FileNotFoundError:
        pytest.skip(f"{pin[0]} is not downloaded")
    assert drafters.check(*drafters.local(folder), DIMS[family]) == (None, [])
