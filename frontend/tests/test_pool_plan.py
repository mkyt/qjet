"""frontend/pool_plan.py: the plan of Qwen4-35B-A3B, whose KV pool takes the VRAM that the rest leaves, against what the
engine reported with the same settings (RTX 5090, 30.20 GiB free after the CUDA context)."""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "frontend"), str(ROOT)]

import catalog  # noqa: E402
import pc_ram  # noqa: E402
import pool_plan  # noqa: E402

GiB = 1 << 30
MODEL = next(m for m in catalog.models().values() if m["family"] == "qwen4_moe")
GGUF, RELEASE = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", "qwen4-nvfp4"


def planned(weights=GGUF, ctx=262144, seqs=4, vision="host", kv="fp8", spec="dflash2", total=40, available=None, free=30.2, **env):
    s = {"spec": spec, "weights": weights, "max_tokens": ctx, "max_seqs": seqs, "vision": vision, "vram_budget_gib": None, "kv_dtype": kv}
    return pool_plan.plan(MODEL, s, free * GiB, (total and total * GiB, available and available * GiB),
                          env={"STATE_HOST_CACHE": "4", "QJET_KV_RAM_GIB": "4", "QWEN4_IDX_DTYPE": "fp8", **env})


@pytest.mark.parametrize("settings, env, ctx, pool, pools", [
    ({}, {}, 223232, 223232, (23.52, 2.53, 0.51, 1.98)),
    ({"seqs": 16}, {}, 141312, 141312, (23.52, 1.60, 1.42, 2.00)),
    ({"ctx": 65536, "seqs": 1, "vision": "off"}, {}, 65536, 65536, (23.51, 0.74, 0.18, 1.58)),
    ({"vision": "fp8", "kv": "nvfp4"}, {"PREFILL_CHUNK": "2048"}, 262144, 262144, (23.93, 1.88, 0.51, 1.22)),
    ({}, {"QWEN4_SPEC": "mtp:5"}, 168960, 168960, (23.96, 2.10, 0.48, 1.97)),
    ({"spec": "none", "vision": "bf16"}, {}, 212992, 212992, (23.94, 2.41, 0.48, 1.71)),
    ({}, {"QWEN4_EXPERTS_RAM_GIB": "3"}, 262144, 262144, (20.59, 2.97, 0.51, 2.27)),
    ({"ctx": 1048576}, {"QWEN4_KV_RAM_GIB": "12", "QWEN4_EXPERTS_RAM_GIB": "3"}, 1048576, 1395584, (20.59, 4.89, 0.54, 2.28)),
    ({}, {"QWEN4_EXPERTS_LEND": "2"}, 262144, 393216, (23.52, 2.48, 0.51, 1.98)),
    ({"weights": RELEASE}, {}, 262144, 262144, (20.42, 2.97, 0.51, 1.98))])
def test_the_pools_are_the_engines(settings, env, ctx, pool, pools):
    p = planned(**settings, **env)
    assert p["max_tokens"] == pytest.approx(ctx, rel=0.012) and p["kv_tokens"] == pytest.approx(pool, rel=0.012)
    assert [p["pools"][k] / GiB for k in ("weights", "kv", "state", "activations")] == pytest.approx(pools, abs=0.09)
    assert p["device"] == pytest.approx(sum(p["vram"].values()), abs=8) and p["device"] <= p["budget"] and p["fits"]


def test_host_ram(monkeypatch):
    monkeypatch.setattr(pc_ram, "platform", lambda: "linux")
    ram = planned()["ram"]
    gib = {k: round(v / GiB, 2) for k, v in ram["parts"].items()}
    assert gib == {"n-gram table": 0.09, "vision tower": 0.89, "KV cache": 4, "prefix cache states": 4}
    assert ram["most"] == pytest.approx(sum(ram["parts"].values()), abs=8) and ram["short"] is None
    long = planned(ctx=1048576, QWEN4_KV_RAM_GIB="12", QWEN4_EXPERTS_RAM_GIB="3")["ram"]
    assert long["parts"]["KV cache"] == 16 * GiB and long["parts"]["experts"] == 3 * GiB
    assert planned(ctx=1048576, QWEN4_KV_RAM_GIB="12", QWEN4_EXPERTS_RAM_GIB="3", total=20)["ram"]["most"] == 18 * GiB  # (leaves the reserve)
    table = planned(QWEN4_PLE_IO="ram")["ram"]
    assert table["parts"]["n-gram table"] == pytest.approx(10.73 * GiB, abs=8)
    low = planned(QWEN4_PLE_IO="ram", total=12)
    assert low["ram"]["short"] == "total" and not low["fits"] and "12 GiB" in low["ram"]["why"]
    assert planned(QWEN4_PLE_IO="ram", available=8)["ram"]["short"] == "now"
    assert "KV cache" not in planned(STATE_HOST_CACHE="0")["ram"]["parts"]  # (no prefix cache: nothing to move)


def test_too_little_vram():
    assert "not enough VRAM" in planned(free=22)["error"]
    assert "not enough VRAM" in planned("unsloth/Qwen4-35B-A3B-GGUF:Q8_0")["error"]
    assert planned("unsloth/Qwen4-35B-A3B-GGUF:Q8_0", QWEN4_EXPERTS_RAM_GIB="14")["fits"]


def test_sizes_of_weights_the_file_does_not_list(monkeypatch):
    from qjet import ggufmeta

    n = 2048 * 1024
    parts = {"m-00001-of-00002.gguf": ({"general.architecture": "a", "a.block_count": 2, "a.nextn_predict_layers": 1},
                                       {"blk.0.x.weight": (0, (2048, 1024)), "blk.1.x.weight": (0, (2048, 1024)), "output.weight": (1, (2048, 1024))}),
             "m-00002-of-00002.gguf": ({}, {"per_layer_token_embd.weight": (0, (2048, 1024))})}
    monkeypatch.setattr(ggufmeta, "header", lambda path: parts[path.name])
    vram, table = pool_plan.weights_gib(MODEL, "someone/Other-GGUF:Q3", pathlib.Path("x/m-00001-of-00002.gguf"))
    assert vram == pytest.approx(0.25 + 6 * n / GiB, abs=1e-3) and table == pytest.approx(4 * n / GiB)  # (not the MTP block)
    assert pool_plan.weights_gib(MODEL, "someone/fine-tune") == (20.01, 10.73)
