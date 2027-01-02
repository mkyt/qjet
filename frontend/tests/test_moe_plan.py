"""frontend/moe_plan.py: the plan of a model whose experts are split between VRAM and host RAM, against what the engine
logged with the same settings (RTX 5090, 30.20 GiB free after the CUDA context), and where it is shown."""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "frontend"), str(ROOT)]

import catalog  # noqa: E402
import pc_ram  # noqa: E402
import moe_plan  # noqa: E402
import plan  # noqa: E402
import worker  # noqa: E402

GiB = 1 << 30
MODEL = catalog.models()["nemochonk"]
RELEASE, GGUF = "nemochonk", "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS"


def planned(weights=RELEASE, ctx=131072, seqs=8, total=39.2, available=None, free=30.2, spec="mtp", **env):
    s = {"spec": spec, "weights": weights, "max_tokens": ctx, "max_seqs": seqs, "vision": "disk", "vram_budget_gib": None}
    return moe_plan.plan(MODEL, s, free * GiB, (total and total * GiB, available and available * GiB),
                         env={"STATE_HOST_CACHE": "2", "QJET_KV_RAM_GIB": "4", **env})


@pytest.mark.parametrize("weights, ctx, seqs, env, vram, ram, tok_s", [
    (RELEASE, 131072, 8, {}, 21.57, 24.64, 314), (RELEASE, 262144, 8, {}, 20.85, 25.37, 310),
    (RELEASE, 1048576, 8, {}, 16.61, 29.61, 269), (RELEASE, 32768, 1, {"PREFILL_CHUNK": "4096"}, 23.20, 23.02, 326),
    (GGUF, 131072, 8, {}, 23.15, 9.59, 314), (GGUF, 1048576, 8, {}, 18.23, 14.51, 281)])
def test_the_split_is_the_engines(weights, ctx, seqs, env, vram, ram, tok_s, monkeypatch):
    # These engine measurements use Linux RAM limits, including on Windows test hosts.
    monkeypatch.setattr(pc_ram, "platform", lambda: "linux")
    p = planned(weights, ctx, seqs, **env)
    assert p["experts"]["vram"] / GiB == pytest.approx(vram, abs=0.2) and p["experts"]["ram"] / GiB == pytest.approx(ram, abs=0.2)
    assert p["tok_s"] == pytest.approx(tok_s, abs=3) and p["fits"] and p["ram"]["short"] is None
    assert p["device"] <= 30.2 * GiB


@pytest.mark.parametrize("ctx, seqs, env, vram, ram", [(131072, 8, {}, 21.09, 23.53), (40960, 8, {}, 21.53, 23.10)])
def test_with_a_dflash2_drafter(ctx, seqs, env, vram, ram, monkeypatch):
    # The engine leaves the MTP block's experts and KV out, and the drafter takes some of the VRAM back.
    monkeypatch.setattr(pc_ram, "platform", lambda: "linux")
    p, mtp = planned(ctx=ctx, seqs=seqs, spec="dflash2", **env), planned(ctx=ctx, seqs=seqs, **env)
    assert p["experts"]["vram"] / GiB == pytest.approx(vram, abs=0.2) and p["experts"]["ram"] / GiB == pytest.approx(ram, abs=0.2)
    assert p["pools"]["kv"] < mtp["pools"]["kv"] and p["tok_s"] == pytest.approx(mtp["tok_s"] * 1.09, rel=0.02)
    other = planned(ctx=ctx, seqs=seqs, spec="dflash2", QJET_DRAFT_MODEL="org/d", **env)  # (its speed is not known)
    assert other["tok_s"] is None and other["experts"] == p["experts"]
    gguf = planned(GGUF, ctx, seqs, spec="dflash2", **env)
    assert gguf["tok_s"] == pytest.approx(339, abs=5) and gguf["experts"]["all"] / GiB == pytest.approx(31.15, abs=0.01)  # (the engine's log)


def test_the_kv_type_sets_the_kvs_size():
    s = {"weights": RELEASE, "max_tokens": 1048576, "max_seqs": 8, "vision": "disk", "vram_budget_gib": None}
    plans = {t: moe_plan.plan(MODEL, dict(s, kv_dtype=t), 30.2 * GiB, (39.2 * GiB, None), env={}) for t in MODEL["kv_dtypes"]}
    assert plans["fp8"] == moe_plan.plan(MODEL, s, 30.2 * GiB, (39.2 * GiB, None), env={})
    kv = {t: p["pools"]["kv"] / GiB for t, p in plans.items()}
    assert kv == pytest.approx({"fp8": 5.85, "fp8k_nvfp4v": 4.83, "nvfp4": 3.82}, abs=0.01)
    ram = [plans[t]["experts"]["ram"] for t in ("fp8", "fp8k_nvfp4v", "nvfp4")]
    assert ram == sorted(ram, reverse=True) and ram[0] - ram[2] == pytest.approx(2.03 * GiB, abs=0.1 * GiB)


def test_the_total_kv_takes_vram_from_the_experts():
    base, more, less = planned(), planned(KV_POOL_TOKENS=str(512 * 1024)), planned(KV_POOL_TOKENS="65536")
    assert (base["kv_tokens"], more["kv_tokens"], less["kv_tokens"]) == (163840, 524288, 131072)  # (one context at least)
    grown = more["pools"]["kv"] - base["pools"]["kv"]
    assert grown == pytest.approx(360448 * 5805, rel=0.01)
    assert more["experts"]["ram"] - base["experts"]["ram"] == pytest.approx(grown, abs=0.1 * GiB)


def test_the_most_host_ram(monkeypatch):
    monkeypatch.setattr(pc_ram, "platform", lambda: "linux")
    ram = planned(GGUF, total=64)["ram"]
    assert ram["most"] == pytest.approx(sum(ram["parts"].values()), abs=8) and ram["most"] > ram["need"]
    gib = {k: v / GiB for k, v in ram["parts"].items()}
    assert gib["prefix cache states"] == 2 and gib["KV cache"] == 4 and gib["experts' copies for the CPU"] == 4
    more = planned(GGUF, total=64, QJET_KV_RAM_GIB="12")["ram"]
    assert more["need"] == ram["need"] and more["most"] - ram["most"] == pytest.approx(8 * GiB, abs=8)
    none = planned(GGUF, total=64, QJET_KV_RAM_GIB="0")["ram"]
    assert "KV cache" not in none["parts"]
    assert "experts' copies for the CPU" not in planned(total=64)["ram"]["parts"]  # (the release: no copies)
    assert planned(GGUF, total=24)["ram"]["most"] == 22 * GiB  # (the optional parts leave the reserve)


def test_short_host_ram(monkeypatch):
    monkeypatch.setattr(pc_ram, "platform", lambda: "wsl")
    # A 32 GB WSL2: shorter prompt passes, and it runs; 1M tokens and 16 GB do not; the GGUF runs with 16 GB.
    p = planned(total=31.3)
    assert p["fits"] and p["pass"] == 4096
    p = planned(ctx=1048576, total=31.3)
    assert not p["fits"] and p["ram"]["short"] == "total" and "WSL2 has 31 GiB in all" in p["ram"]["why"]
    assert ".wslconfig" in p["ram"]["hint"]
    assert not planned(total=15.5)["fits"] and planned(GGUF, total=15.5)["fits"]
    p = planned(available=20)  # (other programs hold it: a warning)
    assert p["fits"] and p["ram"]["short"] == "now" and "20 GiB are free now" in p["ram"]["why"]
    assert planned(total=None)["fits"]  # (unknown)


def test_little_vram():
    assert "not enough VRAM" in planned(free=4)["error"]
    p = planned(free=14, total=64)
    assert p["experts"]["vram"] < 8 * GiB and p["tok_s"] is None  # (no speed where nothing was measured)


def test_sizes_of_weights_the_file_does_not_list(monkeypatch):
    from qjet import ggufmeta
    tensors = {"token_embd.weight": (39, (262144, 3072)), "blk.1.ffn_up_exps.weight": (39, (512, 3072, 1024)),
               "blk.1.ffn_down_exps.weight": (18, (512, 1024, 3072)), "output.weight": (8, (262144, 3072))}
    monkeypatch.setattr(ggufmeta, "header", lambda path: ({}, tensors))
    c = moe_plan.sizes_of(MODEL, "someone/Other-GGUF:Q3", "x/model-Q3.gguf")
    n = 512 * 3072 * 1024
    assert c["experts_gib"] == pytest.approx((n * 17 / 32 + n * 100 / 256) / GiB + 1.59) and c["cpu_experts"]
    tensors["blk.2.ffn_up_exps.weight"] = (2, (512, 3072, 1024))  # (Q4_0 experts are the GPU's alone)
    assert not moe_plan.sizes_of(MODEL, "someone/Other-GGUF:Q3", "x/model-Q3.gguf")["cpu_experts"]
    assert c["dense_gib"] == pytest.approx(262144 * 3072 * 34 / 32 / GiB)
    assert moe_plan.sizes_of(MODEL, "someone/fine-tune")["experts_gib"] == 46.22


def test_native_linux_and_windows(monkeypatch):
    # Native Linux: the PC's RAM and no word of WSL2. Windows: more of it is the system's, and the GPU reads half at most.
    monkeypatch.setattr(pc_ram, "platform", lambda: "linux")
    assert planned(total=31.3)["fits"]
    p = planned(total=15.5)["ram"]
    assert "this PC has 16 GiB" in p["why"] and "WSL" not in p["why"] and p["hint"] is None
    monkeypatch.setattr(pc_ram, "platform", lambda: "windows")
    assert not planned(total=31.3)["fits"]
    p = planned(total=47.7)
    assert not p["fits"] and "Windows allows half of the RAM for that, 24 GiB on this PC" in p["ram"]["why"] and p["ram"]["hint"] is None
    assert planned(total=63.7)["fits"] and planned(GGUF, total=31.7)["fits"]


def test_qwen4s_long_context_names_where_it_runs(monkeypatch):
    q4 = catalog.models()["qwen4_moe"]
    values = {"engine.max_tokens": 262144, "engine.max_seqs": 4, "engine.kv_dtype": "fp8"}

    def reason(where, ram):
        monkeypatch.setattr(pc_ram, "platform", lambda: where)
        return next(c for c in plan.want_options(q4, values, {"ram_total": ram << 30})["ctx"] if c["value"] == 1048576)["reason"]
    assert "WSL2 has 16 GiB" in reason("wsl", 16) and ".wslconfig" in reason("wsl", 16)
    for where in ("linux", "windows"):
        assert "this PC has 16 GiB" in reason(where, 16) and "WSL" not in reason(where, 16)
        assert reason(where, 32) is None


def test_the_contexts_say_what_they_cost(monkeypatch):
    monkeypatch.setattr(pc_ram, "platform", lambda: "wsl")
    values = {"engine.max_tokens": 131072, "engine.max_seqs": 8, "engine.state_host_cache": 2.0, "model.weights": RELEASE}
    ctx = lambda hw: {c["value"]: c for c in plan.want_options(MODEL, values, hw)["ctx"]}  # noqa: E731
    big = ctx({"vram_total": 31.84 * GiB, "ram_total": 39.2 * GiB})
    assert "25 GiB of its experts" in big[131072]["note"] and "310 tok/s" in big[131072]["note"]
    assert "30 GiB of its experts" in big[1048576]["note"] and big[1048576]["reason"] is None
    small = ctx({"vram_total": 31.84 * GiB, "ram_total": 31.3 * GiB})
    assert small[131072]["reason"] is None and "31 GiB in all" in small[1048576]["reason"]
    assert ctx({})[1048576]["reason"] is None  # (unknown hardware: no reason)
    assert plan.want_options(MODEL, values)["video"] is False


def test_a_load_that_found_too_little_memory_says_what_to_do(monkeypatch):
    monkeypatch.setattr(pc_ram, "platform", lambda: "wsl")
    short = "MiB of pinned host memory; 20480 MiB are available and QJET_RAM_RESERVE_GIB keeps 2048 MiB free"
    experts = f"q27_create: the routed experts outside VRAM needs 25231 {short}"
    text = worker.refusal(experts)
    assert text.startswith("not enough host RAM: the routed experts outside VRAM takes 24.6 GiB and 2 GiB stay free, 20.0 GiB")
    assert "GGUF" in text and ".wslconfig" in text and "in WSL2" in text
    pinned = "cudaHostAlloc(reinterpret_cast<void**>(&ex_host_), ram + spare, cudaHostAllocMapped) failed: out of memory at x.cc:77"
    assert "Windows allows the GPU, WSL2 included," in worker.refusal(pinned)
    monkeypatch.setattr(pc_ram, "platform", lambda: "windows")
    assert "Windows allows the GPU about half" in worker.refusal(pinned) and "WSL" not in worker.refusal(experts)
    monkeypatch.setattr(pc_ram, "platform", lambda: "linux")
    assert not any(w in worker.refusal(e) for e in (experts, pinned) for w in ("WSL", "Windows"))
    assert "lower or unset QWEN4_EXPERTS_RAM_GIB." in worker.refusal(f"q27_create: QWEN4_EXPERTS_RAM_GIB needs 9000 {short}")
    assert worker.refusal("cudaMalloc(&p, n) failed: out of memory at x.cc:1") is None
    assert worker.refusal("not enough VRAM: 3 GiB") == "not enough VRAM: 3 GiB"
    assert worker.refusal("CUDA error 700") is None
