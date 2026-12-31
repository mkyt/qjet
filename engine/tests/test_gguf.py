"""GGUF block weights (Phase G): the tiled layout and the skinny GEMM against the reference decoders
(reference/qwen27b/gguf.py, checked against gguf-py) and q8_1 activations."""

import ctypes
import struct

import numpy as np
import pytest
import torch

from q27lib import call, lib
from qwen27b.gguf import GGML_TYPES, TYPE_IDS, dequantize
from qwen27b.quant import quant_act_q8_1

dev = "cuda"
TYPES = ["Q4_K", "Q5_K", "Q6_K", "Q3_K", "IQ4_XS", "IQ4_NL", "Q8_0", "Q4_0", "Q4_1", "Q2_K", "IQ2_XXS", "IQ2_XS",
         "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "NVFP4", "Q5_1", "Q8_K", "MXFP4"]
F16_AT = {"Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,), "Q3_K": (108,), "IQ4_XS": (0,), "IQ4_NL": (0,), "Q8_0": (0,),
          "Q4_0": (0,), "Q4_1": (0, 2), "Q2_K": (80, 82), "IQ2_XXS": (0,), "IQ2_XS": (0,), "IQ2_S": (0,),
          "IQ3_XXS": (0,), "IQ3_S": (0,), "IQ1_S": (0,), "IQ1_M": (), "NVFP4": (), "Q5_1": (0, 2), "Q5_0": (0,),
          "Q8_K": (), "MXFP4": ()}
WS = 64 << 20


def random_rows(name, N, K, seed=0):
    """Random GGUF rows uint8 [N][row bytes] with small finite f16 scales."""
    rng = np.random.default_rng(seed)
    if name in ("F16", "BF16"):
        x = torch.from_numpy(rng.standard_normal((N, K), dtype=np.float32))
        return x.to(torch.float16 if name == "F16" else torch.bfloat16).view(torch.uint8)
    _, n, nb = GGML_TYPES[TYPE_IDS[name]]
    blocks = rng.integers(0, 256, (N * K // n, nb), dtype=np.uint8)
    for o in F16_AT[name]:
        h = rng.uniform(-0.02, 0.02, len(blocks)).astype("<f2")
        blocks[:, o:o + 2] = np.frombuffer(h.tobytes(), np.uint8).reshape(-1, 2)
    if name == "IQ1_M":  # (its f16 scale is the top nibbles of the 4 scale words)
        h = np.frombuffer(rng.uniform(-0.02, 0.02, len(blocks)).astype("<f2").tobytes(), "<u2")
        sc = blocks[:, 48:56].copy().view("<u2")
        for k in range(4):
            sc[:, k] = (sc[:, k] & 0x0FFF) | (((h >> (4 * k)) & 0xF) << 12)
        blocks[:, 48:56] = sc.view(np.uint8)
    if name == "Q8_K":  # (an fp32 scale)
        d = rng.uniform(-0.02, 0.02, len(blocks)).astype("<f4")
        blocks[:, 0:4] = np.frombuffer(d.tobytes(), np.uint8).reshape(-1, 4)
    if name == "MXFP4":  # (E8M0 scales around 1/128)
        blocks[:, 0] = rng.integers(117, 124, len(blocks))
    if name == "NVFP4":  # (positive scales, no NaN; the matrix's scale exact in the f16 the tiles hold, * 2^12)
        blocks[:, 128:144] = blocks[:, 128:144] % 127
        blocks[:, 144:] = np.frombuffer(np.float32(np.float16(0.731) / 4096).tobytes(), np.uint8)
    return torch.from_numpy(blocks.reshape(N, -1))


def tiled(name, raw, N, K):
    w = torch.zeros(lib().q27t_gg_tiled_bytes(TYPE_IDS[name], N, K), dtype=torch.uint8, device=dev)
    src = raw.to(dev)
    call("q27t_gg_tile", src, TYPE_IDS[name], N, K, raw.shape[1], w)
    return w


def q8_1(x):
    T, K = x.shape
    q = torch.empty(T, K, dtype=torch.int8, device=dev)
    ds = torch.empty(T, K // 32, 2, device=dev)
    call("q27t_quant_q8_1", x, K, T, K, q, ds)
    return q, ds


def run(name, w, q, ds, N, K, c=None, beta=0.0):
    M = q.shape[0]
    d = torch.empty(M, N, device=dev)
    ws = torch.empty(WS, dtype=torch.uint8, device=dev)
    call("q27t_skinny_gg", TYPE_IDS[name], M, N, K, q, ds, w, c, beta, d, ws, WS)
    return d


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("N,K", [(64, 512), (256, 5120)])
def test_skinny_gg_matches_reference(name, N, K):
    raw = random_rows(name, N, K, seed=TYPE_IDS[name])
    W = dequantize(raw, name).double()  # [N][K]
    w = tiled(name, raw, N, K)
    x = torch.randn(64, K, device=dev)
    q, ds = q8_1(x)
    xq = quant_act_q8_1(x.cpu()).double()
    ref = xq @ W.T
    scale = (xq.abs() @ W.abs().T).max().item()
    full = run(name, w, q, ds, N, K)
    err = (full.double().cpu() - ref).abs().max().item()
    assert err <= 2e-6 * scale, (err, scale)
    for M in (1, 3, 8, 9, 33):  # a token's outputs do not depend on M (bit for bit)
        assert torch.equal(run(name, w, q[:M], ds[:M], N, K), full[:M]), M


def test_skinny_gg_residual():
    N, K, M = 128, 1024, 5
    raw = random_rows("Q5_K", N, K)
    w = tiled("Q5_K", raw, N, K)
    q, ds = q8_1(torch.randn(M, K, device=dev))
    c = torch.randn(M, N, device=dev)
    plain = run("Q5_K", w, q, ds, N, K)
    out = run("Q5_K", w, q, ds, N, K, c, 1.0)
    torch.testing.assert_close(out, plain + c, rtol=0, atol=1e-5)


@pytest.mark.parametrize("name", TYPES)
def test_few_tokens_match_many(name):
    """Up to 8 tokens (a kernel of their own, whose plan follows the shape): the same tokens' outputs among 12."""
    for N, K in [(5584, 2048), (2048, 4096), (4608, 2048), (256, 512), (1024, 6144)]:
        w = tiled(name, random_rows(name, N, K, seed=3), N, K)
        q, ds = q8_1(torch.randn(12, K, device=dev))
        want = run(name, w, q, ds, N, K)
        for M in (1, 2, 3, 6, 8):
            assert torch.equal(run(name, w, q[:M], ds[:M], N, K), want[:M]), (N, K, M)


def test_gg_tile_rows_offset():
    """Rows 16.. tiled on their own land where the whole matrix's tiling puts them."""
    N, K = 48, 512
    raw = random_rows("Q6_K", N, K)
    whole = tiled("Q6_K", raw, N, K)
    part = tiled("Q6_K", raw[16:], N - 16, K)
    off = lib().q27t_gg_tiled_bytes(TYPE_IDS["Q6_K"], 16, K)
    assert torch.equal(whole[off:], part)


def run_many(name, w, q, ds, N, K, c=None, beta=0.0):
    M = q.shape[0]
    d = torch.empty(M, N, device=dev)
    call("q27t_gemm_gg", TYPE_IDS[name], M, N, K, q, ds, w, c, beta, d)
    return d


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("N,K", [(144, 512), (256, 2560)])
def test_gemm_gg_matches_reference(name, N, K):
    raw = random_rows(name, N, K, seed=TYPE_IDS[name] + 1)
    W = dequantize(raw, name).double()
    w = tiled(name, raw, N, K)
    x = torch.randn(300, K, device=dev)
    q, ds = q8_1(x)
    xq = quant_act_q8_1(x.cpu()).double()
    ref = xq @ W.T
    scale = (xq.abs() @ W.abs().T).max().item()
    full = run_many(name, w, q, ds, N, K)
    err = (full.double().cpu() - ref).abs().max().item()
    assert err <= 2e-6 * scale, (err, scale)
    for M in (1, 65, 129, 200):  # a token's outputs do not depend on M (bit for bit)
        assert torch.equal(run_many(name, w, q[:M], ds[:M], N, K), full[:M]), M
    # and not on the tile: tokens 128.. alone equal the same tokens at rows 128.. of the whole
    assert torch.equal(run_many(name, w, q[128:], ds[128:], N, K), full[128:])


@pytest.mark.parametrize("name,N,K,Ms", [
    ("Q8_0", 288, 8192, (65, 700, 1024, 3584)), ("Q8_0", 1024, 2048, (300, 1100)), ("Q6_K", 288, 8192, (129, 3584))])
def test_gemm_gg_split_matches_whole(name, N, K, Ms):
    """Products of few tiles run in parts along K (gg_many_splits), summed after: the whole product's values but for the
    order of the sums, at every row."""
    w = tiled(name, random_rows(name, N, K, seed=9), N, K)
    q, ds = q8_1(torch.randn(max(Ms), K, device=dev))
    ws = torch.empty(WS * 2, dtype=torch.uint8, device=dev)
    for M in Ms:
        want = run_many(name, w, q[:M], ds[:M], N, K)
        for _ in range(3):
            d = torch.empty(M, N, device=dev)
            call("q27t_gemm_gg_split", TYPE_IDS[name], M, N, K, q, ds, w, d, ws, WS * 2)
            err = (d - want).abs().max(1).values
            assert err.max() <= 1e-5 * want.abs().max(), (M, int(err.argmax()), float(err.max()))


def test_gemm_gg_residual_in_place():
    N, K, M = 128, 1024, 130
    raw = random_rows("IQ4_XS", N, K)
    w = tiled("IQ4_XS", raw, N, K)
    q, ds = q8_1(torch.randn(M, K, device=dev))
    plain = run_many("IQ4_XS", w, q, ds, N, K)
    c = torch.randn(M, N, device=dev)
    want = plain + c
    call("q27t_gemm_gg", TYPE_IDS["IQ4_XS"], M, N, K, q, ds, w, c, 1.0, c)
    torch.testing.assert_close(c, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("name", TYPES)
def test_gg_dequant_matches_reference(name):
    """GGUF rows as in the file -> BF16 on the device: the reference decoders' values, rounded."""
    N, K = 40, 768  # (rows need not be a multiple of 16)
    raw = random_rows(name, N, K, seed=TYPE_IDS[name] + 7)
    want = dequantize(raw, name).bfloat16()
    out = torch.empty(N, K, dtype=torch.bfloat16, device=dev)
    call("q27t_gg_dequant", TYPE_IDS[name], raw.to(dev), N, K, raw.shape[1], out)
    got = out.cpu()
    # (the decoders may differ in the last fp32 bit, s * q - m against d * sc * q - dmin * m: within a BF16 step)
    torch.testing.assert_close(got.float(), want.float(), rtol=2 ** -7, atol=1e-6)
    assert (got == want).float().mean() > 0.99


def test_quant_q8_1_vtiled():
    """The GDN output's value heads in llama.cpp's tiled order: head j * 16 + g = grouped head g * 3 + j."""
    T = 5
    x = torch.randn(T, 48 * 128, device=dev)
    perm = [(P % 16) * 3 + P // 16 for P in range(48)]
    xt = x.reshape(T, 48, 128)[:, perm].reshape(T, -1).contiguous()
    q0, ds0 = q8_1(xt)
    q = torch.empty_like(q0)
    ds = torch.empty_like(ds0)
    call("q27t_quant_q8_1_vtiled", x, 48 * 128, T, q, ds)
    assert torch.equal(q, q0) and torch.equal(ds, ds0)


def fp4_rows(q, sf, g, K):
    """The values of quant_moe_fp4' rows (gguf_fp4.cu: in 8 values, byte i holds the values i and i + 4)."""
    v = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64)
    q = q.cpu().long().view(q.shape[0], K // 8, 4)
    x = torch.cat([v[q & 15], v[q >> 4]], -1).view(q.shape[0], K)
    c = sf.cpu().long()
    e, m = c >> 3, (c & 7).double() / 8
    s = torch.where(e > 0, (1 + m) * torch.exp2(e.double() - 7), m * 2.0 ** -6)
    return x * s.repeat_interleave(16, -1) * g.cpu().double()[:, None]


@pytest.mark.parametrize("terms", [1, 2])
@pytest.mark.parametrize("N,K", [(512, 2048), (2048, 512)])
def test_moe_grouped_fp4(N, K, terms):
    """NVFP4 experts on NVFP4 activations: the quantizer's error, and the outputs against its decoded rows."""
    E, T, A = 5, 90, 300
    x = torch.randn(T, K, device=dev) * torch.exp(torch.randn(T, 1, device=dev) * 2)
    x[3] = 0
    q = torch.empty(T, terms, K // 2, dtype=torch.uint8, device=dev)
    sf = torch.empty(T, terms, K // 16, dtype=torch.uint8, device=dev)
    g = torch.empty(T, device=dev)
    call("q27t_quant_moe_fp4", terms, x, K, T, K, q, sf, g)
    xq = sum(fp4_rows(q[:, z], sf[:, z], g, K) for z in range(terms))
    err = (xq - x.cpu()).norm(dim=1) / x.cpu().norm(dim=1).clamp(min=1e-9)
    assert err.max() < (0.13 if terms == 1 else 0.017) and xq[3].abs().max() == 0, err
    raw = random_rows("NVFP4", E * N, K, seed=7)
    W = dequantize(raw, "NVFP4").double().view(E, N, K)
    w = tiled("NVFP4", raw, E * N, K)
    rng = np.random.default_rng(3)
    eids = np.sort(rng.choice([0, 1, 3, 4], A, p=[0.6, 0.02, 0.18, 0.2]))
    map_ = rng.integers(0, T, A).astype(np.int32)
    tiles = []
    for e in range(E):
        rows = np.flatnonzero(eids == e)
        tiles += [(e, m, rows[-1] + 1, 0) for m in range(rows[0], rows[-1] + 1, 128)] if len(rows) else []
    n = lib().q27t_gg_moe_fp4_tiles(terms, A, E)
    assert len(tiles) <= n
    tiles += [(-1, 0, 0, 0)] * (n - len(tiles))
    d = torch.full((A, N), float("nan"), device=dev)
    call("q27t_gg_moe_grouped_fp4", terms, A, E, N, K, q, sf, g, torch.from_numpy(map_).to(dev),
         torch.tensor(np.array(tiles, dtype=np.int32), device=dev), w, d)
    a = xq[torch.from_numpy(map_).long()]
    ref = torch.stack([W[e] @ a[i] for i, e in enumerate(eids)])
    scale = torch.stack([W[e].abs() @ a[i].abs() for i, e in enumerate(eids)])
    err = ((d.double().cpu() - ref).abs() / scale.clamp(min=1e-9)).max().item()
    assert err < 1e-5, err


@pytest.mark.parametrize("terms", [1, 2])
def test_moe_fp4_sum(terms):
    """A long pass's MoE: silu(gate) * up as FP4 rows and the tokens' weighted sums over their experts in fixed point,
    against FP64 on the decoded rows; no overflow, and the same bits every time and wherever a token's rows stand among
    their expert's."""
    E, T, top, N, I = 7, 300, 4, 512, 512
    rng = np.random.default_rng(11)
    raws = [random_rows("NVFP4", E * I, N, seed=s) for s in (3, 4, 5)]
    Wg, Wu, Wd = (dequantize(r, "NVFP4").double().view(E, I, N).to(dev) for r in raws)
    wg, wu, wd = (tiled("NVFP4", r, E * I, N) for r in raws)
    eids = np.stack([rng.permutation(E)[:top] if t % 3 else np.arange(top) for t in range(T)]).astype(np.int32)
    ew = torch.rand(T, top, device=dev) * torch.exp(torch.randn(T, 1, device=dev))
    x = torch.randn(T, N, device=dev) * torch.exp(torch.randn(T, 1, device=dev)) / (Wg.abs().amax().float() * 20)
    x[5], ew[6] = 0, 0  # (a token whose rows are zero, one whose weights are)
    new = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=dev)  # noqa: E731
    put = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.int32)).to(dev)  # noqa: E731
    A = T * top
    q, sf, g = new(T, terms, N // 2, t=torch.uint8), new(T, terms, N // 16, t=torch.uint8), new(T)
    call("q27t_quant_moe_fp4", terms, x, N, T, N, q, sf, g)
    xq = sum(fp4_rows(q[:, z], sf[:, z], g, N) for z in range(terms)).to(dev)
    flat, first = eids.reshape(-1), None
    for seed in (None, None, 1, 2):
        order = np.argsort(flat, kind="stable") if seed is None else np.lexsort((np.random.default_rng(seed).random(A), flat))
        slot = np.empty(A, np.int32)
        slot[order] = np.arange(A, dtype=np.int32)
        tiles = []
        for e in range(E):
            r = np.flatnonzero(flat[order] == e)
            tiles += [(e, m, r[-1] + 1, 0) for m in range(r[0], r[-1] + 1, 128)]
        tiles += [(-1, 0, 0, 0)] * (lib().q27t_gg_moe_fp4_tiles(terms, A, E) - len(tiles))
        hq, hs, part = new(A, terms, I // 2, t=torch.uint8), new(A, terms, I // 16, t=torch.uint8), new(A, I // 128, 2)
        wnorm, f, step = new(E), new(A), new(T)
        sums = torch.full((T, N // 2), 12345, dtype=torch.int32, device=dev)
        call("q27t_gg_moe_fp4_sum", terms, T, top, E, N, I, q, sf, g, put(eids), put(slot), ew, put(order // top),
             put(np.array(tiles)), wg, wu, wd, hq, hs, part, wnorm, f, step, sums)
        lo = (sums + 32768) % 65536 - 32768
        got = torch.stack([lo.view(T, -1, 16), ((sums - lo) >> 16).view(T, -1, 16)], 2).reshape(T, N)
        if first is not None:
            assert torch.equal(got, first[0]) and torch.equal(step, first[1])
            continue
        first = got, step.clone()
        torch.testing.assert_close(wnorm.double(), Wd.norm(dim=2).amax(1), rtol=1e-5, atol=0)
        s = part[..., 0].double()
        assert torch.equal(torch.exp2(torch.log2(s[s > 0]).round()), s[s > 0])
        one = torch.ones(A, device=dev)
        h = sum(fp4_rows(hq[:, z], hs[:, z], one, I) for z in range(terms)).to(dev) * s.amax(1, True)  # (rewritten to the row's)
        t_of, e_of = put(order // top).long(), put(flat[order]).long()
        a, b = (torch.stack([(W[e_of[i]] @ xq[t_of[i]]) for i in range(A)]) for W in (Wg, Wu))
        want = torch.sigmoid(a) * a * b
        err = (h - want).norm(dim=1) / want.norm(dim=1).clamp(min=1e-30)
        assert err.max() < (0.13 if terms == 1 else 0.017), err.max()
        torch.testing.assert_close(part[..., 1].double().sum(1), want.square().sum(1), rtol=1e-4, atol=1e-30)
        r = h[put(slot).long()].view(T, top, I)
        want = torch.stack([sum(ew[t, j].double() * (Wd[eids[t, j]] @ r[t, j]) for j in range(top)) for t in range(T)])
        err = (got * step.double()[:, None] - want).abs() / step.double()[:, None]
        assert err.max() < top / 2 + 0.5, err.max()
        assert got.abs().max() <= 32767 and got[5].abs().max() == 0 and got[6].abs().max() == 0
        print("largest output in steps, median over the tokens:", got.abs().amax(1).median().item())


def test_moe_tile():
    """NVFP4 experts on FP16 tensor cores: against FP64, and a token's values the same alone, together, from a tile
    table and in the one-token sum."""
    E, T, I, N, top = 9, 13, 512, 2048, 8  # (T > 8: experts with more than one tile)
    rng = np.random.default_rng(5)
    raws = [random_rows("NVFP4", E * n, k, seed=s) for s, (n, k) in enumerate([(I, N), (I, N), (N, I)])]
    Wg, Wu, Wd = (dequantize(r, "NVFP4").double().view(E, n, k) for r, (n, k) in zip(raws, [(I, N), (I, N), (N, I)]))
    wg, wu, wd = (tiled("NVFP4", r, E * n, k) for r, (n, k) in zip(raws, [(I, N), (I, N), (N, I)]))
    norm = 1 / (Wg.abs().amax() * 40)  # (values of a sane size: the random scales are not a model's)
    x = torch.randn(T, N, device=dev) * float(norm)
    eids = np.stack([rng.permutation(E)[:top] for _ in range(T)]).astype(np.int32)

    def run(rows, tiles=None, ew=None):
        ids = torch.from_numpy(eids[rows].reshape(-1).copy()).to(dev)
        A = len(ids)
        h = torch.full((A, I), float("nan"), dtype=torch.float16, device=dev)
        y = torch.full((N,) if ew is not None else (A, N), float("nan"), device=dev)
        t, m = tiles if tiles else (None, None)
        call("q27t_gg_moe_tile", A, top, E, I, N, x[rows].contiguous(), ids, t, m, wg, wu, wd, ew, h, y)
        return h, y

    runs = [run(list(range(i, min(i + 8, T)))) for i in range(0, T, 8)]  # (up to 8 tokens without a table)
    h, y = (torch.cat([r[k] for r in runs]) for k in range(2))
    a = x.half().double().cpu()
    for i in range(T * top):
        e, t = eids[i // top, i % top], i // top
        g, u = Wg[e] @ a[t], Wu[e] @ a[t]
        want = torch.sigmoid(g) * g * u
        assert (h[i].double().cpu() - want).abs().max() < 2e-3 * want.abs().max()
        hh = h[i].double().cpu()
        assert ((y[i].double().cpu() - Wd[e] @ hh).abs() / (Wd[e].abs() @ hh.abs())).max() < 1e-5
    for t in range(T):  # alone
        h1, y1 = run([t])
        assert torch.equal(h1, h[top * t:top * (t + 1)]) and torch.equal(y1, y[top * t:top * (t + 1)])
        ew = torch.rand(top, device=dev)
        want = torch.zeros(N, device=dev)
        for k in range(top):
            want = want + ew[k] * y1[k]
        assert (run([t], ew=ew)[1] - want).abs().max() <= 1e-6 * want.abs().max()
    flat = eids.reshape(-1)  # by the table: rows grouped by expert
    order = np.argsort(flat, kind="stable")
    tiles = []
    for e in range(E):
        r = np.flatnonzero(flat[order] == e)
        tiles += [(e, m, r[-1] + 1, 0) for m in range(r[0], r[-1] + 1, 8)] if len(r) else []
    tiles = [(*t[:3], len(tiles)) for t in tiles]
    tiles += [(-1, 0, 0, 0)] * (lib().q27t_gg_moe_tiles16(len(flat), E) - len(tiles))
    h2, y2 = run(list(range(T)), (torch.tensor(np.array(tiles, dtype=np.int32), device=dev),
                                  torch.from_numpy((order // top).astype(np.int32)).to(dev)))
    at = torch.from_numpy(order.copy()).to(dev)
    assert torch.equal(h2, h[at]) and torch.equal(y2, y[at])


def test_q8_to_i8b():
    """Q8_0 rows as int8 with one scale per 128 values: the largest of the block's scales."""
    N, K, block = 144, 2048, 128
    raw = random_rows("Q8_0", N, K)
    raw.reshape(N, K // 32, 34)[:, :, 1] &= 0x7F  # (Q8_0's scales are not negative)
    r = torch.as_tensor(np.asarray(raw).copy()).view(N, K // 32, 34)
    d = r[:, :, :2].contiguous().view(torch.float16).float()
    x = d * r[:, :, 2:].contiguous().view(torch.int8).float()
    out = torch.empty(N, K, dtype=torch.int8, device=dev)
    sc = torch.empty((N + 127) // 128 * 128 * (K // block), device=dev)
    call("q27t_gg_q8_to_i8b", tiled("Q8_0", raw, N, K), N, K, out, sc)
    s = d.abs().view(N, K // block, block // 32).amax(2)
    got = sc.cpu().view(-1, K // block, 128).transpose(1, 2).reshape(-1, K // block)[:N]
    assert torch.equal(got, s)
    want = (x.view(N, K // block, block) / s[:, :, None]).nan_to_num(0)
    assert (out.cpu().view(N, K // block, block).float() - want).abs().max() <= 0.501


@pytest.mark.parametrize("scale", [0.02, 3.0])  # (3: logits far outside the histogram's range)
@pytest.mark.parametrize("N", [45072, 65536])
def test_head_topk(N, scale):
    """The top k through the codes' high 4 bits: the same ids and values as the whole product's, ties included."""
    K = 2048
    raw = random_rows("Q8_0", N, K, 5)
    raw[N // 2:N // 2 + 64] = raw[:64]  # (equal rows: ties go to the lower id)
    w = tiled("Q8_0", raw, N, K)
    g = torch.Generator(dev).manual_seed(3)
    x = torch.randn(64, K, device=dev, generator=g) * scale
    x[1] = 0.0  # (every logit 0)
    q, ds = q8_1(x)
    hi = torch.empty(N * (K // 256) * 144 + 4 * N, dtype=torch.uint8, device=dev)
    ws = torch.empty(64 * 2048, dtype=torch.uint8, device=dev)
    for M, k in ((1, 1), (1, 20), (3, 16), (8, 64), (8, 20), (9, 16), (34, 20), (40, 1), (56, 16), (64, 64)):
        full = run("Q8_0", w, q[:M], ds[:M], N, K)
        v0, i0 = torch.empty(M, k, device=dev), torch.empty(M, k, dtype=torch.int32, device=dev)
        v1, i1 = torch.empty_like(v0), torch.empty_like(i0)
        call("q27t_topk_rows", full, M, N, k, v0, i0)
        call("q27t_head_topk", w, hi, M, N, K, q, ds, k, torch.empty(M, N, device=dev), ws, v1, i1, 0)
        assert torch.equal(i0, i1) and torch.equal(v0, v1), (M, k)
        # rough: exact values of some of the best ids (random weights and rows: the first is far above the rest)
        call("q27t_head_topk", w, hi, M, N, K, q, ds, k, torch.empty(M, N, device=dev), ws, v1, i1, 2048)
        assert torch.equal(torch.gather(full, 1, i1.long()), v1) and bool((v1[:, :-1] >= v1[:, 1:]).all())
        assert torch.equal(i0[:, 0], i1[:, 0]), (M, k)


def write_gguf(path, tensors):
    """A GGUF file without metadata: {name: (ggml type, row-major shape, bytes)}."""
    def string(x):
        return struct.pack("<Q", len(x)) + x.encode()

    head, data = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0), b""
    for name, (type_id, shape, raw) in tensors.items():
        head += string(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *reversed(shape))
        head += struct.pack("<IQ", type_id, len(data))
        data += raw + bytes(-len(raw) % 32)
    path.write_bytes(head + bytes(-len(head) % 32) + data)


def read_tensor(path, name):
    n, t = ctypes.c_int64(), ctypes.c_int()
    call("q27t_read_tensor", str(path).encode(), name.encode(), None, ctypes.byref(n), ctypes.byref(t))
    out = torch.empty(n.value, dtype=torch.uint8)
    call("q27t_read_tensor", str(path).encode(), name.encode(), out, ctypes.byref(n), ctypes.byref(t))
    return t.value, out


@pytest.mark.parametrize("shape,scale", [((48, 512), [0.37]), ((48, 512), None), ((3, 16, 512), [0.5, 0.013, 1.7])])
def test_gguf_nvfp4_reads_as_engine_rows(tmp_path, shape, scale):
    """ggml's NVFP4 (type 40) with its .scale tensor comes out of the reader as the engine's NVFP4 rows."""
    rng = np.random.default_rng(len(shape))
    rows, K = int(np.prod(shape[:-1])), shape[-1]
    blocks = rng.integers(0, 256, (rows * K // 64, 36), dtype=np.uint8)  # (all codes: 0x7F and sign bits too)
    tensors = {"blk.0.x.weight": (40, shape, blocks.tobytes())}
    if scale is not None:
        tensors["blk.0.x.scale"] = (0, (len(scale),), np.array(scale, "<f4").tobytes())
    write_gguf(tmp_path / "a.gguf", tensors)
    kind, got = read_tensor(tmp_path / "a.gguf", "blk.0.x.weight")
    assert kind == TYPE_IDS["NVFP4"]
    want = dequantize(torch.from_numpy(blocks.reshape(rows, -1)), "NVFP4_BLOCKS")
    if scale is not None:
        want = want * torch.tensor(scale).repeat_interleave(rows // len(scale))[:, None]
    torch.testing.assert_close(dequantize(got.reshape(rows, -1), "NVFP4"), want, rtol=1e-6, atol=0)
