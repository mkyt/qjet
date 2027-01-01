"""Glimmer's kernels (libglimmer): the W4A16 products of decode and verify rows, and the drafter's candidates picked from
a projected head's scores (draft_head.cu). References are computed on the GPU."""

import ctypes
import os

import pytest
import torch

import q27lib

dev = "cuda"
HIDDEN, VOCAB = 6656, 202048
LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=dev)


@pytest.fixture(scope="module")
def lib():
    path = q27lib.env("QJET_LIB")
    if path and not os.path.isdir(path):
        path = os.path.dirname(path)
    path = os.path.join(path or q27lib._DEFAULT_DIR, q27lib._file_name("glimmer"))
    if not os.path.exists(path):
        pytest.skip(f"no {path}")
    lib = ctypes.CDLL(path)
    for name in ("q27t_gemv_fp4_tc", "q27t_draft_rescore", "q27t_glimmer_attention", "q27_last_error"):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = q27lib.SIGNATURES[name]
    return lib


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def e4m3(b):
    """Positive normal E4M3 bytes as floats."""
    b = b.int()
    return (1 + (b & 7) / 8) * torch.exp2(((b >> 3) - 7).float())


def matrix(rows, K):
    """Packed NVFP4 rows with row-major block scales, and a function giving the rows' values."""
    w = torch.randint(0, 256, (rows, K // 2), dtype=torch.uint8, device=dev)
    sf = torch.randint(0x28, 0x38, (rows, K // 16), dtype=torch.uint8, device=dev)

    def values(ids):
        b = w[ids]
        v = LUT[torch.stack([b & 15, b >> 4], -1).flatten(-2).long()]
        return v * e4m3(sf[ids]).repeat_interleave(16, -1)

    return w, sf, values


@pytest.mark.parametrize("rows,K", [(8704, 6656), (6656, 4096), (512, 6656)])
def test_gemv(lib, rows, K):
    """Against the product in FP32, and each row the same bits whatever rows are beside it."""
    w, sf, values = matrix(rows, K)
    x = torch.randn(40, K, device=dev).bfloat16()

    def run(lo, hi):
        out = torch.full((hi - lo, rows), float("nan"), device=dev)
        xs = x[lo:hi].contiguous()
        rc = lib.q27t_gemv_fp4_tc(rows, K, hi - lo, ptr(w), ptr(sf), 1e-3, ptr(xs), ptr(out), 1, 1, None)
        assert rc == 0, lib.q27_last_error()
        return out

    full = run(0, 40)
    ref = x.float() @ values(slice(None)).T * 1e-3
    assert (full - ref).norm() / ref.norm() < 2e-3
    for lo, hi in ((0, 1), (0, 4), (3, 8), (5, 21), (8, 40)):
        assert torch.equal(run(lo, hi), full[lo:hi]), (lo, hi)


@pytest.mark.parametrize("T", [1, 15, 32])
def test_rescore(lib, T):
    """The candidates are the best true products among the ids that score well, exactly sorted, whatever the row count."""
    N = VOCAB - 64
    w, sf, values = matrix(VOCAB, HIDDEN)
    h = torch.randn(T, HIDDEN, device=dev)
    true = torch.cat([h @ values(slice(i, min(i + 16384, N))).T for i in range(0, N, 16384)], 1) * 1e-3
    score = true + 0.02 * true.std() * torch.randn_like(true)

    def run(score, h):
        n = score.shape[0]
        v, i = torch.empty(n, 16, device=dev), torch.empty(n, 16, dtype=torch.int32, device=dev)
        rc = lib.q27t_draft_rescore(ptr(score), n, N, ptr(h), ptr(w), ptr(sf), 1e-3, ptr(v), ptr(i))
        assert rc == 0, lib.q27_last_error()
        return v, i

    v, i = run(score, h)
    best = true.topk(16)
    assert torch.equal(i.sort(1).values, best.indices.int().sort(1).values)
    assert (v - true.gather(1, i.long())).abs().max() < 1e-4 * true.abs().max()
    assert (v[:, :-1] >= v[:, 1:]).all()
    v1, i1 = run(score[-1:].contiguous(), h[-1:].contiguous())
    assert torch.equal(v1, v[-1:]) and torch.equal(i1, i[-1:])
    # flat scores and NaN rows still give 16 different ids of the vocabulary, flat ones with their own products
    v, i = run(torch.zeros_like(score), h)
    assert (v - true.gather(1, i.long())).abs().max() < 1e-4 * true.abs().max()
    for ids in (i, run(score, torch.full_like(h, float("nan")))[1], run(torch.full_like(score, float("nan")), h)[1]):
        assert ids.min() >= 0 and ids.max() < N and (ids.sort(1).values.diff(dim=1) > 0).all()


HEADS, KV_HEADS, DIM, QKVG, PAGE = 32, 2, 128, 8704, 64
KV = {"bf16": 0, "fp8": 1, "int8": 4}
ROW = {"bf16": 256, "fp8": 128, "int8": 132}


class Attention:
    """One layer's cache of `n` positions written by the engine from a random projection p (keys with a few large
    dimensions, values of different sizes), in shuffled pages."""

    def __init__(self, lib, kv, n, window=0, seed=0):
        g = torch.Generator(dev).manual_seed(seed)
        self.lib, self.kv, self.n, self.window = lib, kv, n, window
        self.p = torch.randn(n, QKVG, device=dev, generator=g)
        self.p *= torch.exp(0.5 * torch.randn(QKVG, device=dev, generator=g))
        self.p[:, (HEADS + KV_HEADS) * DIM:(HEADS + 2 * KV_HEADS) * DIM] *= torch.exp(torch.randn(n, 1, device=dev, generator=g))
        pages = (n + PAGE - 1) // PAGE
        self.pages = torch.randperm(pages, device=dev, generator=g).int()
        self.k, self.v = (torch.zeros(pages * PAGE * KV_HEADS * ROW[kv], dtype=torch.uint8, device=dev) for _ in range(2))
        self.q = torch.empty(4096, HEADS * DIM, device=dev)
        self.ws = torch.empty(lib.q27t_glimmer_prefill_ws_bytes(4096) // 4, device=dev)
        for i in range(0, n, 4096):
            self.call(i, min(n, i + 4096), 0, None)

    def call(self, lo, hi, dec, out, iters=0):
        us = ctypes.c_float(0)
        p = self.p[lo:hi]
        rc = self.lib.q27t_glimmer_attention(KV[self.kv], dec, ptr(p), hi - lo, lo, self.window, ptr(self.k), ptr(self.v),
                                             ptr(self.pages), ptr(self.q), ptr(self.ws), self.ws.numel() * 4,
                                             None if out is None else ptr(out), iters, ctypes.byref(us) if iters else None)
        assert rc == 0, self.lib.q27_last_error()
        return us.value

    def run(self, lo, hi, dec):
        out = torch.empty(hi - lo, HEADS * DIM, dtype=torch.bfloat16, device=dev)
        self.call(lo, hi, dec, out)
        return out

    def heads(self, lo, hi):
        """k and v of positions lo .. hi - 1 before the cache's rounding, and q (global layers: no RoPE)."""
        p = self.p[lo:hi].unflatten(1, (-1, DIM))
        norm = lambda x: x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        return norm(p[:, :HEADS]) * 3.87, norm(p[:, HEADS:HEADS + KV_HEADS]), p[:, HEADS + KV_HEADS:HEADS + 2 * KV_HEADS]

    def reference(self, lo, hi):
        q = self.heads(lo, hi)[0]
        k, v = (x.transpose(0, 1).repeat_interleave(HEADS // KV_HEADS, 0) for x in self.heads(0, hi)[1:])
        s = q.transpose(0, 1) @ k.transpose(1, 2) / DIM ** 0.5
        s.masked_fill_(torch.arange(hi, device=dev) > torch.arange(lo, hi, device=dev)[:, None], float("-inf"))
        o = (s.softmax(-1) @ v).transpose(0, 1).flatten(1)
        return o * self.p[lo:hi, (HEADS + 2 * KV_HEADS) * DIM:].sigmoid()


def rel(a, b):
    return ((a.float() - b).square().sum() / b.square().sum()).sqrt().item()


def test_int8_kv_rows(lib):
    """The cache's rows: codes times the scale within half a step of the values, the largest one 127."""
    a = Attention(lib, "int8", 300)
    pages = a.pages.long()
    for plane, x in ((a.k, a.heads(0, a.n)[1]), (a.v, a.heads(0, a.n)[2])):
        page = plane.view(-1, PAGE * KV_HEADS * ROW["int8"])[pages]
        codes = page[:, :PAGE * KV_HEADS * DIM].contiguous().view(torch.int8).view(-1, KV_HEADS, DIM)[:a.n].float()
        scale = page[:, PAGE * KV_HEADS * DIM:].contiguous().view(torch.float32).view(-1, KV_HEADS, 1)[:a.n]
        assert (codes.abs().amax(-1) == 127).all()
        assert ((codes * scale - x).abs() <= 0.5001 * scale + 1e-5 * x.abs().amax()).all()


@pytest.mark.parametrize("n,T,dec", [(40, 16, 1), (3000, 16, 1), (20000, 5, 1), (700, 700, 0), (6000, 900, 0)])
def test_attention_kv_types(lib, n, T, dec):
    """Against the attention in FP32 over the unrounded cache: INT8 KV has at most half of FP8's error."""
    err = {}
    for kv in ("fp8", "int8"):
        a = Attention(lib, kv, n)
        err[kv] = rel(a.run(n - T, n, dec), a.reference(n - T, n))
    print(n, T, dec, {k: f"{v:.5f}" for k, v in err.items()})
    assert err["int8"] < 0.05 and err["int8"] < 0.5 * err["fp8"] < 0.1


@pytest.fixture
def swa(lib):
    """Sets the MMAs of a sliding layer's prefill attention (GLIMMER_PREFILL_SWA)."""
    yield lambda kv: lib.q27t_glimmer_prefill_swa(KV[kv])
    lib.q27t_glimmer_prefill_swa(KV["int8"])


@pytest.mark.parametrize("lo,hi", [(0, 700), (3000, 5000), (4096, 6144), (5000, 5065)])
def test_prefill_swa_types(lib, swa, lo, hi):
    """A sliding layer's prefill against its BF16 MMAs: INT8 has at most half of FP8's error."""
    a = Attention(lib, "bf16", hi, 2048)
    out = {kv: (swa(kv), a.run(lo, hi, 0))[1] for kv in ("bf16", "fp8", "int8")}
    err = {kv: rel(out[kv], out["bf16"].float()) for kv in ("fp8", "int8")}
    print(lo, hi, {k: f"{v:.5f}" for k, v in err.items()})
    assert 0 < err["int8"] < 0.05 and err["int8"] < 0.5 * err["fp8"]


@pytest.mark.parametrize("dec", [0, 1])
def test_int8_kv_zero_values(lib, dec):
    """Rows of zeros (scale 0) give zeros, not NaN."""
    a = Attention(lib, "int8", 200)
    a.p[:, (HEADS + KV_HEADS) * DIM:(HEADS + 2 * KV_HEADS) * DIM] = 0
    a.call(0, 200, 0, None)
    assert (a.run(184, 200, dec) == 0).all()


@pytest.mark.parametrize("kv,window", [("fp8", 0), ("fp8", 2048), ("int8", 0), ("int8", 2048), ("bf16", 2048)])
def test_attention_rows_independent(lib, kv, window):
    """A row has the same bits whatever rows are computed beside it (decode) and wherever a prompt is cut (prefill)."""
    a = Attention(lib, kv, 5000, window)
    whole = a.run(4984, 5000, 1)
    for lo, hi in ((4984, 4985), (4987, 4992), (4991, 5000)):
        assert torch.equal(a.run(lo, hi, 1), whole[lo - 4984:hi - 4984])
    whole = a.run(3000, 5000, 0)
    for lo, hi in ((3000, 3100), (3100, 4133), (4133, 5000)):
        assert torch.equal(a.run(lo, hi, 0), whole[lo - 3000:hi - 3000])
