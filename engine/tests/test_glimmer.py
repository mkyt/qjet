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
    for name in ("q27t_gemv_fp4_tc", "q27t_draft_rescore", "q27_last_error"):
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
