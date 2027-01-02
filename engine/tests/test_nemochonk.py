"""NemoChonk's kernels (libnemochonk) against reference/nemochonk/model.py: the MXFP8 / MXFP4 / BF16 products, the
residual read, and the sparse attention layer with its cache (each KV type) and indexer."""

import ctypes
import pathlib
import os

import pytest
import torch

import q27lib
from nemochonk.model import NemoChonkReference, SeqState, fp8_blocks, layer_norm, nvfp4_blocks, rms
from nemochonk.weights import unpack_mxfp4

dev = "cuda"
W8, W4, B16 = 0, 1, 2
P, I, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64


@pytest.fixture(scope="module")
def lib():
    path = q27lib.env("QJET_LIB")
    if path and not os.path.isdir(path):
        path = os.path.dirname(path)
    path = os.path.join(path or q27lib._DEFAULT_DIR, q27lib._file_name("nemochonk"))
    if not os.path.exists(path):
        pytest.skip(f"no {path}")
    lib = ctypes.CDLL(path)
    lib.nct_mx_bytes.argtypes, lib.nct_mx_bytes.restype = [I, I64, I64], I64
    lib.nct_mx_tile.argtypes = [I, I, P, P, I64, I, P]
    lib.nct_mx_quant.argtypes = [P, I, I, P, P, P]
    lib.nct_mi8_quant.argtypes = [P, I, I, P, P]
    lib.nct_relu2_i8.argtypes = [P, I, I, P, P]
    lib.nct_mx_columns.argtypes = [I, I, P, P]
    lib.nct_expert.argtypes = [P, P, I, P, P, P, P, P, P, P, P]
    lib.nct_cpu_expert.argtypes = [P, P, I, P, P, P, I, I]
    lib.nct_mx_gemm.argtypes = [I, I, I, I, P, P, P, P, P, P]
    lib.nct_sift_bytes.argtypes, lib.nct_sift_bytes.restype = [I], I64
    lib.nct_sift.argtypes = [P, P, P, P, P, P, P, I, P, P, P, P, P]
    lib.nct_sift_topk.argtypes = [P] * 7 + [I, I] + [P] * 3
    lib.nct_sift_gg.argtypes = [I] + [P] * 7 + [I, P, P]
    lib.nct_gg_expert.argtypes = [I, I, P, P, I] + [P] * 8
    lib.nct_cpu_gg_expert.argtypes = [I, I, P, P, I, P, P, P, I, I]
    lib.q27t_skinny_gg.argtypes = [I, I, I, I, P, P, P, P, ctypes.c_float, P, P, I64]
    lib.nct_read_norm.argtypes = [P, I, P, P, P]
    lib.nct_mqa.argtypes = [P, P, P, P, P, P, I, P, P, I, P, P, P, P, P, I]
    lib.nct_kv_page_bytes.argtypes = [I]
    lib.nct_mqa_ws_bytes.argtypes, lib.nct_mqa_ws_bytes.restype = [I, I], I64
    lib.nct_gdp.argtypes = [P] * 6 + [I, I] + [P] * 10
    lib.nct_gdn_ws_bytes.argtypes, lib.nct_gdn_ws_bytes.restype = [I], I64
    lib.q27_last_error.restype = ctypes.c_char_p
    return lib


def ok(lib, rc):
    assert rc == 0, lib.q27_last_error().decode()


def make_weights(lib, fmt, N, K, src="release"):
    """(device layout, the fp32 values it stands for)"""
    g = torch.Generator().manual_seed(N * 7 + K + fmt)
    spread = torch.exp(torch.randn(N, K // 32, 1, generator=g)).expand(-1, -1, 32).reshape(N, K)
    w = (torch.randn(N, K, generator=g) * spread * 0.02).bfloat16()
    scales = None
    if fmt == W4:
        codes = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, generator=g)
        scales = torch.randint(110, 125, (N, K // 32), dtype=torch.uint8, generator=g)
        values = unpack_mxfp4(codes, scales)
        if src == "ggml":  # 17-byte blocks: the scale, value j low and j + 16 high in byte j
            nib = torch.stack((codes & 15, codes >> 4), -1).reshape(N, -1, 32)
            blk = torch.cat((scales[..., None], nib[..., :16] | (nib[..., 16:] << 4)), -1)
            raw, scales, kind = blk.reshape(N, -1), None, 2
        else:
            raw, kind = codes, 1
    else:
        raw, kind = w, 0
        values = fp8_blocks(w.float(), 32) if fmt == W8 else w.float()
    raw = raw.contiguous().to(dev)
    sd = None if scales is None else scales.to(dev)
    dst = torch.empty(lib.nct_mx_bytes(fmt, N, K), dtype=torch.uint8, device=dev)
    ok(lib, lib.nct_mx_tile(fmt, kind, raw.data_ptr(), None if sd is None else sd.data_ptr(), N, K, dst.data_ptr()))
    return dst, values.to(dev)


def int8_blocks(x):
    """x rounded to the int8 blocks of the MXFP4 products (engine/src/models/nemochonk/expert_math.h)."""
    g = x.reshape(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(-1, keepdim=True)
    s = torch.where(amax == 0, torch.ones_like(amax), torch.exp2(torch.floor(torch.log2(amax.double())) - 6).float())
    return (torch.round(g / s).clamp(-127, 127) * s).reshape(x.shape)


def quant(lib, fmt, x):
    T, K = x.shape
    q = torch.empty(T, K, dtype=torch.uint8, device=dev)
    e = torch.empty(T, K // 32, dtype=torch.uint8, device=dev)
    b = torch.empty(T, K, dtype=torch.bfloat16, device=dev)
    if fmt == W4:
        ok(lib, lib.nct_mi8_quant(x.data_ptr(), T, K, q.data_ptr(), e.data_ptr()))
    else:
        ok(lib, lib.nct_mx_quant(x.data_ptr(), T, K, q.data_ptr(), e.data_ptr(), b.data_ptr()))
    return q, e, b


def gemm(lib, fmt, act, w, N):
    q, e, b = act
    T, K = q.shape
    part = torch.empty(24 * min(T, 32) * N + T * N, device=dev)
    d = torch.empty(T, N, device=dev)
    ok(lib, lib.nct_mx_gemm(fmt, T, N, K, q.data_ptr(), e.data_ptr(), b.data_ptr(), w.data_ptr(), part.data_ptr(), d.data_ptr()))
    return d


def run_gemm(lib, fmt, x, w, N):
    return gemm(lib, fmt, quant(lib, fmt, x), w, N)


@pytest.mark.parametrize("fmt,N,K,src", [(W8, 3072, 3072, "release"), (W8, 160, 1536, "release"), (W4, 4096, 768, "release"),
                                         (W4, 768, 4096, "release"), (W4, 768, 4096, "ggml"), (B16, 512, 3072, "release"),
                                         (B16, 96, 768, "release")])
def test_gemm_matches_reference_for_every_width(lib, fmt, N, K, src):
    w, values = make_weights(lib, fmt, N, K, src)
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(300, K, generator=g) * torch.exp(torch.randn(300, K, generator=g))).to(dev)
    x[3] = 0  # (an all-zero row: the smallest scale)
    act = x.bfloat16().float() if fmt == B16 else int8_blocks(x) if fmt == W4 else fp8_blocks(x, 32)
    want = act.double() @ values.double().T
    full = run_gemm(lib, fmt, x, w, N)
    size = act.double().abs() @ values.double().abs().T
    assert ((full - want).abs() <= 3e-6 * size + 1e-12).all()
    for T in (1, 5, 13, 32, 33, 64, 100):  # the same bits whatever the launch
        assert torch.equal(run_gemm(lib, fmt, x[:T].contiguous(), w, N), full[:T])


def test_sift_keeps_what_a_sampler_can_pick(lib):
    """The output product through its 2-bit copy: every logit within the margin of the largest, with the product's bits."""
    V, K = 262144, 3072
    g = torch.Generator(device=dev).manual_seed(5)
    norm = torch.exp(torch.randn(K, generator=g, device=dev))
    norm[torch.randperm(K, generator=g, device=dev)[:40]] *= 30  # (a few columns with most of the activations' norm)
    spread = torch.exp(0.5 * torch.randn(K, generator=g, device=dev))
    raw = torch.empty(V, K, dtype=torch.bfloat16, device=dev)
    for a in range(0, V, 16384):
        raw[a:a + 16384] = torch.randn(16384, K, generator=g, device=dev) * spread * 0.02
    w = torch.empty(lib.nct_mx_bytes(W8, V, K), dtype=torch.uint8, device=dev)
    ok(lib, lib.nct_mx_tile(W8, 0, raw.data_ptr(), None, V, K, w.data_ptr()))
    x = torch.randn(32, K, generator=g, device=dev) * norm
    pick = torch.randint(0, V, (32, 6), generator=g, device=dev)
    for t in range(32):  # towards some rows, so that a few logits stand out
        r = (raw[pick[t]].float() * torch.linspace(1, 0.5, 6, device=dev)[:, None]).sum(0)
        x[t] += r * (6 * x[t].norm() / r.norm() / K ** 0.5)
    x[20] = 0  # (all logits tie: every row of its group of 8 is computed)
    del raw
    mem = torch.empty(lib.nct_sift_bytes(0), dtype=torch.uint8, device=dev)
    ws = torch.empty(lib.nct_sift_bytes(1), dtype=torch.uint8, device=dev)
    host = norm.cpu()
    q, e, b = quant(lib, W8, x)
    full = gemm(lib, W8, (q, e, b), w, V)
    norm_ptr = host.data_ptr()
    for T in (1, 4, 8, 13, 32):
        std = full[:T].std(1).cpu()
        margin = torch.where(torch.arange(T) % 2 == 0, torch.zeros(T), 0.5 * std).contiguous()
        got = torch.empty(T, V, device=dev)
        ok(lib, lib.nct_sift(w.data_ptr(), mem.data_ptr(), ws.data_ptr(), norm_ptr, x.data_ptr(), q.data_ptr(), e.data_ptr(), T,
                             margin.data_ptr(), got.data_ptr(), None, None, None))
        norm_ptr = None
        need = full[:T] >= full[:T].amax(1, keepdim=True) - margin.to(dev)[:, None]
        kept = ~torch.isneginf(got)
        assert (kept | ~need).all()
        assert torch.equal(got[kept], full[:T][kept])
        assert kept.sum(1).float().median() < V / 8
    # Draws from the whole distribution: the token the full logits give, few logits computed
    keys = torch.randint(-2 ** 62, 2 ** 62, (32,), generator=g, device=dev)
    draws = []
    for T, scale in ((1, 1.0), (4, 1.0), (13, 0.5), (32, 0.25)):
        temp = float(full[:T].std(1).median()) * scale
        margin, got, out = torch.full((T,), -temp), torch.empty(T, V, device=dev), torch.empty(2 * T, dtype=torch.int32, device=dev)
        ok(lib, lib.nct_sift(w.data_ptr(), mem.data_ptr(), ws.data_ptr(), None, x.data_ptr(), q.data_ptr(), e.data_ptr(), T,
                             margin.data_ptr(), got.data_ptr(), keys.data_ptr(), full.data_ptr(), out.data_ptr()))
        assert torch.equal(out[:T], out[T:])
        draws.append(full[:T].double().div(temp).softmax(1).gather(1, out[:T, None].long()))
    assert torch.cat(draws).min() > 1e-9  # (no token but by its probability)
    # .. and as often as its probability says: 64 rounds of 32 keys on one row
    row, temp, n = full[:1].expand(32, -1).contiguous(), float(full[0].std()) * 0.5, 64
    margin, seen = torch.full((32,), -temp), []
    for i in range(n):
        keys, out = torch.randint(-2 ** 62, 2 ** 62, (32,), generator=g, device=dev), torch.empty(64, dtype=torch.int32, device=dev)
        big = torch.empty(32, V, device=dev)
        ok(lib, lib.nct_sift(w.data_ptr(), mem.data_ptr(), ws.data_ptr(), None, x[:1].expand(32, -1).contiguous().data_ptr(),
                             q[:1].expand(32, -1).contiguous().data_ptr(), e[:1].expand(32, -1).contiguous().data_ptr(), 32,
                             margin.data_ptr(), big.data_ptr(), keys.data_ptr(), row.data_ptr(), out.data_ptr()))
        assert torch.equal(out[:32], out[32:])
        seen.append(out[:32])
    p = full[0].double().div(temp).softmax(0)
    seen = torch.cat(seen).long()
    for part in (p >= p.topk(64).values[-1], (p < p.topk(64).values[-1]) & (p >= p.topk(4096).values[-1])):
        want = float(p[part].sum())
        assert abs(float(part[seen].double().mean()) - want) < 4.5 * (want * (1 - want) / (32 * n)) ** 0.5 + 1e-3


def test_sift_topk(lib):
    """A drafter's candidates: the 16 best of a row through the 2-bit copy, in order and with the product's bits. None
    of those that stand out is missing; among the rest, which tie to within the copy's error here, some may be."""
    V, K, k = 262144, 3072, 16
    g = torch.Generator(device=dev).manual_seed(6)
    norm = torch.exp(0.5 * torch.randn(K, generator=g, device=dev))
    raw = (torch.randn(V, K, generator=g, device=dev) * 0.02).to(torch.bfloat16)
    w = torch.empty(lib.nct_mx_bytes(W8, V, K), dtype=torch.uint8, device=dev)
    ok(lib, lib.nct_mx_tile(W8, 0, raw.data_ptr(), None, V, K, w.data_ptr()))
    x = torch.randn(32, K, generator=g, device=dev) * norm
    pick = torch.randint(0, V, (32, 8), generator=g, device=dev)
    for t in range(32):  # towards some rows: a head of candidates that stands out, as a drafter's does (7 to 14 sigma)
        r = (raw[pick[t]].float() * torch.linspace(1, 0.5, 8, device=dev)[:, None]).sum(0)
        x[t] += r * (30 * x[t].norm() / r.norm() / K ** 0.5)
    del raw
    mem = torch.empty(lib.nct_sift_bytes(0), dtype=torch.uint8, device=dev)
    ws = torch.empty(lib.nct_sift_bytes(1), dtype=torch.uint8, device=dev)
    host = norm.cpu()
    q, e, b = quant(lib, W8, x)
    full = gemm(lib, W8, (q, e, b), w, V)
    for T in (1, 13, 15, 32):
        big, v = torch.empty(T, V, device=dev), torch.empty(T, k, device=dev)
        i = torch.empty(T, k, dtype=torch.int32, device=dev)
        ok(lib, lib.nct_sift_topk(w.data_ptr(), mem.data_ptr(), ws.data_ptr(), host.data_ptr(), x.data_ptr(), q.data_ptr(), e.data_ptr(),
                                  T, k, big.data_ptr(), v.data_ptr(), i.data_ptr()))
        want, at = full[:T].topk(k, 1)
        assert torch.equal(v, full[:T].gather(1, i.long()))
        assert (v[:, 1:] <= v[:, :-1]).all()
        assert torch.equal(i[:, :8], at[:, :8].int())


# GGUF block types: ggml's number, the bytes of 256 values in the device's layout, where the units' f16 factors are
GGUF = {"IQ2_XXS": (16, 68, (64,)), "IQ2_XS": (17, 76, (72,)), "IQ2_S": (22, 84, (80,)), "IQ3_XXS": (18, 100, (96,)),
        "IQ3_S": (21, 112, (108,)), "IQ4_XS": (23, 136, (0,)), "Q4_K": (12, 144, (0, 2)), "Q8_0": (8, 272, tuple(range(0, 16, 2))),
        "IQ1_S": (19, 52, (48,)), "IQ1_M": (29, 56, ()), "Q2_K": (10, 84, (80, 82)), "Q3_K": (11, 112, (108,)), "Q5_K": (13, 176, (0, 2)),
        "Q6_K": (14, 212, (208,)), "MXFP4": (39, 136, ()), "Q4_0": (2, 144, tuple(range(0, 16, 2))), "IQ4_NL": (20, 144, tuple(range(0, 16, 2)))}
# .. those of experts that the CPU takes, and those that only the GPU does
CPU_GGUF = [n for n in GGUF if n not in ("Q8_0", "Q4_0", "IQ4_NL")]
GPU_GGUF = ["Q8_0", "Q4_0", "IQ4_NL"]


def gguf_weights(name, N, K, g, spread=31):
    """Random blocks; their factors' exponents differ by up to log2(spread + 1) - 2 bits."""
    _, size, at = GGUF[name]
    w = torch.randint(0, 256, (N * K // 256, size), dtype=torch.uint8, device=dev, generator=g)
    for o in at:
        w[:, o + 1] = 0x04 + (w[:, o + 1] & spread)
    if name == "IQ1_M":  # (a factor's nibbles: the top ones of four 16-bit words)
        e = 0x04 + (w[:, 53] >> 4 | w[:, 55] & 0xF0) % (spread + 1)
        w[:, 53], w[:, 55] = w[:, 53] & 15 | (e & 15) << 4, w[:, 55] & 15 | e & 0xF0
    if name == "MXFP4":  # (exponents)
        w[:, :8] = 110 + (w[:, :8] & spread >> 1)
    return w.flatten()


def q8_1(x):
    """Rows as int8 codes and, per 32, (the factor, the factor times the codes' sum)."""
    b = x.reshape(x.shape[0], -1, 32)
    top = b.abs().amax(-1, keepdim=True)
    d = top / 127
    q = torch.where(top == 0, torch.zeros_like(b), torch.sign(b) * torch.floor(b.abs() / d + 0.5)).to(torch.int8)
    d = d[..., 0].half().float()
    return q.reshape(x.shape), torch.stack([d, d * q.sum(-1)], -1).contiguous()


@pytest.mark.parametrize("up,down", list(zip(CPU_GGUF + GPU_GGUF, CPU_GGUF[1:] + CPU_GGUF[:1] + GPU_GGUF)))
def test_gguf_expert_has_the_same_bits_everywhere(lib, up, down):
    """An expert of GGUF blocks in a step's joined launch, and on the CPU from the device's layout and by columns; the other
    kernels' values, but for the order of their sums."""
    g = torch.Generator(device=dev).manual_seed(11)
    T = 7
    u, d = gguf_weights(up, 4096, 768, g), gguf_weights(down, 768, 4096, g)
    x = torch.randn(T, 768, device=dev, generator=g) * torch.exp(2 * torch.randn(T, 24, 1, device=dev, generator=g)).expand(-1, -1, 32).reshape(T, 768)
    x[1, :64] = 0
    q, ds = q8_1(0.1 * x)
    mid, mds = torch.empty(10 * T, 4096, dtype=torch.int8, device=dev), torch.empty(10 * T, 128, 2, device=dev)
    y, own = torch.empty(10 * T, 768, device=dev), torch.empty(T, 768, device=dev)
    pick = [10 * t + t % 10 for t in range(T)]
    mq, ms = mid, mds
    for _ in range(2):  # (the second time with each row's activations between the matrices for the other kernel)
        ok(lib, lib.nct_gg_expert(GGUF[up][0], GGUF[down][0], u.data_ptr(), d.data_ptr(), T, q.data_ptr(), ds.data_ptr(), mid.data_ptr(),
                                  mds.data_ptr(), y.data_ptr(), mq.data_ptr(), ms.data_ptr(), own.data_ptr()))
        mq, ms = mid[pick], mds[pick]
    y = y[pick].cpu()
    assert y.isfinite().all() and y.abs().max() > 0
    assert ((y - own.cpu()).abs() <= 2e-5 * y.abs().amax(1, keepdim=True)).all()
    if up in GPU_GGUF:
        return
    hu, hd, hq, hs = u.cpu(), d.cpu(), q.cpu(), ds[..., 0].contiguous().cpu()
    for rows, threads in ((1, 1), (3, 4), (T, 8)):
        for cols in (0, 1):
            c = torch.empty(rows, 768)
            ok(lib, lib.nct_cpu_gg_expert(GGUF[up][0], GGUF[down][0], hu.data_ptr(), hd.data_ptr(), rows, hq.data_ptr(), hs.data_ptr(),
                                          c.data_ptr(), threads, cols))
            assert torch.equal(c, y[:rows]), (rows, cols)


@pytest.mark.parametrize("name", ["IQ4_XS", "Q4_K", "Q8_0"])
def test_sift_of_a_gguf_output_matrix(lib, name):
    """Every logit within the margin of the largest, with the bits of the whole product."""
    V, K = 262144, 3072
    g = torch.Generator(device=dev).manual_seed(12)
    w = gguf_weights(name, V, K, g, spread=3)
    norm = torch.exp(0.5 * torch.randn(K, generator=g, device=dev))
    mem = torch.empty(lib.nct_sift_bytes(0), dtype=torch.uint8, device=dev)
    ws = torch.empty(lib.nct_sift_bytes(1), dtype=torch.uint8, device=dev)
    host = norm.cpu()
    tile = 16 * (K // 256) * GGUF[name][1]

    def row(r):  # its values: the products with the unit vectors
        out = torch.empty(64, 16, device=dev)
        part, v = torch.empty(12 * 64 * 16, device=dev), []
        for c in range(0, K, 64):
            q, ds = torch.zeros(64, K, dtype=torch.int8, device=dev), torch.ones(64, K // 32, 2, device=dev)
            q[torch.arange(64), torch.arange(c, c + 64)] = 1
            ds[..., 1] = q.view(64, K // 32, 32).sum(-1)
            ok(lib, lib.q27t_skinny_gg(GGUF[name][0], 64, 16, K, q.data_ptr(), ds.data_ptr(), w[r // 16 * tile:].data_ptr(), None, 0.0,
                                       out.data_ptr(), part.data_ptr(), 4 * part.numel()))
            v.append(out[:, r % 16].clone())
        return torch.cat(v)

    stand = [row(r) for r in torch.randint(0, V, (8,)).tolist()]
    for T in (1, 5, 8):
        x = torch.randn(T, K, generator=g, device=dev) * norm
        for t in range(T):  # (towards a row, so that its logit stands out)
            x[t] += stand[t] * (30 * x[t].norm() / stand[t].norm() / K ** 0.5)
        q, ds = q8_1(x)
        full, got = torch.empty(T, V, device=dev), torch.empty(T, V, device=dev)
        ok(lib, lib.q27t_skinny_gg(GGUF[name][0], T, V, K, q.data_ptr(), ds.data_ptr(), w.data_ptr(), None, 0.0, full.data_ptr(), None, 0))
        margin = 0.5 * full.std(1).cpu() * (torch.arange(T) % 2)
        ok(lib, lib.nct_sift_gg(GGUF[name][0], w.data_ptr(), mem.data_ptr(), ws.data_ptr(), host.data_ptr(), x.data_ptr(), q.data_ptr(),
                                ds.data_ptr(), T, margin.data_ptr(), got.data_ptr()))
        kept = ~torch.isneginf(got)
        assert (kept | (full < full.amax(1, keepdim=True) - margin.to(dev)[:, None])).all()
        assert torch.equal(got[kept], full[kept])
        assert kept.sum(1).float().median() < V / 4


def test_expert_has_the_same_bits_everywhere(lib):
    """An expert (up, the activation function, down): the dense products, the CPU, a step's joined launch and, for the
    second matrix by columns, the other launches."""
    up, _ = make_weights(lib, W4, 4096, 768)
    down, _ = make_weights(lib, W4, 768, 4096)
    cols = torch.empty_like(down)
    ok(lib, lib.nct_mx_columns(768, 4096, down.data_ptr(), cols.data_ptr()))
    assert not torch.equal(cols, down)
    g = torch.Generator().manual_seed(5)
    for T, threads in ((1, 1), (3, 4), (8, 4), (32, 8)):
        x = (torch.randn(T, 768, generator=g) * 60 * torch.exp(torch.randn(T, 768, generator=g))).to(dev)
        q, e, _ = quant(lib, W4, x)
        mid = gemm(lib, W4, (q, e, q), up, 4096)
        r = 16 * torch.tanh(mid.double() / 16).clamp(min=0)
        assert (r > 1).float().mean() > 0.05  # (the values cover the function)
        mq = torch.empty(T, 4096, dtype=torch.uint8, device=dev)
        me = torch.empty(T, 128, dtype=torch.uint8, device=dev)
        ok(lib, lib.nct_relu2_i8(mid.data_ptr(), T, 4096, mq.data_ptr(), me.data_ptr()))
        scale = torch.exp2(me.double() - 127)[..., None]
        assert ((mq.reshape(T, -1, 32).to(torch.int8).double() * scale).reshape(T, -1) - r * r).abs().div(scale.expand(-1, -1, 32).reshape(T, -1)).max() < 1.01
        want = gemm(lib, W4, (mq, me, mq), down, 768).cpu()
        hu, hd, hq, he, y = up.cpu(), cols.cpu(), q.cpu(), e.cpu(), torch.empty(T, 768)
        ok(lib, lib.nct_cpu_expert(hu.data_ptr(), hd.data_ptr(), T, hq.data_ptr(), he.data_ptr(), y.data_ptr(), threads, 1))
        assert torch.equal(y, want)
        jq = torch.empty(10 * T, 4096, dtype=torch.uint8, device=dev)
        je = torch.empty(10 * T, 128, dtype=torch.uint8, device=dev)
        jy, y2 = torch.empty(10 * T, 768, device=dev), torch.empty(2, T, 768, device=dev)
        ok(lib, lib.nct_expert(up.data_ptr(), cols.data_ptr(), T, q.data_ptr(), e.data_ptr(), jq.data_ptr(), je.data_ptr(), jy.data_ptr(), y2.data_ptr(),
                               mq.data_ptr(), me.data_ptr()))
        at = torch.tensor([10 * t + t % 10 for t in range(T)], device=dev)
        assert torch.equal(jq[at], mq) and torch.equal(je[at], me)
        assert torch.equal(y2[0].cpu(), want) and torch.equal(y2[1].cpu(), want)
        assert torch.equal(jy[at].cpu(), want)


def test_read_norm(lib):
    T = 5
    h = torch.randn(T, 3, 3072, device=dev)
    w = torch.rand(3072, device=dev)
    read = torch.tensor([0.3, 0.9, 0.5])
    out = torch.empty(T, 3072, device=dev)
    ok(lib, lib.nct_read_norm(h.data_ptr(), T, read.data_ptr(), w.data_ptr(), out.data_ptr()))
    want = rms(torch.einsum("s,tsn->tn", read.to(dev), h), 1e-5) * w
    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kv", ["fp8", "fp8k_nvfp4v", "nvfp4"])
@pytest.mark.parametrize("chunks", [[300], [64, 1, 1, 200, 7], [2040, 5, 1, 1, 30], [2048, 1500, 1, 3, 100]])
def test_sparse_attention(lib, chunks, kv):
    """Positions in chunks against one reference pass: the selected cells, and the attention over them."""
    T = sum(chunks)
    g = torch.Generator().manual_seed(T)
    r = lambda *s: torch.randn(*s, generator=g).to(dev)  # noqa: E731
    qkv, ik, iq, iw = r(T, 4608), r(T, 128), r(T, 512), r(T, 16)
    nw, nb = r(128).abs(), r(128) * 0.1
    kv = q27lib.Engine.KV_TYPES[kv]
    page = lib.nct_kv_page_bytes(kv)
    assert page == 64 * {1: 645, 2: 421, 3: 533}[kv]
    qkv[5, 4352:4480] = 0  # (rows and blocks of zeros, of small values)
    qkv[6, 4096:4112], qkv[7, 4352:] = 0, qkv[7, 4352:] * 1e-6
    pt = torch.randperm((T + 63) // 64, generator=g).int().to(dev)
    pool = torch.zeros(((T + 63) // 64) * page, dtype=torch.uint8, device=dev)
    sel = torch.empty(T, 2048, dtype=torch.int32, device=dev)
    nsel = torch.empty(T, dtype=torch.int32, device=dev)
    out = torch.empty(T, 4096, device=dev)
    at = 0
    for n in chunks:
        pos = torch.tensor([at], dtype=torch.int32, device=dev)
        ws = torch.empty(lib.nct_mqa_ws_bytes(n, at + n), dtype=torch.uint8, device=dev)
        a = [t[at:at + n].contiguous() for t in (qkv, ik, iq, iw)]
        ok(lib, lib.nct_mqa(*(t.data_ptr() for t in a), nw.data_ptr(), nb.data_ptr(), n, pos.data_ptr(), pt.data_ptr(), at + n,
                            pool.data_ptr(), sel[at:].data_ptr(), nsel[at:].data_ptr(), ws.data_ptr(), out[at:].data_ptr(), kv))
        at += n
    k = (nvfp4_blocks if kv == 2 else lambda x: fp8_blocks(x, 128))(qkv[:, 4096:4352])
    v = (fp8_blocks(qkv[:, 4352:], 128) if kv == 1 else nvfp4_blocks(qkv[:, 4352:]))
    ikn = fp8_blocks(layer_norm(ik, nw, nb, 1e-6), 128)
    iqn = fp8_blocks(iq.reshape(T, 4, 128), 128)
    hidden = torch.ones(T, T, dtype=torch.bool, device=dev).triu(1)
    score = sum(torch.relu(iqn[:, h] @ ikn.T) * iw[:, h, None] for h in range(4)) * 512 ** -0.5
    if T > 2048:
        top = score.masked_fill(hidden, float("-inf")).topk(2048, -1).indices
        keep = torch.zeros_like(hidden).scatter_(1, top, True)
        nsel_want = torch.arange(1, T + 1, device=dev).clamp(max=2048)
        assert torch.equal(nsel, nsel_want.int())
        for t in (2047, 2048, T - 1):
            mine = torch.zeros(T, dtype=torch.bool, device=dev)
            mine[sel[t, :nsel[t]].long()] = True
            ref = keep[t] & ~hidden[t]
            assert (mine != ref).sum() <= 4  # (ties and last-bit differences at the threshold)
        mask = torch.zeros_like(hidden)
        for t in range(T):
            mask[t, sel[t, :nsel[t]].long()] = True
        hidden = ~mask
    q = qkv[:, :4096].reshape(T, 16, 256)
    a = torch.einsum("thd,ld->thl", q, k) / 16
    want = (a.masked_fill(hidden[:, None], float("-inf")).softmax(-1) @ v).reshape(T, 4096)
    torch.testing.assert_close(out, want, rtol=1e-4, atol=2e-5)


class FakeGdp:
    """The weights of one GDP block whose projections are slices of the input (reference/nemochonk/model.py's gdp)."""

    def __init__(self, w):
        self.w = w

    def kind(self, name):
        return "fp"

    def get(self, name, device="cpu"):
        return self.w[name.split(".", 2)[2]]


@pytest.mark.parametrize("chunks,chunked,tol", [([1] * 6 + [3, 16], False, 2e-4), ([64, 256, 100], True, 5e-2)])
def test_gdp(lib, chunks, chunked, tol):
    from nemochonk.weights import Config
    T, H = sum(chunks), 24
    g = torch.Generator().manual_seed(3)
    r = lambda *s: torch.randn(*s, generator=g).to(dev)  # noqa: E731
    x = torch.cat((r(T, 18432), r(T, 24) - 3, r(T, 72)), -1)  # q | k | v | gate | alpha | beta
    cw, a, dt, norm = r(16896, 4) * 0.5, -torch.exp(r(24)), r(24) - 2, r(1536).abs()
    cfg = Config(hidden=x.shape[1], blocks=[("gdp", None)], n_heads=16, head_dim=256, eps=1e-5, streams=3, gdp_heads=H,
                 gdp_k=128, gdp_v=64, gdp_updates=3, conv_k=4, idx_heads=4, idx_dim=128, idx_top_k=2048, idx_eps=1e-6,
                 n_experts=512, n_experts_used=10, expert_inter=4096, latent=768, routed_scale=3.16, clamp=16.0)
    eye = torch.eye(x.shape[1], device=dev)
    cut = lambda i, n: eye[i:i + n]  # noqa: E731
    fake = FakeGdp({"attn_q.weight": cut(0, 3072), "attn_k.weight": cut(3072, 9216), "attn_v.weight": cut(12288, 4608),
                    "attn_gate.weight": cut(16896, 1536), "ssm_alpha.weight": cut(18432, 24), "ssm_beta.weight": cut(18456, 72),
                    "ssm_conv1d.weight": cw, "ssm_a.weight": a, "ssm_dt.bias": dt, "ssm_norm.weight": norm,
                    "attn_output.weight": torch.eye(1536, device=dev)})
    fake.config = cfg
    st = SeqState()
    want = NemoChonkReference(fake, dev, act_quant=False).gdp(0, x, st)
    del eye, fake
    conv, ssm = torch.zeros(16896, 3, device=dev), torch.zeros(24, 128, 64, device=dev)
    out, at = torch.empty(T, 1536, device=dev), 0
    for n in chunks:
        buf = [torch.empty(3 * n, d, device=dev) for d in (3072, 3072, 1536, 24, 24, 1536)]
        ws = torch.empty(lib.nct_gdn_ws_bytes(n), dtype=torch.uint8, device=dev) if chunked else None
        qkvz, ab = x[at:at + n, :18432].contiguous(), x[at:at + n, 18432:].contiguous()
        ok(lib, lib.nct_gdp(qkvz.data_ptr(), ab.data_ptr(), cw.data_ptr(), a.data_ptr(), dt.data_ptr(), norm.data_ptr(), n, at,
                            conv.data_ptr(), ssm.data_ptr(), *(b.data_ptr() for b in buf), ws.data_ptr() if chunked else None,
                            out[at:].data_ptr()))
        at += n
    assert torch.equal(conv, st.conv[0])
    err = (out - want).norm(dim=-1) / want.norm(dim=-1)
    serr = (ssm - st.ssm[0]).norm() / st.ssm[0].norm()
    print(f"output error max {err.max():.2e} mean {err.mean():.2e}, state {serr:.2e}")
    assert err.max() < tol and serr < tol


def test_lookup_continues_tables_and_copies(lib):
    """The guesses of lookup.h: counters with a constant step, names in a cycle, plain repetitions; none without one."""
    lib.nct_lookup.argtypes = [P, ctypes.c_int, ctypes.c_int, P, P]
    table = {}
    inc = (pathlib.Path(__file__).resolve().parents[1] / "src/models/nemochonk/numbers.inc").read_text()
    ids = [int(x) for x in inc.split("\n", 1)[1].replace("\n", " ").split(",")]
    for n, at in ((1, 0), (2, 10), (3, 110)):
        for i in range(10**n):
            table[str(i).zfill(n)] = ids[at + i]

    def number(v):
        s = str(v)
        cut = len(s) % 3
        return [table[g] for g in ([s[:cut]] if cut else []) + [s[i:i + 3] for i in range(cut, len(s), 3)]]

    def row(i):  # 5000 .. 7000: tokens of words and separators
        return number(i) + [5000 + i % 3, 5010] + number(i * 7) + [5011, 5012, 5013 + i % 2]

    def guess(toks, most=15):
        src, out, sure = (ctypes.c_int32 * len(toks))(*toks), (ctypes.c_int32 * 64)(), ctypes.c_int32()
        n = lib.nct_lookup(src, len(toks), most, out, ctypes.byref(sure))
        return list(out[:n]), bool(sure.value)

    text = [t for i in range(80, 220) for t in row(i)]
    start = len([t for i in range(80, 100) for t in row(i)])
    for at in range(start, len(text) - 15):  # (wherever the step begins: in a number too, across 99 -> 100, 999 -> 1000)
        toks, sure = guess(text[:at])
        assert toks == text[at:at + 15] and sure, at
    once = list(range(6000, 6100))
    toks, sure = guess([1] + once + [7000] + once[:40])
    assert toks == once[40:55] and sure
    assert guess([1] + once)[0] == []
