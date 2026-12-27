"""LoRA adapters at run time (lora.cu): out += B (A x) for every form of the activations."""

import pytest
import torch

from q27lib import call, lib
from test_gemm import fp4_operand, rel_err

dev = "cuda"
FLOAT, BF16, FP4, FP8, Q8_1, FP4X2 = range(6)


def activations(kind, T, K):
    """Arguments of q27t_lora for random activations, and their fp32 values."""
    sf = ds = rows = None
    scale, row2 = 1.0, 0
    if kind == FLOAT:
        x = v = torch.randn(T, K, device=dev)
    elif kind == BF16:
        x = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
        v = x.float()
    elif kind == FP4:  # two terms, a scale per row
        x, s, v = fp4_operand(2 * T, K, 1.0)
        sf = torch.zeros(lib().q27t_sf_bytes(2 * T, K // 16), dtype=torch.uint8, device=dev)
        call("q27t_swizzle_sf", s.view(torch.uint8).to(dev), 2 * T, K // 16, sf)
        rows, scale, row2 = torch.rand(T, device=dev) + 0.5, 0.3, T
        v = (v[:T] + v[T:]).to(dev) * scale * rows[:, None]
        x = x.to(dev)
    elif kind == FP4X2:  # rows 2 t + term, the scale factors row-major
        x, s, v = fp4_operand(2 * T, K, 1.0)
        x, sf, scale = x.to(dev), s.view(torch.uint8).to(dev), 0.3
        v = (v[0::2] + v[1::2]).to(dev) * scale
    elif kind == FP8:
        f = torch.randn(T, K, device=dev).to(torch.float8_e4m3fn)
        rows, scale = torch.rand(T, device=dev) + 0.5, 0.7
        x, v = f.view(torch.uint8), f.float() * scale * rows[:, None]
    else:
        x = torch.randint(-127, 128, (T, K), device=dev, dtype=torch.int8)
        ds = torch.rand(T, K // 32, 2, device=dev)
        v = x.float() * ds[..., 0].repeat_interleave(32, -1)
    return x, sf, ds, rows, scale, row2, v


def run(kind, T, K, N, rb, first, r, act, a, b, out):
    x, sf, ds, rows, scale, row2 = act
    nbytes = T * rb * 4 + 1024 + 512 * (K + rb) * 2
    ws = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    call("q27t_lora", kind, T, K, N, rb, first, r, a, b, x, sf, ds, rows, scale, row2, out.shape[1], ws, nbytes,
         out)


@pytest.mark.parametrize("kind", [FLOAT, BF16, FP4, FP8, Q8_1, FP4X2])
@pytest.mark.parametrize("T", [1, 5, 33, 700])
@pytest.mark.parametrize("K,N,rb,first,r", [(5120, 17408, 16, 0, 16), (17408, 5120, 8, 0, 8), (5120, 384, 48, 16, 24)])
def test_lora(kind, T, K, N, rb, first, r):
    torch.manual_seed(0)
    *act, v = activations(kind, T, K)
    a = torch.randn(rb, K, device=dev, dtype=torch.bfloat16)
    b = torch.zeros(N, rb, device=dev, dtype=torch.bfloat16)
    b[:, first:first + r] = torch.randn(N, r, device=dev, dtype=torch.bfloat16)  # (the other ranks: zero, as planned)
    base = torch.randn(T, N, device=dev)
    want = base.double() + (v.double() @ a.double().T) @ b.double().T
    out = base.clone()
    run(kind, T, K, N, rb, first, r, act, a, b, out)
    assert rel_err(out.double(), want) < (1e-5 if T <= 64 else 6e-3)  # (tensor cores: x and A x rounded to BF16)
    if T == 33:  # a row's result does not depend on the others
        one = base[:1].clone()
        if kind == FP4:
            return  # (the second term's rows start at T)
        run(kind, 1, K, N, rb, first, r, act, a, b, one)
        assert torch.equal(one, out[:1])
