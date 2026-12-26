"""NemoChonk reference (reference/nemochonk): the formats and the GDP recurrence against their definitions (no weights),
and the release against a GGUF made from it.

    pytest tests/test_nemochonk.py
    NEMOCHONK_RELEASE=<dir> NEMOCHONK_GGUF=<MXFP4 .gguf> pytest tests/test_nemochonk.py   # also the two weight readers
"""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nemochonk.model import NemoChonkReference, SeqState, fp8_blocks, pow2_scale
from nemochonk.weights import Config, _mxfp4_blocks, open_weights, unpack_mxfp4


def test_pow2_scale_is_the_least_power_of_two():
    a = torch.tensor([0.0, 448.0, 448.1, 224.0, 1.0, 3.5, 1e-3])
    s = pow2_scale(a)
    assert s[0] == 0 and s[1] == 1 and s[2] == 2 and s[3] == 0.5
    assert torch.all(s[1:] * 448 >= a[1:]) and torch.all(s[1:] * 224 < a[1:])


def test_fp8_blocks_error_and_fixed_points():
    x = torch.randn(4, 128, generator=torch.Generator().manual_seed(0))
    y = fp8_blocks(x, 32)
    assert ((y - x).abs() <= x.abs() / 16 + 1e-4).all()
    assert torch.equal(fp8_blocks(y, 32), y)


def test_mxfp4_layouts_hold_the_same_values():
    g = torch.Generator().manual_seed(1)
    v = torch.randint(0, 16, (3, 64), generator=g, dtype=torch.uint8)
    sc = torch.randint(120, 134, (3, 2), generator=g, dtype=torch.uint8)
    release = v[:, 0::2] | (v[:, 1::2] << 4)
    b = v.reshape(3, 2, 32)
    ggml = torch.cat((sc[..., None], b[..., :16] | (b[..., 16:] << 4)), -1).reshape(3, 34)
    assert torch.equal(unpack_mxfp4(release, sc), _mxfp4_blocks(ggml))


class Synthetic:
    """Random weights of one small GDP block."""

    def __init__(self):
        self.config = Config(hidden=32, blocks=[("gdp", None)], n_heads=2, head_dim=8, eps=1e-5, streams=3, gdp_heads=2, gdp_k=8,
                             gdp_v=4, gdp_updates=3, conv_k=4, idx_heads=2, idx_dim=8, idx_top_k=4, idx_eps=1e-6, n_experts=4,
                             n_experts_used=2, expert_inter=16, latent=8, routed_scale=1.0, clamp=16.0)
        g = torch.Generator().manual_seed(2)
        r = lambda *s: torch.randn(*s, generator=g) * 0.3  # noqa: E731
        C = 2 * (8 + 3 * (8 + 4))
        self.t = {"attn_q.weight": r(16, 32), "attn_k.weight": r(48, 32), "attn_v.weight": r(24, 32), "attn_gate.weight": r(8, 32),
                  "attn_output.weight": r(32, 8), "ssm_conv1d.weight": r(C, 4), "ssm_beta.weight": r(6, 32), "ssm_alpha.weight": r(2, 32),
                  "ssm_dt.bias": r(2), "ssm_a.weight": -r(2).exp(), "ssm_norm.weight": r(8) + 1}

    def kind(self, name):
        return "fp"

    def get(self, name, device="cpu"):
        return self.t[name.split(".", 2)[2]]


def test_gdp_is_three_householder_updates_per_token():
    ck = Synthetic()
    ref, t, T = NemoChonkReference(ck), ck.t, 70
    x = torch.randn(T, 32, generator=torch.Generator().manual_seed(3))
    st = SeqState()
    got = torch.cat((ref.gdp(0, x[:41], st), ref.gdp(0, x[41:42], st), ref.gdp(0, x[42:], st)))  # (state across calls)

    raw = torch.cat([x @ t[n].T for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight")], -1)
    pad = torch.cat((torch.zeros(3, raw.shape[1]), raw))
    conv = F.silu(sum(pad[j:j + T] * t["ssm_conv1d.weight"][:, j] for j in range(4)))
    n2 = lambda a: a / (a.square().sum(-1, keepdim=True) + 1e-6).sqrt()  # noqa: E731
    beta = torch.sigmoid(x @ t["ssm_beta.weight"].T)
    dec = torch.exp(t["ssm_a.weight"] * F.softplus(x @ t["ssm_alpha.weight"].T + t["ssm_dt.bias"]))
    out = torch.empty(T, 2, 4)
    for h in range(2):
        S = torch.zeros(4, 8)
        for i in range(T):
            S = S * dec[i, h]
            for u in range(3):
                k = n2(conv[i, 16 + (2 * u + h) * 8:][:8])
                v = conv[i, 64 + (2 * u + h) * 4:][:4]
                S = S + beta[i, 2 * u + h] * torch.outer(v - S @ k, k)
            out[i, h] = S @ n2(conv[i, 8 * h:8 * h + 8]) / 8 ** 0.5
    y = out * F.silu((x @ t["attn_gate.weight"].T).reshape(T, 2, 4))
    y = y / (y.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    want = (y.reshape(T, 8) * t["ssm_norm.weight"]) @ t["attn_output.weight"].T
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not (os.environ.get("NEMOCHONK_RELEASE") and os.environ.get("NEMOCHONK_GGUF")), reason="needs the weights")
def test_release_and_gguf_readers_agree():
    a, b = open_weights(os.environ["NEMOCHONK_RELEASE"]), open_weights(os.environ["NEMOCHONK_GGUF"])
    assert SimpleNamespace(**vars(a.config)).blocks == b.config.blocks and a.config.hidden == b.config.hidden
    for i in (0, 3, 4, 39):
        for n in (n for n in b.where if n.startswith(f"blk.{i}.") and "_exps" not in n):
            x, y = a.get(n), b.get(n)
            assert (x.reshape(y.shape) - y).abs().max() <= 0.04 * y.abs().max() + 1e-6, n
    for e in (0, 511):
        for n in ("blk.4.ffn_up_exps.weight", "blk.4.ffn_down_exps.weight"):
            assert torch.equal(a.expert(n, e), b.expert(n, e)), n
