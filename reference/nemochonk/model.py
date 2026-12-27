"""Reference forward pass of NemoChonk Nano 95B A7B (Mistral 5 Nano; text), for correctness tests and golden data.

Plain PyTorch, fp32, written for clarity: weights are decoded as each layer runs, only the routed experts a call uses.

- The residual is 3 streams of 3072. A sublayer reads their weighted sum (normed) and writes
  mix @ streams + write * update: the factors are constants of the layer.
- GDP (Gated DeltaProduct): a delta-rule linear attention whose token makes 3 Householder updates; the decay comes
  before the first, the read after the last. So T tokens are 3T steps of the gated delta rule.
- MQA: 16 query heads over one key / value head, no positions; an indexer (4 heads of 128, FP8 keys) picks the 2048
  cells each token attends.
- MoE: 512 experts, sigmoid scores (a bias takes part in the choice only), the top 10 normalized and scaled, in a
  latent of 768; the router and the experts read the residual from before the block's mixer wrote to it, the
  shared expert from after.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from qwen27b.model import gated_delta_chunked, l2norm
from qwen27b.quant import quant_act_q8_1, to_e4m3


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def layer_norm(x, w, b, eps):
    x = x - x.mean(-1, keepdim=True)
    return rms(x, eps) * w + b


def pow2_scale(amax):
    """The smallest power of two >= amax / 448 (0 for 0)."""
    s = amax / 448.0
    m, e = torch.frexp(s)
    e = torch.where(m == 0.5, e - 1, e)
    return torch.where(s == 0, torch.zeros_like(s), torch.ldexp(torch.ones_like(s), e))


def fp8_blocks(x, block):
    """[..., n] rounded to E4M3 under a power-of-two scale per `block` values: MXFP8, the FP8 KV and indexer rows."""
    g = x.reshape(*x.shape[:-1], -1, block)
    s = pow2_scale(g.abs().amax(-1, keepdim=True))
    q = to_e4m3(g / torch.where(s == 0, torch.ones_like(s), s))
    return (q * s).reshape(x.shape)


def nvfp4_blocks(x):
    """x as the engine's NVFP4 KV rows (engine/src/models/nemochonk/ops_dev.cuh): a power-of-two scale per 128 values,
    under it E2M1 values with an E4M3 scale per 16."""
    g = x.reshape(-1, 128)
    s = pow2_scale(g.abs().amax(-1, keepdim=True))
    b = (g / torch.where(s == 0, torch.ones_like(s), s)).reshape(-1, 8, 16)
    amax = b.abs().amax(-1, keepdim=True) / 6
    e = torch.floor(torch.log2(amax.clamp(min=2.0**-6)))
    scale = torch.round(amax / 2.0**(e - 3)) * 2.0**(e - 3)
    c = torch.where(scale > 0, b / scale.where(scale > 0, 1), 0).clamp(-6, 6)
    ce = torch.floor(torch.log2(c.abs().clamp(min=1)))
    return (torch.round(c / 2.0**(ce - 1)) * 2.0**(ce - 1) * scale * s[..., None]).reshape(x.shape)


@dataclass
class SeqState:
    pos: int = 0
    kv: dict = field(default_factory=dict)    # MQA block -> (K [L, D], V [L, D])
    idx: dict = field(default_factory=dict)   # MQA block -> indexer keys [L, idx_dim]
    conv: dict = field(default_factory=dict)  # GDP block -> [channels, conv_k - 1]
    ssm: dict = field(default_factory=dict)   # GDP block -> [heads, dk, dv]


class NemoChonkReference:
    def __init__(self, weights, device="cpu", act_quant=True, kv_dtype="fp8", idx_fp8=True):
        self.ck, self.cfg = weights, weights.config
        self.device = torch.device(device)
        self.act_quant = act_quant
        self.kv_dtype = kv_dtype  # "fp8" (the release's rows) | "nvfp4" | "fp8k_nvfp4v" | "f16" (llama.cpp's default) | "bf16" | "fp32"
        self.idx_fp8 = idx_fp8    # the indexer's queries and keys in FP8 (the release); False: as computed (llama.cpp)
        self.block = 512          # queries per attention block

    def w(self, name):
        return self.ck.get(name, self.device)

    def act(self, name, x):
        kind = self.ck.kind(name) if self.act_quant else "fp"
        return quant_act_q8_1(x) if kind == "q8_1" else fp8_blocks(x, 32) if kind == "mxfp8" else x

    def mm(self, name, x):
        return self.act(name, x) @ self.w(name).T

    def store(self, x, key):
        if self.kv_dtype == "nvfp4" or (self.kv_dtype == "fp8k_nvfp4v" and not key):
            return nvfp4_blocks(x)
        if self.kv_dtype in ("fp8", "fp8k_nvfp4v"):
            return fp8_blocks(x, 128)
        return x.to({"f16": torch.float16, "bf16": torch.bfloat16}.get(self.kv_dtype, torch.float32)).float()

    def relu2(self, x):
        c = self.cfg.clamp
        return torch.relu(c * torch.tanh(x / c)).square()

    # --- residual ports
    def read(self, h, port, norm):
        return rms(torch.einsum("s,tsn->tn", self.w(port), h), self.cfg.eps) * self.w(norm)

    def write(self, h, pre, y):
        return torch.einsum("rs,tsn->trn", self.w(pre + "_mix.weight"), h) + self.w(pre + "_write.weight")[:, None] * y[:, None]

    # --- mixers
    def gdp(self, i, x, st):
        c, p, T = self.cfg, f"blk.{i}.", x.shape[0]
        H, R, dk, dv = c.gdp_heads, c.gdp_updates, c.gdp_k, c.gdp_v
        qkv = torch.cat([self.mm(p + n, x) for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight")], -1)
        C = qkv.shape[1]
        prev = st.conv.get(i, torch.zeros(C, c.conv_k - 1, device=self.device))
        seq = torch.cat((prev, qkv.T), -1)
        st.conv[i] = seq[:, -(c.conv_k - 1):].clone()
        cw = self.w(p + "ssm_conv1d.weight").reshape(C, c.conv_k)
        conv = F.silu(F.conv1d(seq[None], cw[:, None], groups=C)[0]).T
        q, k, v = conv.split([H * dk, R * H * dk, R * H * dv], -1)
        q = l2norm(q.reshape(T, H, dk)) * dk ** -0.5
        k = l2norm(k.reshape(T * R, H, dk))
        v = v.reshape(T * R, H, dv)
        beta = torch.sigmoid(self.mm(p + "ssm_beta.weight", x)).reshape(T * R, H)
        g = F.softplus(self.mm(p + "ssm_alpha.weight", x) + self.w(p + "ssm_dt.bias")) * self.w(p + "ssm_a.weight")
        steps_q = torch.zeros(T * R, H, dk, device=self.device)
        steps_q[R - 1::R] = q
        steps_g = torch.zeros(T * R, H, device=self.device)
        steps_g[::R] = g
        S0 = st.ssm.get(i, torch.zeros(H, dk, dv, device=self.device))
        o, st.ssm[i] = gated_delta_chunked(steps_q, k, v, steps_g, beta, S0, chunk=32 * R)
        o = o[R - 1::R] * F.silu(self.mm(p + "attn_gate.weight", x)).reshape(T, H, dv)
        return self.mm(p + "attn_output.weight", rms(o, c.eps).reshape(T, H * dv) * self.w(p + "ssm_norm.weight"))

    def mqa(self, i, x, st):
        c, p, T = self.cfg, f"blk.{i}.", x.shape[0]
        H, D = c.n_heads, c.head_dim
        q = self.mm(p + "attn_q.weight", x).reshape(T, H, D)
        k, v = self.store(self.mm(p + "attn_k.weight", x), True), self.store(self.mm(p + "attn_v.weight", x), False)
        ik = layer_norm(self.mm(p + "indexer.attn_k.weight", x), self.w(p + "indexer.k_norm.weight"),
                        self.w(p + "indexer.k_norm.bias"), c.idx_eps)
        iq = layer_norm(x, self.w(p + "indexer.q_norm.weight"), self.w(p + "indexer.q_norm.bias"), c.idx_eps)
        iq = self.mm(p + "indexer.attn_q_b.weight", iq).reshape(T, c.idx_heads, c.idx_dim)
        iw = self.mm(p + "indexer.proj.weight", x) * (c.idx_heads * c.idx_dim) ** -0.5
        if self.idx_fp8:
            ik, iq = fp8_blocks(ik, c.idx_dim), fp8_blocks(iq, c.idx_dim)
        if i in st.kv:
            k, v = torch.cat((st.kv[i][0], k)), torch.cat((st.kv[i][1], v))
            ik = torch.cat((st.idx[i], ik))
        st.kv[i], st.idx[i] = (k, v), ik
        L = k.shape[0]
        out = torch.empty(T, H, D, device=self.device)
        for s in range(0, T, self.block):
            e = min(s + self.block, T)
            hidden = torch.arange(L, device=self.device)[None] > torch.arange(L - T + s, L - T + e, device=self.device)[:, None]
            if L > c.idx_top_k:
                score = torch.zeros(e - s, L, device=self.device)
                for h in range(c.idx_heads):
                    score += torch.relu(iq[s:e, h] @ ik.T) * iw[s:e, h, None]
                top = score.masked_fill(hidden, float("-inf")).topk(c.idx_top_k, -1).indices
                hidden = hidden | torch.ones_like(hidden).scatter_(1, top, False)
            a = torch.einsum("thd,ld->thl", q[s:e], k) * D ** -0.5
            out[s:e] = a.masked_fill(hidden[:, None], float("-inf")).softmax(-1) @ v
        return self.mm(p + "attn_output.weight", out.reshape(T, H * D))

    # --- feed-forward
    def mlp(self, up, down, x):
        return self.mm(down, self.relu2(self.mm(up, x)))

    def routed(self, i, x):
        c, p = self.cfg, f"blk.{i}."
        score = torch.sigmoid(x @ self.w(p + "ffn_gate_inp.weight").T)
        pick = (score + self.w(p + "exp_probs_b.bias")).topk(c.n_experts_used, -1).indices
        wt = score.gather(1, pick)
        wt = wt / wt.sum(-1, keepdim=True) * c.routed_scale
        lat = self.mm(p + "ffn_latent_down.weight", x)
        up, down = p + "ffn_up_exps.weight", p + "ffn_down_exps.weight"
        xa = self.act(up, lat)
        out = torch.zeros_like(lat)
        for e in pick.unique().tolist():
            t, slot = (pick == e).nonzero(as_tuple=True)
            y = self.relu2(xa[t] @ self.ck.expert(up, e, self.device).T)
            out.index_add_(0, t, (self.act(down, y) @ self.ck.expert(down, e, self.device).T) * wt[t, slot, None])
        return self.mm(p + "ffn_latent_up.weight", rms(out, c.eps) * self.w(p + "ffn_routed_norm.weight"))

    # --- whole model
    def layer(self, i, h, st):
        """Block i on the streams h [T, 3, hidden]."""
        (mixer, ff), p = self.cfg.blocks[i], f"blk.{i}."
        routed = self.read(h, p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight") if ff == "moe" else None
        x = self.read(h, p + "hc_attn_read.weight", p + "attn_norm.weight")
        h = self.write(h, p + "hc_attn", self.gdp(i, x, st) if mixer == "gdp" else self.mqa(i, x, st))
        if ff is None:
            return h
        x = self.read(h, p + "hc_ffn_read.weight", p + "ffn_norm.weight")
        if ff == "moe":
            y = self.mlp(p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight", x) + self.routed(i, routed)
        else:
            y = self.mlp(p + "ffn_up.weight", p + "ffn_down.weight", x)
        return self.write(h, p + "hc_ffn", y)

    def forward(self, ids, st, all_logits=False, return_hidden=False, layers=None):
        """Runs ids after the tokens in st: logits [T or 1, vocab], the lm_head's input with return_hidden, or with
        layers = n the streams [T, 3, hidden] after n blocks."""
        ids = torch.as_tensor(ids, dtype=torch.int64)
        h = self.ck.rows("token_embd.weight", ids.numpy(), self.device)[:, None].repeat(1, self.cfg.streams, 1)
        for i in range(len(self.cfg.blocks[:layers])):
            h = self.layer(i, h, st)
        st.pos += len(ids)
        if layers is not None:
            return h
        x = self.read(h if all_logits else h[-1:], "hc_head_read.weight", "output_norm.weight")
        return x if return_hidden else self.lm_head(x)

    def lm_head(self, x):
        return self.mm("output.weight", x)
