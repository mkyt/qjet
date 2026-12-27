"""Muse Glimmer 1.5 30B (model_type muse_glimmer): the text model in plain PyTorch, the reference of libglimmer.

The forward, as SGLang's and vLLM's ports and llama.cpp's converter read the vendor's model:
  x = rmsnorm(embed[ids])                                  (weightless RMSNorm, no sqrt(hidden))
  per layer (Gemma 2 sandwich; the four norms are x/rms * (1 + w), eps 1e-5 before / 1e-8 after a sublayer):
    h = x + post_attention_layernorm(attn(input_layernorm(x)))
    x = h + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(h)))
  attn: q, k, v, gate = projections of the normed input (W4A16 NVFP4: BF16 activations);
        q, k per head: weightless RMSNorm (fp32); q *= qk_scale_factor; RoPE (neox, theta 5e5) on the sliding
        layers only (the global layers are NoPE); softmax(q.k / sqrt(128)) over keys at positions > q - 2048
        (sliding) or all (global), causal; o = attention * sigmoid(gate); out = o_proj(o)
  mlp:  down(silu(gate(x)) * up(x)), W4A4 NVFP4 (activations quantized with the static input_scale)
  logits = tanh(lm_head(x / rms * w_final) * output_multiplier / 20) * 20

Weights are dequantized per use in `dtype` on `device` (a layer at a time), so the 30B model runs on one GPU.
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from qwen27b.quant import dequant_nvfp4, quant_act_nvfp4, to_e4m3

LM = "model.language_model"


@dataclass
class GlimmerConfig:
    hidden: int
    inter: int
    layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    window: int
    rope_theta: float
    rope_layers: list  # True: sliding window + RoPE; False: global NoPE
    eps: float
    post_eps: float
    qk_scale: float
    out_mult: float
    softcap: float

    @classmethod
    def from_hf(cls, cfg: dict) -> "GlimmerConfig":
        t = cfg.get("text_config", cfg)
        rope = [bool(th) for th in t["layer_rope_theta"]]
        assert rope == [lt == "sliding_attention" for lt in t["layer_types"]], "RoPE layers are the sliding ones"
        return cls(hidden=t["hidden_size"], inter=t["intermediate_size"], layers=t["num_hidden_layers"],
                   n_heads=t["num_attention_heads"], n_kv_heads=t["num_key_value_heads"], head_dim=t["head_dim"],
                   vocab=t["vocab_size"], window=t["sliding_window"], rope_theta=t["rope_parameters"]["rope_theta"],
                   rope_layers=rope, eps=t["rms_norm_eps"], post_eps=t["post_norm_eps"],
                   qk_scale=t["qk_scale_factor"], out_mult=t["output_multiplier"],
                   softcap=t["final_logit_softcapping"])


def rms(x, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def rope_cos_sin(positions, head_dim, theta, device):
    inv = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / head_dim)
    f = positions.to(device=device, dtype=torch.float64)[:, None] * inv[None]  # [T, D/2]
    return f.cos().float(), f.sin().float()


def apply_rope(x, cos, sin):
    """neox (rotate_half) over the whole head: x [T, H, D]."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h].float(), x[..., h:].float()
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


@dataclass
class SeqState:
    pos: int = 0
    kv: dict = field(default_factory=dict)  # layer -> (K [L, Hkv, D], V [L, Hkv, D]) fp32, as stored


class GlimmerReference:
    """act_quant: quantize the MLP activations (W4A4) as the checkpoint is served; False gives the exact
    dequantized-weight model (logic checks). kv: "bf16" | "fp32" | "nvfp4" (the global layers only: 16-dim blocks,
    e4m3 scales, global scale 1, as trained; the sliding layers stay BF16) | "fp8"."""

    def __init__(self, ckpt, device="cuda", dtype=torch.float32, act_quant=True, kv="bf16"):
        self.ckpt = ckpt
        self.cfg = GlimmerConfig.from_hf(ckpt.config)
        self.device, self.dtype = torch.device(device), dtype
        self.act_quant = act_quant
        self.kv = kv
        self.attn_block = 256
        self._norms = {}

    # --- weights -------------------------------------------------------
    def _get(self, name):
        return self.ckpt.get(name, self.device)

    def _w(self, prefix):
        """Dequantized [out, in] weight (NVFP4) in self.dtype, and its input_scale (None for W4A16)."""
        w = dequant_nvfp4(self._get(f"{prefix}.weight"), self._get(f"{prefix}.weight_scale"),
                          self._get(f"{prefix}.weight_scale_2")).to(self.dtype)
        if hasattr(self.ckpt, "delta") and (d := self.ckpt.delta(prefix, self.device)) is not None:  # (LoraCheckpoint)
            w = w + d.to(self.dtype)
        s = self._get(f"{prefix}.input_scale") if f"{prefix}.input_scale" in self.ckpt else None
        return w, s

    def linear(self, prefix, x):
        w, s = self._w(prefix)
        if s is not None and self.act_quant:
            x = quant_act_nvfp4(x, s)
        elif s is None:
            x = x.to(torch.bfloat16)  # W4A16: BF16 activations
        return x.to(self.dtype) @ w.T

    def norm(self, name, x, eps, offset=True):
        if name not in self._norms:
            w = self._get(name).float()
            self._norms[name] = w + 1.0 if offset else w
        return (rms(x, eps) * self._norms[name]).to(torch.bfloat16).float()

    # --- layers ---------------------------------------------------------
    def _store(self, t, global_layer):
        if self.kv == "fp32":
            return t.float()
        if self.kv == "nvfp4" and global_layer:
            return quant_act_nvfp4(t.float(), torch.ones((), device=t.device))
        if self.kv == "fp8" and global_layer:
            return to_e4m3(t.float())
        return t.to(torch.bfloat16).float()

    def attn(self, i, x, st: SeqState, cos, sin):
        c, p = self.cfg, f"{LM}.layers.{i}.self_attn"
        T, H, Hkv, D = x.shape[0], c.n_heads, c.n_kv_heads, c.head_dim
        q = self.linear(f"{p}.q_proj", x).view(T, H, D)
        k = self.linear(f"{p}.k_proj", x).view(T, Hkv, D)
        v = self.linear(f"{p}.v_proj", x).view(T, Hkv, D)
        gate = self.linear(f"{p}.gate_proj", x)  # [T, H*D]
        q = rms(q, c.eps) * c.qk_scale
        k = rms(k, c.eps)
        sliding = c.rope_layers[i]
        if sliding:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        q = q.to(torch.bfloat16).float()
        k, v = self._store(k, not sliding), self._store(v, not sliding)
        if i in st.kv:
            k = torch.cat((st.kv[i][0], k))
            v = torch.cat((st.kv[i][1], v))
        st.kv[i] = (k, v)
        L = k.shape[0]
        rep = H // Hkv
        kf, vf = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        o = torch.empty(T, H, D, device=self.device)
        kpos = torch.arange(L, device=self.device)[None, :]
        for s in range(0, T, self.attn_block):
            e = min(s + self.attn_block, T)
            scores = torch.einsum("thd,lhd->htl", q[s:e], kf) / math.sqrt(D)
            qpos = torch.arange(L - T + s, L - T + e, device=self.device)[:, None]
            mask = kpos > qpos
            if sliding:
                mask = mask | (kpos <= qpos - c.window)
            scores = scores.masked_fill(mask, float("-inf"))
            o[s:e] = torch.einsum("htl,lhd->thd", scores.softmax(-1), vf)
        o = o.reshape(T, H * D) * torch.sigmoid(gate.float())
        return self.linear(f"{p}.o_proj", o)

    def mlp(self, i, x):
        p = f"{LM}.layers.{i}.mlp"
        g = self.linear(f"{p}.gate_proj", x).to(torch.bfloat16).float()  # (the vendor's engines: BF16 GEMM outputs)
        u = self.linear(f"{p}.up_proj", x).to(torch.bfloat16).float()
        return self.linear(f"{p}.down_proj", (F.silu(g) * u).to(torch.bfloat16).float())

    # --- whole model ------------------------------------------------------
    def embed(self, ids):
        ids = ids.to(self.device)
        p = f"{LM}.embed_tokens"
        if not hasattr(self, "_emb"):  # packed codes and scales stay packed on the device (1.6 GB)
            self._emb = (self._get(f"{p}.weight"), self._get(f"{p}.weight_scale"), self._get(f"{p}.weight_scale_2"))
        w, s, s2 = self._emb
        rows = dequant_nvfp4(w[ids], s[ids], s2).to(torch.bfloat16).float()
        return rms(rows, self.cfg.eps).to(torch.bfloat16).float()

    def logits(self, h, rows=32768):
        """h [T, hidden] (final-normed) -> softcapped logits [T, vocab] fp32; the head dequantized in row slices."""
        c = self.cfg
        if not hasattr(self, "_head"):
            self._head = (self._get("lm_head.weight"), self._get("lm_head.weight_scale"),
                          self._get("lm_head.weight_scale_2"))
        w, s, s2 = self._head
        x = h.to(torch.bfloat16).float()
        out = torch.empty(h.shape[0], c.vocab, device=self.device)
        for r in range(0, c.vocab, rows):
            out[:, r:r + rows] = x @ dequant_nvfp4(w[r:r + rows], s[r:r + rows], s2).T
        if hasattr(self.ckpt, "delta") and (d := self.ckpt.delta("lm_head", "cpu")) is not None:  # (LoraCheckpoint)
            for r in range(0, c.vocab, rows):
                out[:, r:r + rows] += x @ d[r:r + rows].to(self.device).T
        return torch.tanh(out * c.out_mult / c.softcap) * c.softcap

    def forward(self, ids, st: SeqState, all_logits=False, taps=(), return_hidden=False):
        """Runs ids [T] after the tokens in st; logits [T or 1, vocab] (fp32). taps: layer indices whose outputs
        (the residual after the layer) to return as well, as {layer: [T, hidden]} (the DFlash 2 context)."""
        c = self.cfg
        T = ids.shape[0]
        cos, sin = rope_cos_sin(torch.arange(st.pos, st.pos + T), c.head_dim, c.rope_theta, self.device)
        x = self.embed(ids)
        out_taps = {}
        for i in range(c.layers):
            pre = f"{LM}.layers.{i}"
            a = self.attn(i, self.norm(f"{pre}.input_layernorm.weight", x, c.eps), st, cos, sin)
            x = x + self.norm(f"{pre}.post_attention_layernorm.weight", a, c.post_eps)
            m = self.mlp(i, self.norm(f"{pre}.pre_feedforward_layernorm.weight", x, c.eps))
            x = x + self.norm(f"{pre}.post_feedforward_layernorm.weight", m, c.post_eps)
            if i in taps:
                out_taps[i] = x.clone()
        st.pos += T
        h = x if all_logits else x[-1:]
        h = self.norm(f"{LM}.norm.weight", h, c.eps, offset=False)
        out = h if return_hidden else self.logits(h)
        return (out, out_taps) if taps else out
