"""Muse Glimmer's vision tower in PyTorch, as transformers' modeling_muse_glimmer.py computes it (BF16 modules, the
residual stream in BF16) with the checkpoint's MXFP8 / NVFP4 matrices dequantized to BF16 (exact). The reference for
engine/src/models/glimmer/vision.cu (PU-17).

    v = GlimmerVision(ckpt)                 # reference.qwen27b.weights-style checkpoint (get(name, device))
    rows = v.encode([rgb])                  # rgb: [28 gh][28 gw][3] uint8 numpy arrays of one size -> [n gh gw][6656]
"""

import math

import torch
import torch.nn.functional as F

from qwen27b.quant import dequant_nvfp4

T = "model.vision_tower"
HIDDEN, HEADS, HEAD_DIM, LAYERS, PATCH, MERGE, POS_SIDE, WINDOW = 1536, 16, 96, 50, 14, 2, 32, 32
ROPE_THETA, EPS_LN, EPS_RMS = 10000.0, 1e-5, 1e-5


def is_full(i):
    return i % 4 == 3 or i == LAYERS - 1


def patches(rgb, mean=(0.5,) * 3, std=(0.5,) * 3, rgb2=None):
    """The processor's pixel_values [gh * gw][1176] (fp32) of a resized image [h][w][3] uint8 (rgb2: a video's second
    frame of the temporal patch; None: rgb again): (v / 255 - mean) / std, patches row-major, (t, c, y, x)."""
    out = []
    for frame in (rgb, rgb if rgb2 is None else rgb2):
        x = torch.as_tensor(frame).float()
        x = (x * (1 / 255) - torch.tensor(mean)) / torch.tensor(std)
        h, w = x.shape[:2]
        gh, gw = h // PATCH, w // PATCH
        out.append(x.permute(2, 0, 1).reshape(3, gh, PATCH, gw, PATCH).permute(1, 3, 0, 2, 4).reshape(gh * gw, -1))
    return torch.cat(out, 1)


def window_index(gh, gw):
    """The window order of one frame's patches (32 x 32 windows row-major, patches row-major inside) and the windows'
    bounds."""
    idx = torch.arange(gh * gw).view(gh, gw)
    order, bounds = [], [0]
    for wy in range(0, gh, WINDOW):
        for wx in range(0, gw, WINDOW):
            part = idx[wy:wy + WINDOW, wx:wx + WINDOW].reshape(-1)
            order.append(part)
            bounds.append(bounds[-1] + part.numel())
    return torch.cat(order), bounds


class GlimmerVision:
    def __init__(self, ckpt, device="cuda", dtype=torch.bfloat16):
        """dtype: the modules' and the residual stream's type (BF16 as transformers; float32 to judge the BF16 drift)."""
        self.ckpt, self.device, self.dt = ckpt, torch.device(device), dtype

    def _get(self, name):
        return self.ckpt.get(name, self.device)

    def _w(self, prefix):
        """The [out][in] weight of a linear in BF16 (MXFP8, NVFP4 or BF16 in the checkpoint)."""
        w = self._get(prefix + ".weight")
        if f"{prefix}.weight_scale_inv" in self.ckpt:  # MXFP8: e4m3 * 2^(e8m0 - 127) per 32 inputs
            s = self._get(prefix + ".weight_scale_inv").to(torch.int32)
            sc = torch.exp2(s.float() - 127.0).repeat_interleave(32, dim=-1)
            return (w.view(torch.float8_e4m3fn).float() * sc).to(self.dt)
        if f"{prefix}.weight_scale" in self.ckpt:
            return dequant_nvfp4(w, self._get(prefix + ".weight_scale"), self._get(prefix + ".weight_scale_2")).to(
                self.dt)
        return w.to(self.dt)

    def _linear(self, prefix, x, bias=True):
        b = self._get(prefix + ".bias").to(self.dt) if bias else None
        return F.linear(x, self._w(prefix), b)

    def _ln(self, prefix, x):
        return F.layer_norm(x, (HIDDEN,), self._get(prefix + ".weight").to(self.dt),
                            self._get(prefix + ".bias").to(self.dt), EPS_LN)

    def _pos_embed(self, gh, gw):
        """The position table resampled to gh x gw (bilinear, align_corners false, zero padding), [gh * gw][1536]."""
        table = self._get(f"{T}.patch_embedder.position_embedding_table.weight").to(self.dt)

        def taps(n):
            src = (torch.arange(n, dtype=torch.float32) + 0.5) * POS_SIDE / n - 0.5
            f = torch.floor(src)
            raw = f.long()[:, None] + torch.arange(2)
            w = (1 - (src[:, None] - f[:, None] - torch.arange(2)).abs()).clamp(min=0)
            w = w * ((raw >= 0) & (raw <= POS_SIDE - 1))
            return raw.clamp(0, POS_SIDE - 1), w

        ht, hw = taps(gh)
        wt, ww = taps(gw)
        idx = (ht[:, None, :, None] * POS_SIDE + wt[None, :, None, :]).reshape(gh * gw, 4).to(self.device)
        wts = (hw[:, None, :, None] * ww[None, :, None, :]).reshape(gh * gw, 4).to(self.device)
        return (table[idx] * wts[:, :, None]).sum(1)  # (BF16 * fp32 -> fp32)

    def _rope(self, gh, gw, order):
        inv = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM // 2, 2, dtype=torch.float32) / (HEAD_DIM // 2)))
        hh, ww = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
        pos = torch.stack([ww.reshape(-1), hh.reshape(-1)], -1)[order] + 1  # (w, h) + 1
        f = pos.float()[:, :, None] * inv
        f = torch.cat([f[:, 0], f[:, 1]], -1)
        f = torch.cat([f, f], -1).to(self.device)
        return f.cos().to(self.dt), f.sin().to(self.dt)

    @torch.no_grad()
    def tower(self, pv, n, gh, gw, pool=1):
        """The tower's output after ln_post, folded: [n * gh * gw / 4][6144] BF16 (pv: n frames' pixel_values). pool 2
        (a video): ln_post's rows averaged over 2 x 2 patches (FP32 mean, rounded) before the fold, as SGLang's and
        vLLM's _pool_video_features (the checkpoint's video_compression_ratio 4; transformers does not pool)."""
        pi = gh * gw
        x = F.linear(pv.to(self.device, self.dt), self._w(f"{T}.patch_embedder.patch_embedding"))
        x = x + self._pos_embed(gh, gw).repeat(n, 1).to(self.dt)
        x = self._ln(f"{T}.ln_pre", x)
        o1, wb = window_index(gh, gw)
        order = torch.cat([o1 + f * pi for f in range(n)])
        wins = [b + f * pi for f in range(n) for b in wb[:-1]] + [n * pi]
        frames = [f * pi for f in range(n + 1)]
        x = x[order.to(self.device)]
        cos, sin = self._rope(gh, gw, o1.repeat(n))
        cos, sin = cos[:, None].float(), sin[:, None].float()

        def rot(t):
            t1, t2 = t[..., :HEAD_DIM // 2], t[..., HEAD_DIM // 2:]
            return (t.float() * cos + torch.cat([-t2, t1], -1).float() * sin).to(self.dt)

        for i in range(LAYERS):
            p = f"{T}.layers.{i}"
            h = self._ln(p + ".norm1", x)
            P = h.shape[0]
            q = rot(self._linear(p + ".attn.q_proj", h).view(P, HEADS, HEAD_DIM))
            k = rot(self._linear(p + ".attn.k_proj", h).view(P, HEADS, HEAD_DIM))
            v = self._linear(p + ".attn.v_proj", h).view(P, HEADS, HEAD_DIM)
            bounds = frames if is_full(i) else wins
            outs = []
            for a, b in zip(bounds[:-1], bounds[1:]):
                if b == a:
                    continue
                qs, ks, vs = (t[a:b].transpose(0, 1)[None] for t in (q, k, v))
                outs.append(F.scaled_dot_product_attention(qs, ks, vs)[0].transpose(0, 1).reshape(b - a, HIDDEN))
            x = x + self._linear(p + ".attn.proj", torch.cat(outs))
            h = self._ln(p + ".norm2", x)
            h = F.gelu(self._linear(p + ".mlp.fc1", h))
            x = x + self._linear(p + ".mlp.fc2", h)
        x = x[torch.argsort(order).to(self.device)]
        x = self._ln(f"{T}.ln_post", x)
        if pool > 1:
            x = x.view(n, gh // pool, pool, gw // pool, pool, HIDDEN).float().mean((2, 4)).to(self.dt).reshape(-1, HIDDEN)
            gh, gw, pi = gh // pool, gw // pool, pi // (pool * pool)
        # fold 2x2 blocks: element c * 4 + k of block patch k
        perm = torch.arange(pi).view(gh // MERGE, MERGE, gw // MERGE, MERGE).permute(0, 2, 1, 3).reshape(-1)
        perm = torch.cat([perm + f * pi for f in range(n)]).to(self.device)
        return x[perm].view(-1, MERGE * MERGE, HIDDEN).permute(0, 2, 1).reshape(-1, HIDDEN * MERGE * MERGE)

    @torch.no_grad()
    def encode(self, frames, rgb2=None, pool=1):
        """The language model's embedding rows [n * gh * gw / 4 / pool^2][6656] BF16 of frames (resized images of one
        size, [28 gh][28 gw][3] uint8 each; rgb2: their second frames, videos, with pool 2)."""
        h, w = frames[0].shape[:2]
        gh, gw = h // PATCH, w // PATCH
        pv = torch.cat([patches(f, rgb2=None if rgb2 is None else rgb2[i]) for i, f in enumerate(frames)])
        y = self.tower(pv, len(frames), gh, gw, pool)
        y = F.gelu(F.linear(y, self._w("model.vision_adapter.fc1")))
        y = F.gelu(F.linear(y, self._w("model.vision_adapter.fc2")))
        y = F.linear(y, self._w("model.vision_projection")).float()
        return (y * torch.pow(y.pow(2).mean(-1, keepdim=True) + EPS_RMS, -0.5)).to(self.dt)
