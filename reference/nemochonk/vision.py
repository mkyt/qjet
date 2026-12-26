"""NemoChonk's vision tower (Pixtral's) in PyTorch: the reference of engine/src/models/nemochonk/vision.cu.

An image is resized to a grid of 28 x 28 pixel cells (mistral_common 2.0: at most 1540 pixels a side, cv2.INTER_AREA on
float pixels) and normalized; its 14 x 14 patches run through 30 pre-RMSNorm blocks (full attention with a 2D RoPE, SiLU
GLU); an RMSNorm, the 2 x 2 patches of a cell merged, and the adapter give a row of the language model per cell.
"""

import torch
import torch.nn.functional as F

PATCH, HEADS, LAYERS, EPS = 14, 16, 30, 1e-5
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def grid(width, height, max_side=1540, cell=28):
    """(rows, columns) of cells of an image."""
    r = max(height / max_side, width / max_side)
    if r > 1:
        width, height = max(round(width / r), 1), max(round(height / r), 1)
    return (height - 1) // cell + 1, (width - 1) // cell + 1


def rms(x, w):
    return x / torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS).to(x.dtype) * w


def rope(gh, gw, dim):
    f = 1.0 / 10000.0 ** (torch.arange(0, dim, 2).float() / dim)
    h, w = torch.outer(torch.arange(gh).float(), f[::2]), torch.outer(torch.arange(gw).float(), f[1::2])
    a = torch.cat([h[:, None].expand(-1, gw, -1), w[None].expand(gh, -1, -1)], -1).reshape(gh * gw, -1)
    return torch.polar(torch.ones_like(a), a)


def encode(get, pixels):
    """get(name) -> a release tensor; pixels [3][gh * 14][gw * 14] normalized -> [gh / 2 * gw / 2][3072], in get's dtype."""
    pre = "vision_encoder."
    w = get(pre + "patch_conv.weight")
    _, H, W = pixels.shape
    gh, gw = H // PATCH, W // PATCH
    x = F.conv2d(pixels[None].to(w), w, stride=PATCH)[0].flatten(1).T
    x = rms(x, get(pre + "ln_pre.weight"))
    freqs = rope(gh, gw, x.shape[-1] // HEADS)
    turn = lambda v: torch.view_as_real(torch.view_as_complex(v.float().reshape(*v.shape[:-1], -1, 2)) * freqs[:, None]).flatten(2).to(v)
    for i in range(LAYERS):
        t = lambda n: get(f"{pre}transformer.layers.{i}.{n}.weight")
        y = rms(x, t("attention_norm"))
        q, k, v = (F.linear(y, t(f"attention.w{c}")).reshape(len(y), HEADS, -1) for c in "qkv")
        a = F.scaled_dot_product_attention(turn(q).transpose(0, 1), turn(k).transpose(0, 1), v.transpose(0, 1))
        x = x + F.linear(a.transpose(0, 1).flatten(1), t("attention.wo"))
        y = rms(x, t("ffn_norm"))
        x = x + F.linear(F.silu(F.linear(y, t("feed_forward.w1"))) * F.linear(y, t("feed_forward.w3")), t("feed_forward.w2"))
    x = rms(x, get("pre_mm_projector_norm.weight")).reshape(gh, gw, -1)
    x = x.reshape(gh // 2, 2, gw // 2, 2, -1).permute(0, 2, 4, 1, 3).flatten(2).flatten(0, 1)  # (value, then dy, dx)
    x = F.linear(x, get("patch_merger.merging_layer.weight"))
    x = F.gelu(F.linear(x, get("vision_language_adapter.w_in.weight")), approximate="tanh")
    return F.linear(x, get("vision_language_adapter.w_out.weight"))
