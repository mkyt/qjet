"""NemoChonk Nano 95B A7B weights, from either of the two forms the engine reads, under one set of names.

- a GGUF (llama.cpp's architecture nemochonk; one file or the parts of a split one);
- the release (mistralai/NemoChonk-Nano-95B-A7B-Preview): params.json and consolidated-*.safetensors, BF16 projections
  (rounded to MXFP8 under the block scales stored beside them, where there are any) and MXFP4 routed experts.

The names, shapes and orders are the GGUF's: 40 blocks (a mixer and the MLP or MoE after it), a GDP's key, value and
beta rows ordered [update][head] (the release: [head][update]), the residual ports as the factors they apply.
"""

import json
import pathlib
import re
from dataclasses import dataclass

import numpy as np
import torch

from qwen27b.gguf import GGUFFile, dequantize
from qwen27b.quant import to_e4m3, unpack_e2m1

ARCH = "nemochonk"


@dataclass
class Config:
    hidden: int
    blocks: list       # (mixer "gdp" | "mqa", feed-forward "mlp" | "moe" | None) of each block
    n_heads: int
    head_dim: int
    eps: float
    streams: int
    gdp_heads: int
    gdp_k: int
    gdp_v: int
    gdp_updates: int
    conv_k: int
    idx_heads: int
    idx_dim: int
    idx_top_k: int
    idx_eps: float
    n_experts: int
    n_experts_used: int
    expert_inter: int
    latent: int
    routed_scale: float
    clamp: float


def unpack_mxfp4(codes, scales):
    """codes uint8 [rows, cols / 2] (the low nibble first), scales E8M0 uint8 [rows, cols / 32] -> fp32."""
    s = torch.pow(2.0, scales.float() - 127.0)
    return unpack_e2m1(codes) * s.repeat_interleave(32, -1)


def _mxfp4_blocks(raw):
    """ggml's MXFP4: blocks of 17 bytes, the E8M0 scale and 32 codes: value j the low nibble of byte j, value
    j + 16 its high one."""
    b = raw.reshape(raw.shape[0], -1, 17)
    lut = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=raw.device)
    lut = torch.cat((lut, -lut))
    q = b[..., 1:].long()
    v = torch.cat((lut[q & 15], lut[q >> 4]), -1)
    return (v * torch.pow(2.0, b[..., :1].float() - 127.0)).flatten(-2)


class GGUFWeights:
    def __init__(self, path):
        path = pathlib.Path(path)
        m = re.search(r"-00001-of-(\d{5})\.gguf$", path.name)
        paths = [path]
        if m:
            paths = [path.with_name(path.name.replace("-00001-of-", f"-{i:05d}-of-")) for i in range(1, int(m[1]) + 1)]
        self.files = [GGUFFile(p) for p in paths]
        kv = self.files[0].kv
        if kv.get("general.architecture") != ARCH:
            raise ValueError(f"{path}: architecture {kv.get('general.architecture')!r} is not {ARCH}")
        self.where = {n: f for f in self.files for n in f.tensors}
        a = lambda k: kv[f"{ARCH}.{k}"]  # noqa: E731
        n = int(a("block_count")) - int(kv.get(f"{ARCH}.nextn_predict_layers", 0))
        kvh, ff, fe = a("attention.head_count_kv"), a("feed_forward_length"), a("expert_feed_forward_length")
        heads = int(a("ssm.group_count"))
        self.config = Config(
            hidden=int(a("embedding_length")),
            blocks=[("mqa" if kvh[i] else "gdp", "moe" if fe[i] else "mlp" if ff[i] else None) for i in range(n)],
            n_heads=int(a("attention.head_count")), head_dim=int(a("attention.key_length")),
            eps=float(a("attention.layer_norm_rms_epsilon")), streams=int(a("hyper_connection.count")),
            gdp_heads=heads, gdp_k=int(a("ssm.state_size")), gdp_v=int(a("ssm.inner_size")) // heads, gdp_updates=3,
            conv_k=int(a("ssm.conv_kernel")), idx_heads=int(a("attention.indexer.head_count")),
            idx_dim=int(a("attention.indexer.key_length")), idx_top_k=int(a("attention.indexer.top_k")),
            idx_eps=float(a("attention.layer_norm_epsilon")), n_experts=int(a("expert_count")),
            n_experts_used=int(a("expert_used_count")), expert_inter=int(max(fe)), latent=int(a("moe_latent_size")),
            routed_scale=float(a("expert_weights_scale")), clamp=16.0)

    def _decode(self, raw, info, device):
        raw = torch.from_numpy(np.array(raw.reshape(-1, info.row_bytes))).to(device)
        return _mxfp4_blocks(raw) if info.type_name == "MXFP4" else dequantize(raw, info.type_name)

    def kind(self, name):
        return "fp" if self.where[name].tensors[name].type_name in ("F32", "F16", "BF16") else "q8_1"

    def get(self, name, device="cpu"):
        f = self.where[name]
        return self._decode(f.raw(name), f.tensors[name], device).reshape(f.tensors[name].shape)

    def rows(self, name, ids, device="cpu"):
        f = self.where[name]
        return self._decode(f.raw(name)[np.asarray(ids)], f.tensors[name], device)

    def expert(self, name, e, device="cpu"):
        f = self.where[name]
        return self._decode(f.raw(name)[e], f.tensors[name], device).reshape(f.tensors[name].shape[1:])


class ReleaseWeights:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        p = json.loads((self.path / "params.json").read_text())
        self.map = json.loads((self.path / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self._open = {}
        gdp, moe, dsa = p["gdp"], p["moe"], p["dsa"]
        self.max_forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        blocks = re.findall(r"[M*][-E]?", p["hybrid_layer_pattern"])
        if "".join(blocks) != p["hybrid_layer_pattern"]:
            raise ValueError(f"layer pattern {p['hybrid_layer_pattern']!r}")
        self.sub, at = [], 0   # block -> the layer numbers of its mixer and its feed-forward (an MoE has its mixer's)
        for b in blocks:
            self.sub.append((at, at + (b[1:] == "-")))
            at += len(b)
        ff = {"-": "mlp", "E": "moe", "": None}
        self.config = Config(
            hidden=p["dim"], blocks=[("gdp" if b[0] == "M" else "mqa", ff[b[1:]]) for b in blocks],
            n_heads=p["n_heads"], head_dim=p["head_dim"], eps=p["norm_eps"],
            streams=p["residual"]["wide_residual"]["num_residuals"], gdp_heads=gdp["n_qk_heads"], gdp_k=gdp["qk_head_dim"],
            gdp_v=gdp["v_head_dim"], gdp_updates=gdp["num_householder"], conv_k=gdp["conv_kernel_size"],
            idx_heads=dsa["n_heads"], idx_dim=dsa["head_dim"], idx_top_k=dsa["topk"], idx_eps=dsa["norm_eps"],
            n_experts=moe["num_experts"], n_experts_used=moe["num_experts_per_tok"], expert_inter=moe["expert_hidden_dim"],
            latent=moe["expert_latent_dim"], routed_scale=moe["routed_scale"], clamp=p["squared_relu_tanh_clamp_scale"])

    _TOP = {"token_embd.weight": "tok_embeddings.weight", "output.weight": "output.weight",
            "output_norm.weight": "norm.weight", "hc_head_read.weight": "wide_residual_readout.read_logit"}
    _MIXER = {  # names of the mixer's sublayer
        "attn_norm.weight": "attention_norm.weight", "attn_q.weight": "attention.wq.weight",
        "attn_k.weight": "attention.wk.weight", "attn_v.weight": "attention.wv.weight",
        "attn_output.weight": "attention.wo.weight", "attn_gate.weight": "attention.wo_gate.weight",
        "ssm_alpha.weight": "attention.w_decay.weight", "ssm_beta.weight": "attention.w_beta.weight",
        "ssm_a.weight": "attention.decay.A_log", "ssm_dt.bias": "attention.decay.dt_bias",
        "ssm_norm.weight": "attention.o_norm.weight", "indexer.attn_k.weight": "attention.indexer.wk.weight",
        "indexer.attn_q_b.weight": "attention.indexer.wq_b.weight", "indexer.proj.weight": "attention.indexer.weights_proj.weight",
        "indexer.k_norm.weight": "attention.indexer.k_norm.weight", "indexer.k_norm.bias": "attention.indexer.k_norm.bias",
        "indexer.q_norm.weight": "attention.indexer.q_input_norm.weight", "indexer.q_norm.bias": "attention.indexer.q_input_norm.bias",
        "hc_attn_read.weight": "attention_connection.reader.read_logit",
        "hc_attn_write.weight": "attention_connection.writer.write_logit",
        "hc_attn_mix.weight": "attention_connection.writer.discount.retention_logit"}
    _FF = {
        "ffn_norm.weight": "ffn_norm.weight", "ffn_up.weight": "ffn.ffn.w1.weight", "ffn_down.weight": "ffn.ffn.w2.weight",
        "ffn_up_shexp.weight": "shared_experts.w1.weight", "ffn_down_shexp.weight": "shared_experts.w2.weight",
        "ffn_gate_inp.weight": "gate.weight", "exp_probs_b.bias": "router_biases",
        "ffn_latent_down.weight": "routed_expert_down_proj.weight", "ffn_latent_up.weight": "routed_expert_up_proj.weight",
        "ffn_pre_exp_norm.weight": "shortcut_moe_pre_norm.weight", "ffn_routed_norm.weight": "routed_expert_norm.weight",
        "hc_moe_read.weight": "shortcut_moe_reader.read_logit", "hc_ffn_read.weight": "ffn_connection.reader.read_logit",
        "hc_ffn_write.weight": "ffn_connection.writer.write_logit",
        "hc_ffn_mix.weight": "ffn_connection.writer.discount.retention_logit"}

    def _raw(self, name):
        from safetensors import safe_open
        shard = self.map[name]
        if shard not in self._open:
            self._open[shard] = safe_open(self.path / shard, "pt", device="cpu")
        return self._open[shard]

    def _source(self, name):
        if name in self._TOP:
            return self._TOP[name], None
        _, i, rest = name.split(".", 2)
        i = int(i)
        if rest in self._MIXER:
            return f"layers.{self.sub[i][0]}.{self._MIXER[rest]}", i
        return f"layers.{self.sub[i][1]}.{self._FF[rest]}", i

    def kind(self, name):
        if name.endswith("_exps.weight"):
            return "mxfp8"  # (the activations of the MXFP4 experts)
        src = self._source(name)[0]
        return "mxfp8" if src.endswith(".weight") and src.replace(".weight", ".qscale_weight") in self.map else "fp"

    def _updates_first(self, w):
        c = self.config
        return w.reshape(c.gdp_heads, c.gdp_updates, -1, w.shape[-1]).transpose(0, 1).reshape(w.shape)

    def get(self, name, device="cpu"):
        rest = name.split(".", 2)[-1] if name.startswith("blk.") else name
        if rest == "ssm_conv1d.weight":
            p = f"layers.{self.sub[int(name.split('.')[1])][0]}.attention."
            q, k, v = (self._raw(f"{p}{x}_conv1d.weight").get_tensor(f"{p}{x}_conv1d.weight").to(device).float().flatten(1)
                       for x in "qkv")
            return torch.cat((q, self._updates_first(k), self._updates_first(v)))
        src, i = self._source(name)
        w = self._raw(src).get_tensor(src).to(device).float()
        if self.kind(name) == "mxfp8":
            sn = src.replace(".weight", ".qscale_weight")
            s = self._raw(sn).get_tensor(sn).to(device).float().reshape(w.shape[0], -1, 1)
            w = (to_e4m3(w.reshape(w.shape[0], -1, 32) / s) * s).reshape(w.shape)
        if rest.endswith("read.weight"):
            return torch.sigmoid(w)
        if rest.endswith("write.weight"):
            return 2 * torch.sigmoid(w)
        if rest.endswith("mix.weight"):
            return torch.diag(1 - self.max_forget * torch.sigmoid(-w))
        if rest == "ssm_a.weight":
            return -torch.exp(w)
        if i is not None and self.config.blocks[i][0] == "gdp" and rest in ("attn_k.weight", "attn_v.weight", "ssm_beta.weight"):
            return self._updates_first(w)
        return w

    def rows(self, name, ids, device="cpu"):
        src = self._source(name)[0]
        s = self._raw(src).get_slice(src)
        return torch.stack([s[int(i)] for i in ids]).to(device).float()

    def expert(self, name, e, device="cpu"):
        _, i, rest = name.split(".", 2)
        n = f"layers.{self.sub[int(i)][1]}.experts.{e}.{'w1' if rest == 'ffn_up_exps.weight' else 'w2'}.weight"
        return unpack_mxfp4(self._raw(n).get_tensor(n).to(device), self._raw(n + "_scale").get_tensor(n + "_scale").to(device))


def open_weights(path):
    return GGUFWeights(path) if str(path).endswith(".gguf") else ReleaseWeights(path)
