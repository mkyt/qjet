"""LoRA adapters (PEFT) for the reference models: a checkpoint whose linears have B A * alpha / r added to their
(dequantized) weights, which is what the engines compute with the adapter beside theirs."""

import json
import math
import pathlib

import torch
from safetensors import safe_open


def module_name(name: str) -> str:
    """'base_model.model.model.language_model.layers.3.mlp.up_proj' -> 'layers.3.mlp.up_proj'."""
    for p in ("base_model.model.", "model.", "language_model.", "model."):
        name = name.removeprefix(p)
    return name


class LoraCheckpoint:
    """`base` (a Checkpoint or GGUFCheckpoint) with an adapter directory merged into linear() and bf16_weight()."""

    def __init__(self, base, path):
        self._base = base
        path = pathlib.Path(path)
        cfg = json.loads((path / "adapter_config.json").read_text())
        self._file = safe_open(path / "adapter_model.safetensors", "pt", device="cpu")
        self._mods = {}
        for k in self._file.keys():
            mod, _, ab = k.partition(".lora_")
            self._mods.setdefault(module_name(mod), {})[ab[0]] = k
        r = cfg["r"]
        self._scale = cfg["lora_alpha"] / (math.sqrt(r) if cfg.get("use_rslora") else r)
        self.used = set()

    def __getattr__(self, name):
        return getattr(self._base, name)

    def __contains__(self, name):
        return name in self._base

    def delta(self, prefix, device):
        m = self._mods.get(module_name(prefix))
        if m is None:
            return None
        self.used.add(module_name(prefix))
        a, b = (self._file.get_tensor(m[k]).to(device).float() for k in "AB")
        return self._scale * (b @ a)

    def linear(self, prefix, device="cpu", dtype=torch.float32, act_quant=True):
        lin = self._base.linear(prefix, device, dtype, act_quant)
        d = self.delta(prefix, device)
        if d is not None:
            lin.weight = lin.weight.to(torch.float32) + d
        return lin

    def bf16_weight(self, prefix, device="cpu"):
        w = self._base.bf16_weight(prefix, device)
        d = self.delta(prefix, device)
        return w if d is None else w.float() + d

    def check(self):
        """Every module of the adapter was used."""
        left = sorted(self._mods.keys() - self.used)
        if left:
            raise ValueError(f"adapter modules not in the model: {left[:5]} ({len(left)})")
