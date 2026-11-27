from __future__ import annotations

import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, gen: torch.Generator) -> None:
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        dev = base.weight.device
        A = torch.empty(r, base.in_features, dtype=torch.float32)
        bound = 1 / math.sqrt(base.in_features)
        A.uniform_(-bound, bound, generator=gen)
        self.A = nn.Parameter(A.to(dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))

    def delta(self) -> torch.Tensor:
        return self.scale * (self.B @ self.A)


def add_lora(model, r: int = 8, alpha: float = 16, seed: int = 6304) -> list[LoRALinear]:
    gen = torch.Generator().manual_seed(seed)
    mods = []
    for layer in model.model.layers:
        for name in TARGETS:
            lin = getattr(layer.self_attn, name)
            lo = LoRALinear(lin, r, alpha, gen)
            setattr(layer.self_attn, name, lo)
            mods.append(lo)
    return mods


def lora_params(mods) -> list[nn.Parameter]:
    return [p for m in mods for p in (m.A, m.B)]


def init_hash(mods) -> str:
    h = hashlib.sha1()
    for m in mods:
        h.update(m.A.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def state(mods) -> dict:
    return {f"{i}.{k}": getattr(m, k).detach().cpu() for i, m in enumerate(mods) for k in ("A", "B")}


def load_state(mods, sd: dict) -> None:
    for i, m in enumerate(mods):
        m.A.data.copy_(sd[f"{i}.A"])
        m.B.data.copy_(sd[f"{i}.B"])


def merge_into(base_model, sd: dict, r: int = 8, alpha: float = 16) -> None:
    i = 0
    with torch.no_grad():
        for layer in base_model.model.layers:
            for name in TARGETS:
                lin = getattr(layer.self_attn, name)
                d = (alpha / r) * (sd[f"{i}.B"].float() @ sd[f"{i}.A"].float())
                lin.weight.copy_((lin.weight.float() + d.to(lin.weight.device)).half())
                i += 1
