from __future__ import annotations

import torch

from task1_compress.model import GROUP


def fake_quant(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    rows, cols = w.shape
    pad = (-cols) % group
    x = w.float()
    if pad:
        x = torch.nn.functional.pad(x, (0, pad), value=0.0)
    g = x.reshape(rows, -1, group)
    wmin = g.amin(-1, keepdim=True)
    wmax = g.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    s = ((wmax - wmin) / qmax).clamp(min=1e-8).half().float()
    z = torch.clamp(torch.round(-wmin / s), 0, qmax)
    q = torch.clamp(torch.round(g / s) + z, 0, qmax)
    deq = ((q - z) * s).reshape(rows, -1)
    return deq[:, :cols]


def out_err(dw: torch.Tensor, gram: torch.Tensor) -> torch.Tensor:
    return ((dw @ gram) * dw).sum()


def out_energy(w: torch.Tensor, gram: torch.Tensor) -> torch.Tensor:
    return ((w @ gram) * w).sum()
