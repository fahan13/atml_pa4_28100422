from __future__ import annotations

import torch


def row_mask(score: torch.Tensor, k_rows) -> torch.Tensor:
    rows, cols = score.shape
    if isinstance(k_rows, int):
        if k_rows <= 0:
            return torch.ones_like(score, dtype=torch.bool)
        idx = torch.topk(score, k_rows, dim=1, largest=False).indices
        keep = torch.ones_like(score, dtype=torch.bool)
        keep.scatter_(1, idx, False)
        return keep
    k = torch.as_tensor(k_rows, device=score.device).view(-1, 1)
    order = torch.argsort(score, dim=1, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(cols, device=score.device).expand(rows, cols).contiguous())
    return ranks >= k


def nm_mask(score: torch.Tensor, n: int = 2, m: int = 4) -> torch.Tensor:
    rows, cols = score.shape
    g = score.reshape(rows, cols // m, m)
    idx = torch.topk(g, n, dim=-1).indices
    keep = torch.zeros_like(g, dtype=torch.bool)
    keep.scatter_(-1, idx, True)
    return keep.reshape(rows, cols)


def magnitude_score(w: torch.Tensor, col_sq: torch.Tensor | None = None) -> torch.Tensor:
    return w.float().abs()


def wanda_score(w: torch.Tensor, col_sq: torch.Tensor) -> torch.Tensor:
    return w.float().abs() * col_sq.float().clamp(min=0).sqrt().view(1, -1)
