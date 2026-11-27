from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def dense_attention(q, k, v, mask: torch.Tensor | None = None, causal: bool = True):
    d = q.shape[-1]
    s = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    L, S = q.shape[-2], k.shape[-2]
    allow = torch.ones(L, S, dtype=torch.bool, device=q.device)
    if causal:
        allow = torch.tril(allow, diagonal=S - L)
    if mask is not None:
        allow = allow & mask
    s = s.masked_fill(~allow, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(s - m)
    den = p.sum(-1, keepdim=True)
    p = p / torch.where(den > 0, den, torch.ones_like(den))
    return p @ v


def tiled_attention(q, k, v, block_q: int = 128, block_k: int = 128, causal: bool = True):
    B, H, L, d = q.shape
    S = k.shape[-2]
    scale = 1.0 / math.sqrt(d)
    acc_dtype = torch.float32
    out = []
    off = S - L
    for qs in range(0, L, block_q):
        qb = q[:, :, qs:qs + block_q].to(acc_dtype) * scale
        nq = qb.shape[-2]
        m = torch.full((B, H, nq, 1), float("-inf"), device=q.device, dtype=acc_dtype)
        l = torch.zeros((B, H, nq, 1), device=q.device, dtype=acc_dtype)
        o = torch.zeros((B, H, nq, d), device=q.device, dtype=acc_dtype)
        q_hi = qs + nq - 1 + off
        for ks in range(0, S, block_k):
            if causal and ks > q_hi:
                break
            kb = k[:, :, ks:ks + block_k].to(acc_dtype)
            vb = v[:, :, ks:ks + block_k].to(acc_dtype)
            s = qb @ kb.transpose(-2, -1)
            if causal and ks + kb.shape[-2] - 1 > qs + off:
                qi = torch.arange(qs, qs + nq, device=q.device).view(-1, 1) + off
                kj = torch.arange(ks, ks + kb.shape[-2], device=q.device).view(1, -1)
                s = s.masked_fill(kj > qi, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            p = torch.exp(s - m_safe)
            corr = torch.exp(torch.where(torch.isfinite(m), m - m_safe, torch.full_like(m, float("-inf"))))
            l = corr * l + p.sum(-1, keepdim=True)
            o = corr * o + p @ vb
            m = m_new
        out.append((o / torch.where(l > 0, l, torch.ones_like(l))).to(q.dtype))
    return torch.cat(out, dim=2)


def sdpa_attention(q, k, v, causal: bool = True):
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def tiled_peak_elements(B, H, L, d, block_q, block_k) -> int:
    return B * H * block_q * (block_k + 2 * d + 2)
