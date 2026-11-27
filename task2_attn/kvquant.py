from __future__ import annotations

import torch

GROUP = 64


def _q(x: torch.Tensor, bits: int, dim: int):
    x = x.float()
    mn = x.amin(dim, keepdim=True)
    mx = x.amax(dim, keepdim=True)
    qmax = 2 ** bits - 1
    scale = ((mx - mn) / qmax).half().float().clamp(min=1e-8)
    off = mn.half().float()
    code = torch.clamp(torch.round((x - off) / scale), 0, qmax)
    return code, scale, off


def fake_quant_tokens(x: torch.Tensor, bits: int, layout: str) -> torch.Tensor:
    B, H, L, d = x.shape
    assert L % GROUP == 0
    if layout == "channel":
        g = x.reshape(B, H, L // GROUP, GROUP, d)
        code, s, o = _q(g, bits, 3)
    else:
        g = x.reshape(B, H, L, d // GROUP, GROUP)
        code, s, o = _q(g, bits, 4)
    return (code * s + o).reshape(B, H, L, d).to(x.dtype)


def pack_codes(code: torch.Tensor, bits: int) -> torch.Tensor:
    per = 8 // bits
    c = code.to(torch.uint8).reshape(-1, per)
    out = torch.zeros(c.shape[0], dtype=torch.uint8, device=c.device)
    for i in range(per):
        out |= c[:, i] << (bits * i)
    return out


def unpack_codes(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    per = 8 // bits
    mask = (1 << bits) - 1
    return torch.stack([(packed >> (bits * i)) & mask for i in range(per)], dim=1).reshape(-1)[:n]


def pack(x: torch.Tensor, bits: int, layout: str) -> dict:
    B, H, L, d = x.shape
    if layout == "channel":
        g = x.reshape(B, H, L // GROUP, GROUP, d)
        code, s, o = _q(g, bits, 3)
    else:
        g = x.reshape(B, H, L, d // GROUP, GROUP)
        code, s, o = _q(g, bits, 4)
    return {"codes": pack_codes(code, bits), "scale": s.half(), "offset": o.half(), "shape": (B, H, L, d), "bits": bits,
            "layout": layout, "n": code.numel()}


def unpack(p: dict) -> torch.Tensor:
    B, H, L, d = p["shape"]
    code = unpack_codes(p["codes"], p["bits"], p["n"]).float()
    if p["layout"] == "channel":
        code = code.reshape(B, H, L // GROUP, GROUP, d)
    else:
        code = code.reshape(B, H, L, d // GROUP, GROUP)
    return (code * p["scale"].float() + p["offset"].float()).reshape(B, H, L, d).half()


def packed_bytes(p: dict) -> int:
    return p["codes"].numel() + 2 * p["scale"].numel() + 2 * p["offset"].numel()


def mb_bytes(L: int, bits: int, nl: int, hkv: int, dh: int) -> int:
    return 2 * nl * hkv * dh * ((L // GROUP) * (GROUP * bits // 8 + 4) + 2 * (L % GROUP))


def m16_bytes(L: int, nl: int, hkv: int, dh: int) -> int:
    return 4 * nl * hkv * dh * L
