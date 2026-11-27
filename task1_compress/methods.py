from __future__ import annotations

import math

import numpy as np
import torch

from task1_compress.calib import GROUP_PROJS, PROJ_GROUP, run_layerwise
from task1_compress.model import ELIGIBLE, eligible, packed_quant_bytes, proj_module, sparse_bytes
from task1_compress.prune import magnitude_score, nm_mask, row_mask, wanda_score
from task1_compress.quant import fake_quant, out_energy, out_err

AWQ_GRID = [round(0.1 * i, 1) for i in range(11)]


def shapes(model) -> list[dict]:
    return [{"name": n, "layer": l, "proj": p, "rows": m.out_features, "cols": m.in_features}
            for n, l, p, m in eligible(model)]


def uniform_counts(shp: list[dict], s: float) -> dict:
    return {d["name"]: int(round(s * d["cols"])) for d in shp}


def target_zeros(shp: list[dict], s: float) -> int:
    return sum(d["rows"] * int(round(s * d["cols"])) for d in shp)


def block_counts(shp: list[dict], block_s: list[float], s_target: float) -> dict:
    Z = target_zeros(shp, s_target)
    k = {}
    frac = []
    for d in shp:
        x = block_s[d["layer"]] * d["cols"]
        k[d["name"]] = np.full(d["rows"], int(math.floor(x)), dtype=np.int64)
        frac.append((x - math.floor(x), d))
    R = Z - sum(int(v.sum()) for v in k.values())
    frac.sort(key=lambda t: -t[0])
    step = 1 if R > 0 else -1
    while R != 0:
        moved = False
        for _, d in frac:
            if R == 0:
                break
            arr = k[d["name"]]
            take = min(abs(R), d["rows"])
            arr[:take] += step
            R -= step * take
            moved = True
        if not moved:
            raise RuntimeError("could not match target")
    assert sum(int(v.sum()) for v in k.values()) == Z
    return k


def compress_prune(model, calib_ids, method: str, counts: dict, nm: bool = False, gram: bool = True,
                   batch: int = 8) -> dict:
    name_of = {(l, p): n for n, l, p, _ in eligible(model)}
    rec = []

    def process(li, layer, stats):
        for p in ELIGIBLE:
            m = proj_module(layer, p)
            st = stats[PROJ_GROUP[p]]
            W = m.weight.data.float()
            score = wanda_score(W, st.sq) if method == "wanda" else magnitude_score(W)
            if nm:
                keep = nm_mask(score)
            else:
                keep = row_mask(score, counts[name_of[(li, p)]])
            W2 = W * keep
            r = {"name": name_of[(li, p)], "layer": li, "proj": p, "rows": W.shape[0], "cols": W.shape[1],
                 "zeros": int((~keep).sum())}
            if st.gram is not None:
                r["rel_out_err"] = float(out_err(W2 - W, st.gram) / out_energy(W, st.gram))
            m.weight.data.copy_(W2.half())
            rec.append(r)

    tm = run_layerwise(model, calib_ids, process, propagate_compressed=True, gram=gram, batch=batch)
    return {"per_proj": rec, "timing": tm}


def _tie_kv(s: torch.Tensor, layer) -> torch.Tensor:
    cfg = layer.self_attn.config
    kv, hd = cfg.num_key_value_heads, layer.self_attn.head_dim
    rep = cfg.num_attention_heads // kv
    t = s.view(kv, rep, hd).mean(1, keepdim=True)
    return t.expand(kv, rep, hd).reshape(-1)


def _scales(absmean, alpha, layer, tie):
    s = absmean.clamp(min=1e-4).pow(alpha)
    if tie:
        s = _tie_kv(s, layer)
    return s / (s.max() * s.min()).sqrt()


def awq_search(layer, group: str, stats, bits: int, grid=AWQ_GRID) -> dict:
    st = stats[group]
    Ws = [proj_module(layer, p).weight.data.float() for p in GROUP_PROJS[group]]
    tie = group == "o"
    best = None
    errs = {}
    for a in grid:
        s = _scales(st.absmean, a, layer, tie)
        e = [float(out_err(fake_quant(W * s, bits) / s - W, st.gram)) for W in Ws]
        errs[a] = sum(e)
        if best is None or sum(e) < best[1]:
            best = (a, sum(e), e)
    energy = [float(out_energy(W, st.gram)) for W in Ws]
    return {"alpha": best[0], "err": best[2], "energy": energy, "grid_err": errs}


def apply_scaled(layer, group: str, absmean, alpha: float) -> dict:
    s = _scales(absmean, alpha, layer, group == "o")
    col, row = {}, {}
    for p in GROUP_PROJS[group]:
        m = proj_module(layer, p)
        m.weight.data.copy_((m.weight.data.float() * s).half())
        col[p] = s
    if group == "qkv":
        ln = layer.input_layernorm.weight
        ln.data.copy_((ln.data.float() / s).half())
    elif group == "gateup":
        ln = layer.post_attention_layernorm.weight
        ln.data.copy_((ln.data.float() / s).half())
    elif group == "down":
        up = layer.mlp.up_proj
        up.weight.data.copy_((up.weight.data.float() / s.view(-1, 1)).half())
        if up.bias is not None:
            up.bias.data.copy_((up.bias.data.float() / s).half())
        row["up_proj"] = s
    elif group == "o":
        cfg = layer.self_attn.config
        kv, hd = cfg.num_key_value_heads, layer.self_attn.head_dim
        sv = s.view(kv, -1, hd)[:, 0, :].reshape(-1)
        v = layer.self_attn.v_proj
        v.weight.data.copy_((v.weight.data.float() / sv.view(-1, 1)).half())
        if v.bias is not None:
            v.bias.data.copy_((v.bias.data.float() / sv).half())
        row["v_proj"] = sv
    return {"col": col, "row": row}


AWQ_ORDER = ("qkv", "o", "gateup", "down")


def gbits(spec, group: str):
    return spec if (spec is None or isinstance(spec, int)) else spec[group]


def awq_layer(layer, absmeans: dict, alphas: dict, bits) -> dict:
    orig = {p: proj_module(layer, p).weight.data.float().clone() for p in ELIGIBLE}
    col, row = {}, {}
    for g in AWQ_ORDER:
        sc = apply_scaled(layer, g, absmeans[g], alphas[g])
        col.update(sc["col"])
        row.update(sc["row"])
    eff = {}
    for p in ELIGIBLE:
        m = proj_module(layer, p)
        W = m.weight.data.float()
        b = gbits(bits, PROJ_GROUP[p])
        Wq = fake_quant(W, b) if b else W
        m.weight.data.copy_(Wq.half())
        E = m.weight.data.float() / col[p].view(1, -1)
        if p in row:
            E = E * row[p].view(-1, 1)
        eff[p] = (E, orig[p])
    return eff


def compress_quant(model, calib_ids, bits_per_layer: list[int], awq: bool, batch: int = 8,
                   rescale_only: bool = False, fixed_alphas: list[dict] | None = None) -> dict:
    name_of = {(l, p): n for n, l, p, _ in eligible(model)}
    rec, alphas = [], []

    def process(li, layer, stats):
        b = bits_per_layer[li]
        if awq:
            if fixed_alphas is not None:
                la = fixed_alphas[li]
            else:
                la = {g: awq_search(layer, g, stats, gbits(b, g))["alpha"] for g in AWQ_ORDER}
            eff = awq_layer(layer, {g: stats[g].absmean for g in AWQ_ORDER}, la, None if rescale_only else b)
            for p in ELIGIBLE:
                E, W = eff[p]
                G = stats[PROJ_GROUP[p]].gram
                rec.append({"name": name_of[(li, p)], "layer": li, "proj": p, "bits": gbits(b, PROJ_GROUP[p]),
                            "rows": W.shape[0], "cols": W.shape[1], "rel_out_err": float(out_err(E - W, G) / out_energy(W, G)),
                            "alpha": la[PROJ_GROUP[p]]})
            alphas.append(la)
        else:
            for p in ELIGIBLE:
                m = proj_module(layer, p)
                st = stats[PROJ_GROUP[p]]
                W = m.weight.data.float()
                Wq = fake_quant(W, b)
                rec.append({"name": name_of[(li, p)], "layer": li, "proj": p, "bits": b, "rows": W.shape[0],
                            "cols": W.shape[1], "rel_out_err": float(out_err(Wq - W, st.gram) / out_energy(W, st.gram))})
                m.weight.data.copy_(Wq.half())

    tm = run_layerwise(model, calib_ids, process, propagate_compressed=False, batch=batch)
    return {"per_proj": rec, "alphas": alphas, "timing": tm}


def eligible_storage(per_proj: list[dict], kind: str) -> dict:
    tot, numel, nnz = 0, 0, 0
    for r in per_proj:
        n = r["rows"] * r["cols"]
        numel += n
        if kind == "sparse":
            z = n - r.get("zeros", 0)
            tot += sparse_bytes(n, z)
            nnz += z
        else:
            tot += packed_quant_bytes(r["rows"], r["cols"], r["bits"])
    out = {"eligible_bytes": tot, "eligible_numel": numel, "nominal_bits_per_weight": 8 * tot / numel}
    if kind == "sparse":
        out["eligible_nonzero_fraction"] = nnz / numel
    return out


def quant_bytes_for_bits(shp: list[dict], bits_per_layer: list) -> int:
    return sum(packed_quant_bytes(d["rows"], d["cols"], gbits(bits_per_layer[d["layer"]], PROJ_GROUP[d["proj"]]))
               for d in shp)
