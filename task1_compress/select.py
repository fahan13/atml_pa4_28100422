from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from common.utils import Timer, save_json, set_seed, SEED
from task1_compress import methods
from task1_compress.calib import GROUP_PROJS, PROJ_GROUP, run_layerwise
from task1_compress.data import load_sequences
from task1_compress.evaluate import sequence_nll
from task1_compress.model import ELIGIBLE, load_model, proj_module, restore, restore_layer, snapshot
from task1_compress.prune import magnitude_score, row_mask, wanda_score

OUT = "results/task1/selection"
LAMBDAS = [0.04, 0.08, 0.12, 0.16, 0.20, 0.24]
OWL_M = 5.0
BITS = [2, 3, 4, 8]
S_MIN, S_MAX = 0.10, 0.85


def allocate(sens: list[float], target: float, lam: float) -> list[float]:
    z = np.asarray(sens, dtype=float)
    z = (z - z.min()) / max(z.max() - z.min(), 1e-12)
    s = target - 2 * lam * (z - z.mean())
    for _ in range(1000):
        s = np.clip(s, S_MIN, S_MAX)
        gap = target - s.mean()
        if abs(gap) < 1e-12:
            break
        free = (s > S_MIN + 1e-12) if gap < 0 else (s < S_MAX - 1e-12)
        s = s + gap * len(s) / max(int(free.sum()), 1) * free
    assert S_MIN - 1e-9 <= s.min() and s.max() <= S_MAX + 1e-9 and abs(s.mean() - target) < 1e-9
    return s.tolist()


def prune_stats(model, calib) -> tuple[list[dict], list[dict]]:
    norms, rows = [], []

    def process(li, layer, stats):
        norms.append({g: stats[g].sq.detach().cpu() for g in stats})
        scores = []
        for p in ELIGIBLE:
            W = proj_module(layer, p).weight.data.float()
            sq = stats[PROJ_GROUP[p]].sq
            ws = wanda_score(W, sq)
            ms = magnitude_score(W)
            scores.append(ws.flatten())
            cn = sq.sqrt()
            r = {"layer": li, "proj": p, "colnorm_max_over_median": float(cn.max() / cn.median()),
                 "colnorm_q": [float(x) for x in torch.quantile(cn, torch.tensor([0.5, 0.9, 0.99], device=cn.device))]}
            for s in (0.25, 0.5, 0.75):
                k = int(round(s * W.shape[1]))
                pm = ~row_mask(ms, k)
                pw = ~row_mask(ws, k)
                r[f"overlap_s{int(s * 100)}"] = float((pm & pw).sum() / pw.sum())
            sub = torch.randperm(W.numel(), device=W.device)[:200000]
            a, b = ms.flatten()[sub], ws.flatten()[sub]
            ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
            r["spearman_mag_wanda"] = float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])
            rows.append(r)
        allsc = torch.cat(scores)
        lod = float((allsc > OWL_M * allsc.mean()).float().mean())
        for r in rows[-7:]:
            r["block_lod"] = lod

    run_layerwise(model, calib, process, propagate_compressed=False, gram=False)
    return norms, rows


def prune_block(layer, norms_l, s: float) -> None:
    for p in ELIGIBLE:
        m = proj_module(layer, p)
        W = m.weight.data.float()
        sc = wanda_score(W, norms_l[PROJ_GROUP[p]].to(W.device))
        m.weight.data.copy_((W * row_mask(sc, int(round(s * W.shape[1])))).half())


def run_p3(model, snap, calib, dev, probe_ids) -> None:
    set_seed(SEED)
    T = {}
    t = Timer()
    norms, rows = prune_stats(model, calib)
    T["stats_s"] = t()
    lod = [rows[7 * l]["block_lod"] for l in range(len(norms))]
    base = sequence_nll(model, probe_ids)["mean_nll"]
    t = Timer()
    dnll = {}
    for s in (0.5, 0.75):
        dnll[s] = []
        for l, layer in enumerate(model.model.layers):
            prune_block(layer, norms[l], s)
            dnll[s].append(sequence_nll(model, probe_ids)["mean_nll"] - base)
            restore_layer(model, snap, l)
    T["probe_s"] = t()
    shp = methods.shapes(model)
    t = Timer()
    for s in (0.5, 0.75):
        cands = []
        restore(model, snap)
        methods.compress_prune(model, calib, "wanda", methods.uniform_counts(shp, s), gram=False)
        uni = sequence_nll(model, dev)["mean_nll"]
        for measure, sens in (("owl_lod", lod), ("block_dnll", dnll[s])):
            for lam in LAMBDAS:
                bs = allocate(sens, s, lam)
                restore(model, snap)
                methods.compress_prune(model, calib, "wanda", methods.block_counts(shp, bs, s), gram=False)
                d = sequence_nll(model, dev)["mean_nll"]
                cands.append({"measure": measure, "lambda": lam, "dev_nll": d, "block_sparsity": bs})
                print(f"p3 s={s} {measure} lam={lam} dev_nll {d:.4f} (uniform {uni:.4f})", flush=True)
        best = min(cands, key=lambda c: c["dev_nll"])
        save_json(f"{OUT}/p3_s{int(s * 100)}.json", {
            "target": s, "measure": best["measure"], "lambda": best["lambda"], "block_sparsity": best["block_sparsity"],
            "dev_nll": best["dev_nll"], "uniform_wanda_dev_nll": uni, "candidates": cands,
            "rule": "s_l = target - 2*lambda*(z_l - mean z), z = min-max normalised sensitivity; clip [0.10, 0.85] "
                    "and redistribute to mean = target; unit = transformer block; choose lowest development NLL",
            "sensitivity": {"owl_lod": lod, "block_dnll": dnll[s], "owl_M": OWL_M, "probe_base_nll": base,
                            "probe": "Wanda at target sparsity on one block only, mean NLL on the calibration sequences"}})
    T["candidates_s"] = t()
    restore(model, snap)
    save_json(f"{OUT}/p3_diagnostics.json", {"per_projection": rows, "timing": T})


def quant_stats(model, calib) -> dict:
    res = {"alphas": {b: [] for b in BITS}, "local_err": {b: [] for b in BITS}, "absmean": [], "per_proj": []}

    def process(li, layer, stats):
        res["absmean"].append({g: stats[g].absmean.detach().cpu() for g in methods.AWQ_ORDER})
        for b in BITS:
            la, tot = {}, 0.0
            for g in methods.AWQ_ORDER:
                f = methods.awq_search(layer, g, stats, b)
                la[g] = f["alpha"]
                for p, e, en in zip(GROUP_PROJS[g], f["err"], f["energy"]):
                    tot += e / en
                    res["per_proj"].append({"layer": li, "proj": p, "bits": b, "rel_out_err": e / en, "alpha": f["alpha"]})
            res["alphas"][b].append(la)
            res["local_err"][b].append(tot)

    run_layerwise(model, calib, process, propagate_compressed=False)
    return res


def mckp(values: list[list[float]], costs: list[list[int]], budget: int, unit: int | None = None) -> list[int]:
    if unit is None:
        unit = budget
        for row in costs:
            for c in row:
                unit = math.gcd(unit, int(c))
        if budget // unit > 4_000_000:
            unit = 4096
    B = budget // unit
    L = len(values)
    INF = float("inf")
    dp = np.full(B + 1, INF)
    dp[0] = 0.0
    choice = np.zeros((L, B + 1), dtype=np.int8)
    for l in range(L):
        new = np.full(B + 1, INF)
        for j, (v, c) in enumerate(zip(values[l], costs[l])):
            cu = math.ceil(c / unit)
            if cu > B:
                continue
            cand = np.full(B + 1, INF)
            cand[cu:] = dp[:B + 1 - cu] + v
            better = cand < new
            new[better] = cand[better]
            choice[l][better] = j
        dp = new
    b = int(np.argmin(dp))
    if not np.isfinite(dp[b]):
        raise RuntimeError("budget infeasible")
    pick = [0] * L
    for l in range(L - 1, -1, -1):
        j = int(choice[l][b])
        pick[l] = j
        b -= math.ceil(costs[l][j] / unit)
    return pick


def run_q3(model, snap, calib, dev, probe_ids) -> None:
    set_seed(SEED)
    T = {}
    t = Timer()
    st = quant_stats(model, calib)
    T["stats_and_awq_search_s"] = t()
    nl = len(model.model.layers)
    base = sequence_nll(model, probe_ids)["mean_nll"]
    t = Timer()
    dnll = {b: [] for b in BITS}
    for l, layer in enumerate(model.model.layers):
        for b in BITS:
            am = {g: v.to(layer.input_layernorm.weight.device) for g, v in st["absmean"][l].items()}
            methods.awq_layer(layer, am, st["alphas"][b][l], b)
            dnll[b].append(sequence_nll(model, probe_ids)["mean_nll"] - base)
            restore_layer(model, snap, l)
    T["probe_s"] = t()
    shp = methods.shapes(model)
    G = list(methods.AWQ_ORDER)
    gerr = {b: [{g: 0.0 for g in G} for _ in range(nl)] for b in BITS}
    for r in st["per_proj"]:
        gerr[r["bits"]][r["layer"]][PROJ_GROUP[r["proj"]]] += r["rel_out_err"]
    gbytes = [{g: [sum(methods.packed_quant_bytes(d["rows"], d["cols"], b) for d in shp
                       if d["layer"] == l and PROJ_GROUP[d["proj"]] == g) for b in BITS] for g in G} for l in range(nl)]
    lbytes = [[sum(gbytes[l][g][j] for g in G) for j in range(len(BITS))] for l in range(nl)]
    designs = {
        "block_dnll": ("block", lambda l, g, b: dnll[b][l]),
        "group_dnll_share": ("group", lambda l, g, b: dnll[b][l] * gerr[b][l][g] / max(sum(gerr[b][l].values()), 1e-12)),
        "group_local_err": ("group", lambda l, g, b: gerr[b][l][g]),
    }
    t = Timer()
    for ref in (4, 3):
        budget = methods.quant_bytes_for_bits(shp, [ref] * nl)
        cands = []
        for measure, (unit, fn) in designs.items():
            if unit == "block":
                pick = mckp([[fn(l, None, b) for b in BITS] for l in range(nl)], lbytes, budget)
                bits = [BITS[j] for j in pick]
                pred = sum(fn(l, None, BITS[j]) for l, j in enumerate(pick))
            else:
                units = [(l, g) for l in range(nl) for g in G]
                pick = mckp([[fn(l, g, b) for b in BITS] for l, g in units],
                            [gbytes[l][g] for l, g in units], budget)
                bits = [{g: BITS[pick[l * len(G) + i]] for i, g in enumerate(G)} for l in range(nl)]
                pred = sum(fn(l, g, BITS[j]) for (l, g), j in zip(units, pick))
            used = methods.quant_bytes_for_bits(shp, bits)
            assert used <= budget
            flat = [methods.gbits(bl, g) for bl in bits for g in G]
            uniform = all(x == ref for x in flat)
            restore(model, snap)
            fa = [{g: st["alphas"][methods.gbits(bits[l], g)][l][g] for g in G} for l in range(nl)]
            methods.compress_quant(model, calib, bits, awq=True, fixed_alphas=fa)
            d = sequence_nll(model, dev)["mean_nll"]
            hist = {b: flat.count(b) for b in BITS}
            cands.append({"measure": measure, "unit": unit, "bits": bits, "eligible_bytes": used, "dev_nll": d,
                          "uniform": uniform, "bit_histogram_groups": hist, "predicted_sum": float(pred)})
            print(f"q3 int{ref} {measure} unit={unit} hist {hist} bytes {used:,}/{budget:,} dev_nll {d:.4f}", flush=True)
        restore(model, snap)
        methods.compress_quant(model, calib, [ref] * nl, awq=True, fixed_alphas=st["alphas"][ref])
        uni = sequence_nll(model, dev)["mean_nll"]
        pool = [c for c in cands if not c["uniform"]] or cands
        best = min(pool, key=lambda c: c["dev_nll"])
        save_json(f"{OUT}/q3_int{ref}.json", {
            "measure": best["measure"], "unit": best["unit"], "bits": best["bits"], "budget_bytes": budget,
            "eligible_bytes": best["eligible_bytes"], "dev_nll": best["dev_nll"], "uniform_awq_dev_nll": uni,
            "candidates": cands, "allowed_bits": BITS, "all_candidates_uniform": all(c["uniform"] for c in cands),
            "rule": "multiple-choice knapsack (exact DP in units of the gcd of all unit costs and the budget) minimising "
                    "the summed unit sensitivity subject to eligible packed bytes <= uniform AWQ budget; candidates: "
                    "block unit with block dNLL, AWQ-group unit with block dNLL split by local-error share, AWQ-group "
                    "unit with local relative error; choose the lowest development NLL among non-uniform allocations",
            "sensitivity": {"block_dnll": dnll, "group_local_err": gerr, "probe_base_nll": base,
                            "probe": "AWQ quantisation of one block only at b bits, mean NLL on the calibration sequences"}})
    T["candidates_s"] = t()
    restore(model, snap)
    save_json(f"{OUT}/q3_diagnostics.json", {"per_projection": st["per_proj"], "alphas": st["alphas"], "timing": T,
                                             "group_bytes": gbytes})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["p3", "q3"])
    ap.add_argument("--probe-seqs", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    model, tok, rev = load_model()
    snap = snapshot(model)
    calib, _ = load_sequences("calibration")
    dev, _ = load_sequences("development")
    if args.smoke:
        global OUT
        OUT = "results/task1_smoke/selection"
        calib, dev = calib[:16], dev[:8]
        args.probe_seqs = 8
    (run_p3 if args.which == "p3" else run_q3)(model, snap, calib, dev, calib[:args.probe_seqs])


if __name__ == "__main__":
    main()
