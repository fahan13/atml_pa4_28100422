from __future__ import annotations

import argparse

import torch

from common.utils import Timer, env_info, gpu_peak, load_json, repo_path, revisions, save_json, set_seed, SEED
from task1_compress import methods
from task1_compress.data import HELLASWAG_TASK, hellaswag_examples, load_sequences, load_windows
from task1_compress.evaluate import hellaswag, sequence_nll, window_nll
from task1_compress.model import eligible, load_model, param_inventory, restore, snapshot
from task1_compress.resources import latency

OUT = "results/task1"
PRUNE = {f"{m}_s{int(s * 100)}": (m, s) for m in ("mag", "wanda") for s in (0.25, 0.5, 0.75)}
QUANT = {f"{k}_b{b}": (k, b) for k in ("q1", "awq") for b in (8, 4, 3)}
ALL = (["baseline"] + list(PRUNE) + ["wanda_24", "p3_s50", "p3_s75"] + list(QUANT) + ["q3_int4", "q3_int3"])
FULL_HS = {"baseline", "mag_s50", "wanda_s50", "p3_s50", "q1_b4", "q1_b3", "awq_b4", "awq_b3", "q3_int4", "q3_int3"}


def compress(name: str, model, calib, shp) -> tuple[dict, str]:
    if name == "baseline":
        return {"per_proj": [], "timing": {}}, "dense"
    if name in PRUNE:
        m, s = PRUNE[name]
        return methods.compress_prune(model, calib, "magnitude" if m == "mag" else "wanda",
                                      methods.uniform_counts(shp, s)), "sparse"
    if name == "wanda_24":
        return methods.compress_prune(model, calib, "wanda", {}, nm=True), "sparse"
    if name.startswith("p3_"):
        sel = load_json(f"{OUT}/selection/{name}.json")
        info = methods.compress_prune(model, calib, "wanda", methods.block_counts(shp, sel["block_sparsity"], sel["target"]))
        info["allocation"] = {k: sel[k] for k in ("measure", "lambda", "block_sparsity", "target")}
        return info, "sparse"
    nl = len(model.model.layers)
    if name in QUANT:
        k, b = QUANT[name]
        return methods.compress_quant(model, calib, [b] * nl, awq=(k == "awq")), "quant"
    if name.startswith("q3_"):
        sel = load_json(f"{OUT}/selection/{name}.json")
        info = methods.compress_quant(model, calib, sel["bits"], awq=True)
        info["allocation"] = {k: sel[k] for k in ("measure", "unit", "bits", "budget_bytes")}
        return info, "quant"
    raise KeyError(name)


def run_condition(name, model, tok, snap, data, shp, inv, args) -> dict:
    restore(model, snap)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    set_seed(SEED)
    t = Timer()
    info, kind = compress(name, model, data["calib"], shp)
    t_comp = t()
    peak_compress = gpu_peak()
    nnz = sum(int((m.weight != 0).sum()) for _, _, _, m in eligible(model))
    if kind == "dense":
        st = {"eligible_bytes": 2 * inv["eligible_params"], "eligible_numel": inv["eligible_params"],
              "nominal_bits_per_weight": 16.0}
    else:
        st = methods.eligible_storage(info["per_proj"], kind)
    st["other_bytes_fp16"] = inv["other_bytes_fp16"]
    st["total_bytes"] = st["eligible_bytes"] + inv["other_bytes_fp16"]
    st["dense_fp16_total_bytes"] = inv["dense_fp16_bytes"]
    st["effective_nonzero_eligible"] = nnz
    if kind == "quant":
        st["zero_fraction_after_rounding"] = 1 - nnz / inv["eligible_params"]
        st["achieved_sparsity"] = 0.0
    else:
        st["achieved_sparsity"] = 1 - nnz / inv["eligible_params"]
    st["format"] = {"dense": "dense FP16", "sparse": "1 mask bit per eligible weight + FP16 per nonzero, byte-aligned per matrix",
                    "quant": "bit-packed b-bit codes, per group of 128 input columns: FP16 scale + uint8 zero-point"}[kind]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t = Timer()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    wt = window_nll(model, data["wikitext2"], pad)
    c4 = window_nll(model, data["c4_val"], pad)
    dev = sequence_nll(model, data["dev"])
    n_hs = None if name in FULL_HS else min(512, len(data["hs"]) // 2)
    hs = hellaswag(model, tok, data["hs"][:n_hs] if n_hs else data["hs"])
    t_eval = t()
    peak_eval = gpu_peak()
    lat = latency(model, data["prompt"], reps=args.reps) if not args.skip_latency else None
    summary = {
        "condition": name, "kind": kind, "seed": SEED,
        "wikitext2": {k: wt[k] for k in ("N", "mean_nll", "ppl", "windows", "finite")},
        "c4_val": {k: c4[k] for k in ("N", "mean_nll", "ppl", "windows", "finite")},
        "dev_nll": {k: dev[k] for k in ("N", "mean_nll", "ppl")},
        "hellaswag": {"n": hs["n"], "acc": hs["acc"], "acc_norm": hs["acc_norm"]},
        "storage": st, "compress_time_s": t_comp, "compress_timing": info.get("timing", {}), "eval_time_s": t_eval,
        "peak_gpu_compress": peak_compress, "peak_gpu_eval": peak_eval, "latency": lat,
        "allocation": info.get("allocation"), "awq_alphas": info.get("alphas"),
        "per_proj": info["per_proj"],
    }
    save_json(f"{OUT}/conditions/{name}.json", summary)
    save_json(f"{OUT}/per_example/{name}.json", {
        "wikitext2": {"window_nll_sum": wt["window_nll_sum"], "window_tokens": wt["window_tokens"]},
        "c4_val": {"window_nll_sum": c4["window_nll_sum"], "window_tokens": c4["window_tokens"]},
        "dev_seq_nll_sum": dev["seq_nll_sum"], "hellaswag": hs["per_example"]})
    return summary


def load_data(tok) -> dict:
    calib, calib_rows = load_sequences("calibration")
    dev, dev_rows = load_sequences("development")
    c4v = load_windows("c4_val")
    prompt = torch.tensor([sum((w["token_ids"] for w in c4v), [])[:2048]])
    return {"calib": calib, "dev": dev, "calib_rows": calib_rows, "dev_rows": dev_rows,
            "wikitext2": load_windows("wikitext2"), "c4_val": c4v, "hs": hellaswag_examples(), "prompt": prompt}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="all")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    names = ALL if args.conditions == "all" else args.conditions.split(",")
    model, tok, rev = load_model()
    inv = param_inventory(model)
    snap = snapshot(model)
    data = load_data(tok)
    if args.smoke:
        global OUT
        OUT = "results/task1_smoke"
        data["hs"] = data["hs"][:16]
        data["wikitext2"], data["c4_val"] = data["wikitext2"][:12], data["c4_val"][:6]
        data["calib"], data["dev"] = data["calib"][:16], data["dev"][:8]
    shp = methods.shapes(model)
    save_json(f"{OUT}/setup.json", {
        "model": "Qwen/Qwen2.5-1.5B", "revision": rev, "env": env_info(), "dtype": "float16", "attn_implementation": "sdpa",
        "inventory": inv, "eligible_projections": list(methods.ELIGIBLE), "data_revisions": revisions(),
        "calibration_rows": data["calib_rows"], "development_rows": data["dev_rows"],
        "wikitext2_windows": len(data["wikitext2"]), "c4_val_windows": len(data["c4_val"]),
        "hellaswag_format": HELLASWAG_TASK, "hellaswag_full": sorted(FULL_HS),
        "quantizer": {"type": "asymmetric uniform, weight-only, per output row groups of 128 input columns",
                      "scale": "(max-min)/(2^b-1), stored FP16", "zero_point": "round(-min/scale) clipped to [0,2^b-1], stored uint8",
                      "rounding": "round-half-to-even (torch.round)", "clip": "none (full group range)",
                      "padding": "none needed: 1536 and 8960 divisible by 128", "packing": "codes bit-packed per row, little-endian"},
        "awq_grid": methods.AWQ_GRID})
    for name in names:
        if not args.force and repo_path(f"{OUT}/conditions/{name}.json").exists():
            print("skip", name, flush=True)
            continue
        s = run_condition(name, model, tok, snap, data, shp, inv, args)
        print(f"[{name}] wiki {s['wikitext2']['ppl']:.3f} c4 {s['c4_val']['ppl']:.3f} hs {s['hellaswag']['acc_norm']:.4f} "
              f"(n={s['hellaswag']['n']}) sparsity {s['storage']['achieved_sparsity']:.4f} bytes {s['storage']['total_bytes']:,} "
              f"compress {s['compress_time_s']:.0f}s eval {s['eval_time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
