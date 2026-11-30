from __future__ import annotations

import glob
import json
from collections import defaultdict

import numpy as np

from common.utils import load_json, read_jsonl, repo_path, save_json
from report.common import COLORS, fig_save, fmt_ci, paired_boot, plt, write_table

A, Bp, Cp = "results/task2/part_a", "results/task2/part_b", "results/task2/part_c"


def part_a():
    corr = load_json(f"{A}/correctness.json")
    tim = load_json(f"{A}/timing.json")
    be = load_json(f"{A}/backends.json")
    impls = ["dense", "tiled128", "sdpa_efficient", "sdpa_math"]
    rows = []
    for dt in ("float32", "float16"):
        for L in (256, 1024, 4096):
            r = {c["impl"]: c for c in corr["cases"] if c["L"] == L and c["dtype"] == dt}
            rows.append([dt.replace("float", "fp"), str(L)] + [f"{r[i]['out_rel']:.1e} / {max(r[i]['grad_rel']):.1e}" if i in r and "out_rel" in r[i] else "--" for i in impls])
    write_table("t2a_error", ["dtype", "L"] + ["dense", "tiled (128)", "SDPA mem-eff.", "SDPA math"], rows)
    rows = [[k.split("_")[0], k.split("_")[1].replace("float", "fp"), v.split(":")[0]] for k, v in be.items() if k.endswith(("float32", "float16"))]
    rows.append(["default", "fp16", "mem-efficient (cutlass sm75 fmha kernel, profiler)"])
    write_table("t2a_backends", ["SDPA backend", "dtype", "status on T4 (sm75)"], rows, colspec="lll")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    names = {"dense": "dense (explicit)", "tiled128": "tiled (Python)", "sdpa_efficient": "SDPA mem-efficient", "sdpa_math": "SDPA math"}
    for i, im in enumerate(names):
        for mode, ls in (("fwd", "-"), ("fwd+bwd", "--")):
            pts = sorted((r["L"], r["time_s"]["mean"] * 1000) for r in tim["rows"] if r["impl"] == im and r["dtype"] == "float16" and r["mode"] == mode and "time_s" in r)
            if pts:
                ax[0 if mode == "fwd" else 1].loglog(*zip(*pts), ls, marker="o", ms=3, color=COLORS[i], label=names[im])
        pts = sorted((r["L"], r["peak_alloc_gb"]) for r in tim["rows"] if r["impl"] == im and r["dtype"] == "float16" and r["mode"] == "fwd+bwd" and "time_s" in r)
        if pts:
            ax[2].loglog(*zip(*pts), "-o", ms=3, color=COLORS[i], label=names[im])
    ax[0].set(xlabel="sequence length L", ylabel="ms", title="Forward latency (FP16)")
    ax[1].set(xlabel="sequence length L", ylabel="ms", title="Forward + backward latency (FP16)")
    ax[2].set(xlabel="sequence length L", ylabel="GB above inputs", title="Peak allocated memory (fwd+bwd, FP16)")
    ax[0].legend(frameon=False)
    import matplotlib.ticker as mt
    for a in ax:
        a.set_xticks([256, 1024, 4096, 8192])
        a.xaxis.set_major_formatter(mt.FixedFormatter(["256", "1k", "4k", "8k"]))
        a.xaxis.set_minor_formatter(mt.NullFormatter())
    fig_save(fig, "t2a_latency_memory")
    oom = [f"{r['impl']} {r['dtype']} L={r['L']} {r['mode']}: {r.get('error') or r.get('skipped')}" for r in tim["rows"] if "time_s" not in r and "flash" not in r["impl"] and "cudnn" not in r["impl"]]
    return {"unsupported_or_skipped": oom, "causality": corr["causality_perturb_future_kv"], "extreme": corr["extreme_scores"],
            "all_masked": corr["all_masked_row"], "tiles": corr["tile_sizes_L512"]}


RUNS = [("dense", 4, "mixed"), ("dense", 8, "mixed"), ("dense", 16, "mixed"), ("dense", 16, "near"), ("window", 4, "near"), ("window", 8, "near"),
        ("window", 16, "near"), ("window", 16, "mixed"), ("linear", 4, "mixed"), ("linear", 8, "mixed"), ("linear", 16, "mixed"),
        ("dilated", 4, "mixed"), ("dilated", 16, "mixed"), ("hybrid", 16, "mixed")]


def part_b():
    out = {}
    rows = []
    for kind, k, reg in RUNS:
        fs = [load_json(f) for f in sorted(glob.glob(f"{Bp}/runs/{kind}_K{k}_{reg}_s*/final.json"))]
        acc = {r: np.array([f["test"][f"K{k}_{r}"]["acc"] for f in fs]) for r in ("near", "far", "mixed")}
        out[f"{kind}_K{k}_{reg}"] = {"seeds": [f["seed"] for f in fs], **{r: v.tolist() for r, v in acc.items()},
                                     "params": fs[0]["params"], "train_s": [f["train_s"] for f in fs], "peak_gb": [f["peak_gpu_gb"] for f in fs]}
        if kind == "dense":
            out[f"{kind}_K{k}_{reg}"]["test_window_mask"] = {r: [f["test_with_window64_mask_at_test"][f"K{k}_{r}"]["acc"] for f in fs] for r in ("near", "far", "mixed")}
        cell = lambda v: f"{v.mean():.3f} $\\pm$ {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"
        rows.append([kind, f"{k}", f"{1 / k:.3f}", reg, cell(acc["near"]), cell(acc["far"]), cell(acc["mixed"]), " ".join(f"{x:.2f}" for x in acc["mixed"]),
                     f"{np.mean(out[f'{kind}_K{k}_{reg}']['train_s']):.0f}"])
    write_table("t2b_accuracy", ["Model", "K", "1/K", "trained on", "near", "far", "mixed", "mixed per seed", "train s"], rows, colspec="lrrlrrrlr")
    rows = []
    for k, reg in ((4, "mixed"), (8, "mixed"), (16, "mixed"), (16, "near")):
        d = out[f"dense_K{k}_{reg}"]
        w = out.get(f"window_K{k}_near") if reg == "mixed" else out.get("window_K16_near")
        rows.append([f"dense K={k} ({reg})", *(f"{np.mean(d[r]):.3f} $\\to$ {np.mean(d['test_window_mask'][r]):.3f}" for r in ("near", "far", "mixed")),
                     (f"{np.mean(w['near']):.3f} / {np.mean(w['far']):.3f}" if w else "--")])
    write_table("t2b_mask_control", ["Trained dense model", "near (dense $\\to$ +W64 at test)", "far", "mixed", "trained W64: near / far"], rows, colspec="lrrrr")
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.3), sharey=True)
    groups = {"dense": ax[0], "window": ax[1], "linear": ax[2], "dilated": ax[3]}
    ci = 0
    for kind, k, reg in RUNS:
        a = groups.get(kind, ax[3])
        curves = []
        for f in sorted(glob.glob(f"{Bp}/runs/{kind}_K{k}_{reg}_s*/curve.jsonl")):
            c = read_jsonl(f)
            curves.append(([x["update"] for x in c], [x["loss"] for x in c]))
        col = COLORS[(4 if kind == "hybrid" else {4: 0, 8: 1, 16: 2}[k] + (3 if reg == "near" and kind == "dense" else 0)) % 8]
        ls = "--" if kind == "window" and reg == "mixed" else "-"
        for u, l in curves:
            a.plot(u, l, color=col, ls=ls, alpha=0.8, lw=1)
    titles = {"dense": "dense (trained mixed)", "window": "window W64 (trained near)", "linear": "linear (trained mixed)",
              "dilated": "dilated (trained mixed) + hybrid"}
    for name, a in groups.items():
        a.set(xlabel="update", title=titles[name])
    ax[0].set_ylabel("training loss (3 seeds)")
    from matplotlib.lines import Line2D
    key = [Line2D([], [], color=COLORS[0], label="K=4"), Line2D([], [], color=COLORS[1], label="K=8"),
           Line2D([], [], color=COLORS[2], label="K=16"), Line2D([], [], color=COLORS[5], label="dense K=16 trained near"),
           Line2D([], [], color=COLORS[2], ls="--", label="window K=16 trained mixed"), Line2D([], [], color=COLORS[4], label="hybrid K=16")]
    fig.legend(handles=key, frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig_save(fig, "t2b_learning_curves")
    bins = ["0-32", "32-64", "64-128", "128-256"]
    models = [("dense", 16, "mixed"), ("dense", 16, "near"), ("window", 16, "near"), ("linear", 16, "mixed"), ("dilated", 4, "mixed"), ("hybrid", 16, "mixed")]
    fig, ax = plt.subplots(2, 3, figsize=(12, 5.6), sharex=True, sharey=True, constrained_layout=True)
    for a, (kind, k, reg) in zip(ax.flat, models):
        fs = [load_json(f) for f in sorted(glob.glob(f"{Bp}/runs/{kind}_K{k}_{reg}_s*/final.json"))]
        M = np.array([[np.mean([f["test"].get(f"K{kk}_dist{b}", {"acc": np.nan})["acc"] for f in fs]) for b in bins] for kk in (4, 8, 16)])
        im = a.imshow(M, vmin=0, vmax=1, cmap="magma", aspect="auto")
        for i in range(3):
            for j in range(4):
                a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if M[i, j] < 0.6 else "k")
        a.set(xticks=range(4), xticklabels=bins, yticks=range(3), yticklabels=["K=4", "K=8", "K=16"], title=f"{kind} K{k} {reg}")
        a.tick_params(axis="x", labelsize=8)
    for a in ax[1]:
        a.set_xlabel("key-query distance")
    for a in ax[:, 0]:
        a.set_ylabel("test K")
    fig.colorbar(im, ax=ax, shrink=0.9, label="accuracy")
    fig_save(fig, "t2b_distance_load_heatmap")
    chk = load_json(f"{Bp}/generator_checks.json")
    sw = load_json(f"{Bp}/inference_sweep.json")
    rows = [["dense", f"{chk['pairs_per_head']['dense']:,}", f"{chk['accessible_per_query_mean']['dense']:.1f}", f"{chk['state']['dense_kv_cache_bytes_per_layer_T256']:,} (KV cache, grows with T)"],
            ["window W=64", f"{chk['pairs_per_head']['window64']:,}", f"{chk['accessible_per_query_mean']['window64']:.1f}", f"{chk['state']['window64_buffer_bytes_per_layer']:,}"],
            ["dilated (2 local + 2 stride-4 heads)", f"{chk['pairs_per_head']['window64']:,} / {chk['pairs_per_head']['dilated_stride4']:,}", f"{chk['accessible_per_query_mean']['dilated_model_union']:.1f} (union)", "--"],
            ["linear ELU+1", "0 (state)", "all (compressed)", f"{chk['state']['linear_state_bytes_per_layer']:,}"],
            ["hybrid (W=47 + linear, gated)", f"{chk['pairs_per_head']['hybrid_local47']:,} + state", "47 + compressed", f"{chk['state']['hybrid_bytes_per_layer']:,}"]]
    write_table("t2b_theory", ["Mechanism", "pairs/head (T=256)", "positions/query", "persistent state B/layer (FP32)"], rows, colspec="lrrr")
    rows = []
    for T in (256, 1024, 4096, 8192):
        r = {x["op"]: x for x in sw["rows"] if x["T"] == T}
        rows.append([str(T)] + [f"{1000 * r[o]['mean_s']:.1f} / {r[o]['peak_extra_gb']:.2f}" for o in ("dense_sdpa_causal", "window64_dense_bool_mask", "dilated_dense_bool_mask", "linear_cumsum_prefix", "hybrid")])
    write_table("t2b_sweep", ["T", "dense SDPA", "window (bool mask)", "dilated (bool mask)", "linear (prefix)", "hybrid"], rows)
    out["generator_checks"] = {k: v for k, v in chk.items() if k not in ("state", "pairs_per_head", "accessible_per_query_mean")}
    return out


POL = ["full", "sink_recent", "qa_evict", "int4_token", "int4_kivi", "hybrid"]
PN = {"full": "FP16 reference", "sink_recent": "Sink+recent eviction", "qa_evict": "Question-aware eviction", "int4_token": "INT4 token-wise K,V",
      "int4_kivi": "INT4 channel-K / token-V", "hybrid": "Hybrid FP16 + INT2"}


def part_c():
    recs = read_jsonl(f"{Cp}/records.jsonl.gz")
    by = defaultdict(dict)
    for r in recs:
        by[r["id"]][r["policy"]] = r
    ids = sorted(by)
    ref_ok = {i: by[i]["full"]["correct"] for i in ids}
    rows, js = [], {}
    for p in POL:
        x = [by[i][p] for i in ids]
        a = np.array([r["correct"] for r in x], float)
        js[p] = {"acc": a.mean(), "acc_given_ref_correct": np.mean([r["correct"] for r, i in zip(x, ids) if ref_ok[i]]),
                 "ref_nll": np.mean([r["ref_answer_nll"] for r in x]), "kl_first": np.mean([r.get("kl_first", 0) for r in x]),
                 "kl_tf": np.mean([r.get("kl_teacher_forced_mean", 0) for r in x]),
                 "evidence": np.mean([r["evidence_retained_fp16"] for r in x]) if p in ("sink_recent", "qa_evict", "hybrid") else None,
                 "bytes_mb": np.mean([r["bytes"] for r in x]) / 1e6, "frac": np.mean([r["fraction_of_fp16"] for r in x]),
                 "frac_min": np.min([r["fraction_of_fp16"] for r in x]), "frac_max": np.max([r["fraction_of_fp16"] for r in x]),
                 "over_budget": int(sum(r["bytes"] > r["budget_bytes"] for r in x)) if p != "full" else 0,
                 "k_err": np.mean([r["k_rel_err"] for r in x]) if "k_rel_err" in x[0] else None,
                 "v_err": np.mean([r["v_rel_err"] for r in x]) if "v_rel_err" in x[0] else None,
                 "prefill_s": np.mean([r["prefill_s"] for r in x]), "scoring_s": np.mean([r["scoring_s"] for r in x]),
                 "compress_s": np.mean([r["compress_s"] for r in x]), "suffix_s": np.mean([r["suffix_s"] for r in x]),
                 "decode_s": np.mean([r["decode_s"] for r in x]), "peak_gb": np.mean([r["peak_alloc_gb_after_prefill"] for r in x]),
                 "prefill_peak_gb": np.mean([r["prefill_peak_gb"] for r in x]), "shared_mb": np.mean([r["shared_suffix_generated_fp16_bytes"] for r in x]) / 1e6}
        j = js[p]
        rows.append([PN[p], f"{100 * j['acc']:.1f}", f"{100 * j['acc_given_ref_correct']:.1f}", f"{j['ref_nll']:.3f}", f"{j['kl_first']:.3f}",
                     f"{j['kl_tf']:.3f}", f"{100 * j['evidence']:.1f}" if j["evidence"] is not None else "--",
                     f"{j['bytes_mb']:.1f}", f"{j['frac']:.3f}"])
    write_table("t2c_main", ["Cache (matched INT4 budget)", "EM \\%", "EM | ref ok", "ref NLL", "KL first", "KL TF", "evidence \\%", "MB", "frac FP16"], rows)
    boot = {}
    for a, b in [("qa_evict", "sink_recent"), ("int4_kivi", "int4_token"), ("hybrid", "qa_evict"), ("hybrid", "int4_kivi"), ("sink_recent", "full")]:
        x = np.array([by[i][a]["correct"] for i in ids], float)
        y = np.array([by[i][b]["correct"] for i in ids], float)
        nx = np.array([by[i][a]["ref_answer_nll"] for i in ids])
        ny = np.array([by[i][b]["ref_answer_nll"] for i in ids])
        boot[f"{a}-{b}"] = {"em": paired_boot(lambda i: x[i].mean() - y[i].mean(), len(ids)),
                            "nll": paired_boot(lambda i: nx[i].mean() - ny[i].mean(), len(ids))}
    write_table("t2c_bootstrap", ["Difference", "$\\Delta$ EM [95\\% CI]", "$\\Delta$ ref NLL [95\\% CI]"],
                [[k.replace("_", r"\_"), fmt_ci(v["em"], 3), fmt_ci(v["nll"], 2)] for k, v in boot.items()])
    rows = []
    for fac, vals in (("context_target", (2048, 4096)), ("position", ("start", "middle", "end")), ("distractors", (0, 2, 8))):
        for v in vals:
            sel = [i for i in ids if by[i]["full"][fac] == v]
            rows.append([f"{fac.replace('_target', '').replace('_', ' ')} = {v}", str(len(sel))] +
                        [f"{100 * np.mean([by[i][p]['correct'] for i in sel]):.0f}" for p in POL])
    write_table("t2c_breakdown", ["Cell", "n"] + [PN[p].replace("eviction", "evict.") for p in POL], rows)
    rows = []
    for p in POL:
        j = js[p]
        rows.append([PN[p], f"{1000 * j['prefill_s']:.0f}", f"{1000 * j['scoring_s']:.0f}", f"{1000 * j['compress_s']:.1f}", f"{1000 * j['suffix_s']:.0f}",
                     f"{1000 * j['decode_s']:.0f}", f"{j['prefill_peak_gb']:.2f}", f"{j['peak_gb']:.2f}", f"{j['bytes_mb']:.1f} + {j['shared_mb']:.1f}"])
    write_table("t2c_timing", ["Cache", "prefill ms", "scoring ms", "compress ms", "suffix ms", "decode ms", "prefill peak GB", "post-prefill peak GB", "cache MB + shared"], rows)
    sysj = load_json(f"{Cp}/systems.json")
    rows = [[str(r["batch"]), str(r["L"]), r["layout"], f"{r['serialized_bytes'] / 1e6:.1f} ({r['serialized_bytes'] == r['formula_bytes']})",
             f"{r['fp16_bytes'] / 1e6:.1f}", f"{1000 * r['pack_s']['mean']:.1f}", f"{1000 * r['unpack_s']['mean']:.1f}",
             f"{1000 * r['decode_step_fp16_s']['mean']:.1f}", f"{1000 * r['decode_step_unpack_s']['mean']:.1f}",
             f"{r['peak_alloc_gb_fp16_step']:.2f} / {r['peak_alloc_gb_unpack_step']:.2f}"] for r in sysj["rows"]]
    write_table("t2c_systems", ["B", "L", "layout", "packed MB (=formula)", "FP16 MB", "pack ms", "unpack ms", "step FP16 ms", "step unpack ms", "peak GB fp16/unpack"], rows)
    val = load_json(f"{Cp}/validation.json")
    al = []
    from task2_attn.kvcache import build
    for i in ids:
        r = by[i]
        if "kept_positions" not in r.get("qa_evict", {}):
            continue
        al.append({"id": i, "gold": r["full"]["gold"], "evidence_positions": r["qa_evict"]["evidence_positions"],
                   "generations": {p: r[p]["generated"] for p in POL},
                   "fp16_kept": {p: r[p]["kept_positions"] for p in ("sink_recent", "qa_evict", "hybrid")}})
    save_json("results/analysis/task2_aligned_generations.json", {"rule": "first 12 prompt ids (sorted)", "cases": al})
    if al:
        fig, ax = plt.subplots(3, 1, figsize=(12, 3.8), sharex=True)
        c = al[0]
        L = max(max(v) for v in c["fp16_kept"].values()) + 1
        for a, p in zip(ax, ("sink_recent", "qa_evict", "hybrid")):
            m = np.zeros(L)
            m[c["fp16_kept"][p]] = 1
            a.imshow(m[None], aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
            a.axvspan(min(c["evidence_positions"]), max(c["evidence_positions"]), color="red", alpha=0.4)
            a.set(yticks=[])
            a.set_ylabel(f"{PN[p]}\noutput '{c['generations'][p].strip()[:20]}'", rotation=0, ha="right", va="center", fontsize=9)
        ax[-1].set_xlabel(f"context position ({c['id']}, gold {c['gold']}; red = evidence span; black = kept in FP16)")
        fig_save(fig, "t2c_selection_masks")
    return {"policies": js, "bootstrap": boot, "validation": [{k: v for k, v in x.items() if k not in ("hf_generate", "ours_full_cache")} for x in val["cases"]]}


def main():
    out = {"part_a": part_a(), "part_b": part_b(), "part_c": part_c()}
    save_json("results/analysis/task2_summary.json", out)
    print(json.dumps(out["part_c"]["bootstrap"], default=str)[:1500])


if __name__ == "__main__":
    main()
