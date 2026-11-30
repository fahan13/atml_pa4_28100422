from __future__ import annotations

import numpy as np

from common.utils import load_json, repo_path, save_json
from report.common import COLORS, fig_save, fmt_ci, paired_boot, plt, write_table
from task1_compress.calib import PROJ_GROUP

R = "results/task1"
NAMES = {"baseline": "FP16 baseline", "mag_s25": "P1 magnitude 25%", "mag_s50": "P1 magnitude 50%", "mag_s75": "P1 magnitude 75%",
         "wanda_s25": "P2 Wanda 25%", "wanda_s50": "P2 Wanda 50%", "wanda_s75": "P2 Wanda 75%", "wanda_24": "P2 Wanda 2:4",
         "p3_s50": "P3 non-uniform 50%", "p3_s75": "P3 non-uniform 75%", "q1_b8": "Q1 RTN INT8", "q1_b4": "Q1 RTN INT4",
         "q1_b3": "Q1 RTN INT3", "awq_b8": "Q2 AWQ INT8", "awq_b4": "Q2 AWQ INT4", "awq_b3": "Q2 AWQ INT3",
         "q3_int4": "Q3 mixed (INT4 budget)", "q3_int3": "Q3 mixed (INT3 budget)"}
ORDER = list(NAMES)


def cond(n):
    return load_json(f"{R}/conditions/{n}.json")


def per(n):
    return load_json(f"{R}/per_example/{n}.json")


def ppl_from(p, suite, idx):
    s = np.asarray(p[suite]["window_nll_sum"])[idx].sum()
    t = np.asarray(p[suite]["window_tokens"])[idx].sum()
    return np.exp(s / t)


def ppl_diff(a, b, suite):
    pa, pb = per(a), per(b)
    n = len(pa[suite]["window_nll_sum"])
    return paired_boot(lambda i: ppl_from(pa, suite, i) - ppl_from(pb, suite, i), n)


def hs_diff(a, b):
    ea = {e["order"]: e for e in per(a)["hellaswag"]}
    eb = {e["order"]: e for e in per(b)["hellaswag"]}
    common = sorted(set(ea) & set(eb))
    x = np.array([ea[o]["pred_norm"] == ea[o]["gold"] for o in common], float)
    y = np.array([eb[o]["pred_norm"] == eb[o]["gold"] for o in common], float)
    r = paired_boot(lambda i: x[i].mean() - y[i].mean(), len(common))
    r["n"] = len(common)
    return r


def main():
    C = {n: cond(n) for n in ORDER}
    base = C["baseline"]
    rows, js = [], {}
    for n in ORDER:
        c = C[n]
        st = c["storage"]
        lat = c["latency"]
        hs = c["hellaswag"]
        bhs = base["hellaswag"]["acc_norm"] if hs["n"] == 2000 else np.mean([e["pred_norm"] == e["gold"] for e in per("baseline")["hellaswag"][:512]])
        js[n] = {"wiki": c["wikitext2"]["ppl"], "c4": c["c4_val"]["ppl"], "hs_acc_norm": hs["acc_norm"], "hs_n": hs["n"],
                 "hs_delta": hs["acc_norm"] - bhs, "sparsity": st["achieved_sparsity"], "total_bytes": st["total_bytes"],
                 "bytes_frac": st["total_bytes"] / st["dense_fp16_total_bytes"], "bits": st["nominal_bits_per_weight"],
                 "compress_s": c["compress_time_s"], "calib_forward_s": c["compress_timing"].get("forward_stats_s", 0),
                 "peak_eval_gb": c["peak_gpu_eval"]["peak_allocated_gb"], "peak_compress_gb": c["peak_gpu_compress"]["peak_allocated_gb"],
                 "prefill512_ms": 1000 * lat["prefill_512_s"]["mean"], "prefill2048_ms": 1000 * lat["prefill_2048_s"]["mean"],
                 "decode_ms_tok": lat["decode_ms_per_token"]}
        if c["per_proj"]:
            w = np.array([p["rows"] * p["cols"] for p in c["per_proj"]], float)
            e = np.array([p["rel_out_err"] for p in c["per_proj"]])
            js[n]["calib_rel_err_mean"] = float(e.mean())
            js[n]["calib_rel_err_wmean"] = float((w * e).sum() / w.sum())
        j = js[n]
        rows.append([NAMES[n], f"{j['sparsity']:.3f}" if c["kind"] != "quant" else "--", f"{j['bits']:.2f}", f"{j['total_bytes'] / 1e9:.3f}",
                     f"{j['wiki']:.2f}", f"{j['c4']:.2f}", f"{100 * j['hs_acc_norm']:.1f} ({j['hs_n']})", f"{100 * j['hs_delta']:+.1f}"])
    write_table("t1_quality", ["Condition", "Sparsity", "Bits/w", "GB", "Wiki PPL", "C4 PPL", "HS acc$_n$ (n)", "$\\Delta$HS"], rows)
    rows = []
    for n in ORDER:
        j = js[n]
        rows.append([NAMES[n], f"{j['compress_s']:.0f}", f"{j['peak_compress_gb']:.2f}", f"{j['peak_eval_gb']:.2f}",
                     f"{j['prefill512_ms']:.0f}", f"{j['prefill2048_ms']:.0f}", f"{j['decode_ms_tok']:.1f}"])
    write_table("t1_resources", ["Condition", "Compress s", "Peak GB (compress)", "Peak GB (eval)", "Prefill 512 ms", "Prefill 2048 ms",
                                 "Decode ms/tok"], rows)
    boot = {}
    for a, b in [("p3_s50", "wanda_s50"), ("p3_s75", "wanda_s75"), ("q3_int4", "awq_b4"), ("q3_int3", "awq_b3"),
                 ("awq_b4", "q1_b4"), ("awq_b3", "q1_b3"), ("wanda_s50", "mag_s50"), ("wanda_24", "wanda_s50")]:
        boot[f"{a}-{b}"] = {"wiki_ppl": ppl_diff(a, b, "wikitext2"), "c4_ppl": ppl_diff(a, b, "c4_val"), "hs_acc_norm": hs_diff(a, b)}
    rows = [[k.replace("_", r"\_"), fmt_ci(v["wiki_ppl"], 2), fmt_ci(v["c4_ppl"], 2), fmt_ci({x: 100 * y for x, y in v["hs_acc_norm"].items() if x in ("point", "lo", "hi")}, 1)
             + f" ({v['hs_acc_norm']['n']})"] for k, v in boot.items()]
    write_table("t1_bootstrap", ["Difference", "$\\Delta$ Wiki PPL [95\\% CI]", "$\\Delta$ C4 PPL [95\\% CI]", "$\\Delta$ HS acc$_n$ pp (n)"], rows)
    sel = {s: load_json(f"{R}/selection/p3_s{s}.json") for s in (50, 75)}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    L = np.arange(28)
    for i, s in enumerate((50, 75)):
        d = sel[s]
        z = lambda v: (np.array(v) - min(v)) / (max(v) - min(v))
        ax[0].plot(L, z(d["sensitivity"]["block_dnll"]), "-o", ms=3, color=COLORS[i], label=f"block $\\Delta$NLL ({s}%)")
    ax[0].plot(L, z(sel[50]["sensitivity"]["owl_lod"]), "--", color="k", label="OWL outlier ratio")
    ax[0].set(xlabel="block", ylabel="normalised sensitivity", title="P3 sensitivity probes")
    ax[0].legend(frameon=False)
    for i, s in enumerate((50, 75)):
        ax[1].plot(L, sel[s]["block_sparsity"], "-o", ms=3, color=COLORS[i], label=f"target {s}% ({sel[s]['measure']}, $\\lambda$={sel[s]['lambda']})")
        ax[1].axhline(s / 100, color=COLORS[i], lw=0.8, ls=":")
    ax[1].set(xlabel="block", ylabel="block sparsity", title="P3 chosen allocation")
    ax[1].legend(frameon=False)
    for s, mk in ((50, "o"), (75, "s")):
        c = sel[s]["candidates"]
        for meas, col in (("owl_lod", COLORS[2]), ("block_dnll", COLORS[3])):
            xs = [x["lambda"] for x in c if x["measure"] == meas]
            ys = [x["dev_nll"] - sel[s]["uniform_wanda_dev_nll"] for x in c if x["measure"] == meas]
            ax[2].plot(xs, ys, marker=mk, color=col, label=f"{meas} {s}%")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set(xlabel="$\\lambda$", ylabel="dev NLL $-$ uniform Wanda", title="P3 development selection")
    ax[2].legend(frameon=False, ncol=2)
    fig_save(fig, "t1_p3_sensitivity")
    q = {b: load_json(f"{R}/selection/q3_int{b}.json") for b in (4, 3)}
    G = ["qkv", "o", "gateup", "down"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    dn = q[4]["sensitivity"]["block_dnll"]
    for i, b in enumerate(["2", "3", "4", "8"]):
        ax[0].semilogy(L, np.maximum(np.array(dn[b]), 1e-4), "-o", ms=3, color=COLORS[i], label=f"{b}-bit")
    ax[0].set(xlabel="block", ylabel="block $\\Delta$NLL (log)", title="Q3 sensitivity probes")
    ax[0].legend(frameon=False, ncol=2)
    for k, b in enumerate((4, 3)):
        bits = q[b]["bits"]
        M = np.array([[bl[g] if isinstance(bl, dict) else bl for g in G] for bl in bits]).T
        im = ax[1 + k].imshow(M, aspect="auto", cmap="viridis", vmin=2, vmax=8)
        ax[1 + k].set(yticks=range(4), yticklabels=G, xlabel="block", title=f"Q3 bits, INT{b} budget ({q[b]['measure']})")
    fig.colorbar(im, ax=ax[2], label="bits")
    fig_save(fig, "t1_q3_allocation")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for n in ORDER:
        j = js[n]
        mk = "o" if n.startswith(("mag", "wanda", "p3")) else "s" if n != "baseline" else "*"
        col = COLORS[0] if n.startswith("mag") else COLORS[1] if n.startswith("wanda") else COLORS[2] if n.startswith("p3") else \
            COLORS[3] if n.startswith("q1") else COLORS[4] if n.startswith("awq") else COLORS[6] if n.startswith("q3") else "k"
        ax[0].scatter(j["total_bytes"] / 1e9, j["wiki"], marker=mk, color=col, s=40)
        ax[0].annotate(n, (j["total_bytes"] / 1e9, j["wiki"]), fontsize=7, xytext=(3, 2), textcoords="offset points")
        if "calib_rel_err_wmean" in j:
            ax[1].scatter(j["calib_rel_err_wmean"], j["wiki"], marker=mk, color=col, s=40)
            ax[1].annotate(n, (j["calib_rel_err_wmean"], j["wiki"]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax[0].set(xscale="linear", yscale="log", xlabel="total packed bytes (GB)", ylabel="WikiText-2 PPL (log)", title="Quality vs storage")
    ax[1].set(xscale="log", yscale="log", xlabel="calibration relative output error (size-weighted)", ylabel="WikiText-2 PPL (log)",
              title="Calibration error vs held-out quality")
    fig_save(fig, "t1_quality_storage")
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.4), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    z = lambda v: (np.array(v) - min(v)) / (max(v) - min(v))
    for i, s in enumerate((50, 75)):
        ax[0, 0].plot(L, z(sel[s]["sensitivity"]["block_dnll"]), "-o", ms=3, color=COLORS[i], label=f"block $\\Delta$NLL probe ({s}%)")
    ax[0, 0].plot(L, z(sel[50]["sensitivity"]["owl_lod"]), "--", color="k", label="OWL outlier ratio")
    ax[0, 0].set(xlabel="block", ylabel="normalised sensitivity", title="(a) P3 sensitivity")
    ax[0, 0].legend(frameon=False, loc="upper center")
    for i, s in enumerate((50, 75)):
        ax[0, 1].plot(L, sel[s]["block_sparsity"], "-o", ms=3, color=COLORS[i], label=f"{s}% (OWL, $\\lambda$={sel[s]['lambda']})")
        ax[0, 1].axhline(s / 100, color=COLORS[i], lw=0.8, ls=":")
    ax[0, 1].set(xlabel="block", ylabel="block sparsity", title="(b) P3 selected sparsity")
    ax[0, 1].legend(frameon=False, loc="lower right")
    lab = {"mag_s50", "mag_s75", "wanda_s75", "p3_s75", "awq_b8", "wanda_s25"}
    for n in ORDER:
        j = js[n]
        if "calib_rel_err_wmean" not in j:
            continue
        mk = "o" if n.startswith(("mag", "wanda", "p3")) else "s"
        col = COLORS[0] if n.startswith("mag") else COLORS[1] if n.startswith("wanda") else COLORS[2] if n.startswith("p3") else \
            COLORS[3] if n.startswith("q1") else COLORS[4] if n.startswith("awq") else COLORS[6]
        ax[0, 2].scatter(j["calib_rel_err_wmean"], j["wiki"], marker=mk, color=col, s=30)
        if n in lab:
            ax[0, 2].annotate(n, (j["calib_rel_err_wmean"], j["wiki"]), fontsize=7.5, xytext=(3, 2), textcoords="offset points")
    ax[0, 2].set(xscale="log", yscale="log", xlabel="calibration layer-output error", ylabel="WikiText-2 PPL", title="(c) Calibration error vs held-out PPL")
    from matplotlib.lines import Line2D
    key = [("magnitude", "o", COLORS[0]), ("Wanda", "o", COLORS[1]), ("P3", "o", COLORS[2]),
           ("RTN", "s", COLORS[3]), ("AWQ", "s", COLORS[4]), ("Q3", "s", COLORS[6])]
    ax[0, 2].legend(handles=[Line2D([], [], ls="", marker=m, color=c, label=l) for l, m, c in key], frameon=False, fontsize=8,
                    ncol=2, loc="upper left")
    for i, b in enumerate(["2", "3", "4", "8"]):
        ax[1, 0].semilogy(L, np.maximum(np.array(dn[b]), 1e-4), "-o", ms=3, color=COLORS[i], label=f"{b}-bit")
    ax[1, 0].set(xlabel="block", ylabel="block $\\Delta$NLL", title="(d) Q3 sensitivity (single-block AWQ)", ylim=(5e-5, 2))
    ax[1, 0].legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    for k, b in enumerate((4, 3)):
        M = np.array([[bl[g] if isinstance(bl, dict) else bl for g in G] for bl in q[b]["bits"]]).T
        im = ax[1, 1 + k].imshow(M, aspect="auto", cmap="viridis", vmin=2, vmax=8)
        ax[1, 1 + k].set(yticks=range(4), yticklabels=G, xlabel="block", title=f"({'ef'[k]}) Q3 bits, INT{b} budget")
    fig.colorbar(im, ax=ax[1, 2], label="bits")
    fig.tight_layout()
    fig_save(fig, "t1_main")
    dg = load_json(f"{R}/selection/p3_diagnostics.json")["per_projection"]
    projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    for i, s in enumerate((25, 50, 75)):
        ax[0].bar(np.arange(7) + (i - 1) * 0.27, [np.mean([r[f"overlap_s{s}"] for r in dg if r["proj"] == p]) for p in projs], 0.27,
                  color=COLORS[i], label=f"{s}% sparsity")
    ax[0].set(xticks=range(7), xticklabels=[p.replace("_proj", "") for p in projs], ylabel="mask overlap", ylim=(0.75, 1.0))
    ax[0].set_title("Magnitude vs Wanda pruned-set overlap", pad=22)
    ax[0].legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    for i, (g, lb) in enumerate((("qkv", "q/k/v input"), ("o", "o input"), ("gateup", "gate/up input"), ("down", "down input"))):
        p = next(p for p in projs if PROJ_GROUP[p] == g)
        ax[1].plot(L, [r["colnorm_max_over_median"] for r in dg if r["proj"] == p], label=lb, color=COLORS[i])
    ax[1].set(yscale="log", xlabel="block", ylabel="max / median $\\|X_j\\|_2$", title="Input-channel outliers (per input group)")
    ax[1].legend(frameon=False, ncol=2)
    fig_save(fig, "t1_wanda_vs_magnitude")
    show = ["baseline", "mag_s50", "wanda_s50", "p3_s50", "wanda_24", "q1_b3", "awq_b3"]
    P = {n: {e["order"]: e for e in per(n)["hellaswag"]} for n in show}
    pick = [o for o in sorted(P["baseline"]) if o in P["wanda_24"] and P["baseline"][o]["pred_norm"] == P["baseline"][o]["gold"]
            and P["mag_s50"][o]["pred_norm"] != P["wanda_s50"][o]["pred_norm"]][:4]
    from task1_compress.data import hellaswag_examples
    ex = {e["order"]: e for e in hellaswag_examples()}
    qual = []
    for o in pick:
        row = {"order": o, "query": ex[o]["query"], "choices": ex[o]["choices"], "gold": ex[o]["gold"], "scores": {}}
        for n in show:
            e = P[n][o]
            row["scores"][n] = {"norm_ll": [l / c for l, c in zip(e["ll"], e["char_len"])], "pred": e["pred_norm"]}
        qual.append(row)
    save_json("results/analysis/task1_qualitative.json", {"rule": "first 4 examples (by order, within the 512 diagnostic subset) where the "
                                                           "baseline is correct and magnitude-50% and Wanda-50% predict different endings",
                                                           "examples": qual})
    rows = []
    for r in qual:
        rows.append([str(r["order"]), str(r["gold"])] + [str(r["scores"][n]["pred"]) for n in show])
    write_table("t1_qualitative", ["HS order", "gold"] + [s.replace("_", r"\_") for s in show], rows)
    save_json("results/analysis/task1_summary.json", {"conditions": js, "bootstrap": boot})
    print("task1 done", {k: (round(v["wiki"], 2), round(v["hs_acc_norm"], 3)) for k, v in js.items()})
    for k, v in boot.items():
        print(k, fmt_ci(v["wiki_ppl"], 2), fmt_ci(v["hs_acc_norm"], 3))


if __name__ == "__main__":
    main()
