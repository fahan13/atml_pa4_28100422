from __future__ import annotations

import glob
from collections import defaultdict

import numpy as np

from common.utils import load_json, read_jsonl, repo_path, save_json
from report.common import COLORS, fig_save, fmt_ci, paired_boot, plt, write_table

T3 = "results/task3"
DRAFTS = ["original", "off_6304", "off_6305", "on_6304", "on_6305"]
DN = {"original": "original", "off_6304": "off-policy s6304", "off_6305": "off-policy s6305", "on_6304": "on-policy s6304", "on_6305": "on-policy s6305"}


def toy():
    t = load_json(f"{T3}/sampler/toy_markov.json")
    rows = []
    for k in ("exact_gamma1", "exact_gamma2", "exact_gamma4", "negative_control_gamma2", "target_only_reference", "draft_equals_target"):
        x = t[k]["test"]
        rows.append([k.replace("_", " "), f"{x['chi2']:.1f}", str(x["df"]), f"{x['p']:.3g}", f"{x['max_abs_freq_gap']:.4f}"])
    p = repo_path(f"{T3}/sampler/toy_markov_1M_followup.json")
    if p.exists():
        f = load_json(p)
        for k, v in f.items():
            if isinstance(v, dict) and "test" in v:
                rows.append([k.replace("_", " "), f"{v['test']['chi2']:.1f}", str(v["test"]["df"]), f"{v['test']['p']:.3g}", f"{v['test']['max_abs_freq_gap']:.4f}"])
    write_table("t3_toy", ["Check (order-2 Markov, V=3, length 3)", "$\\chi^2$", "df", "p", "max |freq gap|"], rows)
    return {"edge_cases": t["edge_cases"]}


def distill():
    out = {}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    rows = []
    for i, tag in enumerate(["off_6304", "off_6305", "on_6304", "on_6305"]):
        s = load_json(f"{T3}/distill/{tag}/summary.json")
        u = read_jsonl(f"{T3}/distill/{tag}/updates.jsonl")
        x = np.cumsum([r["tokens"] for r in u])
        y = np.array([r["kl_per_token"] for r in u])
        sm = np.convolve(y, np.ones(5) / 5, mode="same")
        ax[0].plot(x, sm, color=COLORS[i], label=tag, ls="--" if tag == "off_6305" else "-", lw=1.6 if tag.startswith("off") else 1, alpha=1 if tag.startswith("off") else 0.8)
        pres = read_jsonl(f"{T3}/distill/{tag}/presentations.jsonl")
        trunc = np.mean([p["termination"] == "cap" for p in pres if p["domain"] == "math"])
        T = s["timing"]
        out[tag] = {"trainable": s["lora"]["trainable_params"], "student_params": s["student_params"], "updates": s["updates"],
                    "presentations": s["presentations"], "kl_first10": float(y[:10].mean()), "kl_last10": float(y[-10:].mean()),
                    "math_cap_frac": float(trunc), "timing": T, "skipped": s["skipped_updates"], "merge_check": s["merge_check"]}
        rows.append([tag, f"{s['lora']['trainable_params']:,}", str(s["updates"]), str(s["presentations"]), f"{y[:10].mean():.3f} $\\to$ {y[-10:].mean():.3f}",
                     f"{T['teacher_pool_generation_s']:.0f}", f"{T['student_generation_s']:.0f}", f"{T['teacher_scoring_s']:.0f}",
                     f"{T['student_fwd_bwd_s'] - T['teacher_scoring_s']:.0f}", f"{T['optimizer_s']:.0f}", f"{T['train_total_s']:.0f}", f"{T['merge_s']:.2f}",
                     f"{100 * trunc:.0f}"])
    for i, tag in enumerate(["off_6304", "on_6304"]):
        pres = read_jsonl(f"{T3}/distill/{tag}/presentations.jsonl")
        ax[1].hist([p["response_len"] for p in pres if p["domain"] == "math"], bins=30, alpha=0.6, color=COLORS[i * 2], label=f"{tag} math responses")
    ax[0].set(xlabel="teacher-scored tokens", ylabel="forward KL per token (5-update mean)", title="Distillation loss", ylim=(0.03, 0.40))
    ax[0].legend(frameon=False, ncol=2, loc="upper center", fontsize=8, handlelength=2.5)
    ax[1].set(xlabel="response tokens (cap 192)", ylabel="count", title="Training response lengths")
    ax[1].legend(frameon=False)
    fig_save(fig, "t3_distill")
    write_table("t3_distill", ["Run", "LoRA params", "updates", "pres.", "KL first$\\to$last 10", "teacher pool s", "student gen s",
                               "teacher score s", "student fwd/bwd s", "optim s", "total train s", "merge s", "math cap \\%"], rows)
    out["student_total_params"] = out["off_6304"]["student_params"]
    return out


def align():
    S = load_json(f"{T3}/align/summary.json")["rows"]
    get = {(r["bank"], r["draft"], r["split"], r["bin"]): r for r in S}
    banks = ["teacher", "original_draft", "exact_spec_original_gamma4", "student_off_6304", "student_off_6305", "student_on_6304", "student_on_6305"]
    rows = []
    for b in banks:
        for d in DRAFTS:
            r = get[(b, d, "all", "all")]
            rows.append([b.replace("_", r"\_"), DN[d], f"{r['fwd_kl']:.3f}", f"{r['rev_kl']:.3f}", f"{r['tv']:.3f}", f"{r['exp_accept']:.3f}", f"{r['greedy_agree']:.3f}"])
        rows.append("MID")
    write_table("t3_align", ["Prefix bank", "Draft", "fwd KL", "rev KL", "TV", "1$-$TV", "greedy agree"], rows[:-1], colspec="llrrrrr")
    rows = []
    for b in ("teacher", "exact_spec_original_gamma4"):
        for sp in ("math", "familiar", "shifted"):
            rows.append([b.replace("_", r"\_"), sp] + [f"{get[(b, d, sp, 'all')]['exp_accept']:.3f}" for d in DRAFTS])
    write_table("t3_align_split", ["Bank", "split"] + [DN[d] for d in DRAFTS], rows, colspec="ll" + "r" * 5)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))
    bins = ["1-16", "17-32", "33-64", "65-192"]
    for i, d in enumerate(DRAFTS):
        ax[0].plot(bins, [get[("teacher", d, "math", b)]["exp_accept"] for b in bins], "-o", color=COLORS[i], label=DN[d])
        ax[1].plot(bins, [get[("teacher", d, "familiar", b)]["exp_accept"] if ("teacher", d, "familiar", b) in get else np.nan for b in bins], "-o", color=COLORS[i])
    ax[0].set(title="teacher bank, math", xlabel="response position", ylabel="expected acceptance 1$-$TV")
    ax[1].set(title="teacher bank, short familiar", xlabel="response position")
    ax[0].legend(frameon=False, fontsize=8)
    recs = read_jsonl(f"{T3}/align/records.jsonl.gz")
    BN = {"teacher": "teacher", "exact_spec_original_gamma4": "exact spec $\\gamma$=4", "original_draft": "original draft"}
    for i, b in enumerate(BN):
        ent = [r["target_entropy"] for r in recs if r["bank"] == b and r["draft"] == "original"]
        ax[2].hist(ent, bins=np.arange(0, max(ent) + 0.1, 0.1), histtype="step", density=True, color=COLORS[i], label=BN[b], lw=1.5)
    ax[2].set(xlabel="target next-token entropy at bank prefix", ylabel="density", title="Target vs speculative prefix statistics", xlim=(0, 2.5))
    ax[2].legend(frameon=False, fontsize=8)
    fig_save(fig, "t3_alignment")
    cons = {}
    for b in ("teacher", "exact_spec_original_gamma4", "original_draft"):
        meta = load_json(f"{T3}/banks/{b}_meta.json")
        rs = read_jsonl(f"{T3}/banks/{b}.jsonl.gz")
        lens = {r["prompt_id"]: r["source_length"] for r in rs}
        stops = {r["prompt_id"]: r["stop"] for r in rs}
        ent = [r["target_entropy"] for r in recs if r["bank"] == b and r["draft"] == "original"]
        cons[b] = {"mean_source_len": float(np.mean(list(lens.values()))), "eos_frac": float(np.mean([s == "eos" for s in stops.values()])),
                   "mean_target_entropy": float(np.mean(ent)), "records": meta["records"],
                   "exp_accept_original": get[(b, "original", "all", "all")]["exp_accept"]}
    return {"consistency": cons}


def spec():
    runs = read_jsonl(f"{T3}/spec/A_runs.jsonl") + read_jsonl(f"{T3}/spec/B_runs.jsonl")
    cm = load_json(f"{T3}/spec/cost_model.json")["isolated_step_timing"]["256"]
    S = load_json(f"{T3}/align/summary.json")["rows"]
    exp_acc = {r["draft"]: r["exp_accept"] for r in S if r["bank"] == "teacher" and r["split"] == "all" and r["bin"] == "all"}
    by = defaultdict(list)
    for r in runs:
        by[(r["draft"], r["gamma"])].append(r)
    rows, rows2, js = [], [], {}
    for d in DRAFTS:
        for g in (2, 4):
            x = by[(d, g)]
            prop = sum(r["spec"]["proposed"] for r in x)
            acc = sum(r["spec"]["accepted"] for r in x)
            exm = sum(r["spec"]["examined"] for r in x)
            pr = sorted({r["prompt_id"] for r in x})
            sp = {p: np.mean([r["spec"]["tok_per_s"] for r in x if r["prompt_id"] == p]) for p in pr}
            tp = {p: np.mean([r["target"]["tok_per_s"] for r in x if r["prompt_id"] == p]) for p in pr}
            a, b = np.array([sp[p] for p in pr]), np.array([tp[p] for p in pr])
            ratio = paired_boot(lambda i: a[i].mean() / b[i].mean(), len(pr))
            T = {k: sum(r["spec"]["timing"][k] for r in x) for k in ("draft_s", "target_s", "accept_s", "cache_s", "prefill_s")}
            host = sum(r["spec"]["host_overhead_s"] for r in x)
            tot = sum(T.values()) + host
            alpha = acc / prop
            c, v = cm[f"c_{d}"], cm[f"v_gamma{g}"]
            pred = sum(alpha ** j for j in range(g + 1)) / (g * c + v)
            ae = exp_acc[d]
            pred_tv = sum(ae ** j for j in range(g + 1)) / (g * c + v)
            rounds = sum(r["spec"]["rounds"] for r in x)
            tpr = sum(r["spec"]["tokens"] for r in x) / rounds
            pred_tpr = tpr / (g * c + v)
            be = next((al for al in np.linspace(0, 1, 1001) if sum(al ** j for j in range(g + 1)) / (g * c + v) >= 1), None)
            stops = defaultdict(int)
            for r in x:
                stops[r["spec"]["stop"]] += 1
            js[f"{d}_g{g}"] = {"acc_over_prop": alpha, "acc_over_exam": acc / exm, "mean_prefix": np.mean([r["spec"]["mean_accepted_prefix"] for r in x if r["spec"]["mean_accepted_prefix"] is not None]),
                               "passes_per_tok": np.mean([r["spec"]["target_passes_per_token"] for r in x]),
                               "draft_fwd_per_tok": np.mean([r["spec"]["draft_forwards"] / max(r["spec"]["tokens"], 1) for r in x]),
                               "spec_tps": a.mean(), "target_tps": b.mean(), "speedup": ratio, "pred_speedup": pred, "pred_speedup_from_tv": pred_tv, "tokens_per_round": tpr, "iid_tokens_per_round": sum(alpha ** j for j in range(g + 1)), "pred_speedup_measured_tpr": pred_tpr,
                               "break_even_alpha": be, "c": c, "v": v, "exp_accept_teacher_bank": ae,
                               "time_share": {k: v_ / tot for k, v_ in T.items()} | {"host": host / tot}, "stops": dict(stops),
                               "spec_latency_s": np.mean([r["spec"]["wall_s"] for r in x]), "target_latency_s": np.mean([r["target"]["wall_s"] for r in x]),
                               "peak_gb": load_json(f"{T3}/spec/{'A' if d in ('original', 'off_6304', 'off_6305') else 'B'}_peak_{d}.json")["peak_alloc_gb"]}
            j = js[f"{d}_g{g}"]
            rows.append([DN[d], str(g), f"{alpha:.3f}", f"{acc / exm:.3f}", f"{j['mean_prefix']:.2f}", f"{j['passes_per_tok']:.3f}",
                         f"{j['draft_fwd_per_tok']:.2f}", f"{j['spec_tps']:.1f} / {j['target_tps']:.1f}", fmt_ci(ratio, 3).replace("+", ""),
                         f"{pred:.2f} / {pred_tpr:.2f}", f"{be:.2f}" if be is not None else "$>1$", f"{j['peak_gb']:.2f}"])
            ts = j["time_share"]
            rows2.append([DN[d], str(g)] + [f"{100 * ts[k]:.0f}" for k in ("draft_s", "target_s", "accept_s", "cache_s", "prefill_s", "host")] +
                         [f"{stops.get('eos', 0)}/{len(x)}"])
    write_table("t3_spec", ["Draft", "$\\gamma$", "acc/prop", "acc/exam", "prefix", "tgt passes/tok", "draft fwd/tok", "tok/s spec/tgt",
                            "speed ratio [95\\% CI]", "pred. iid / tok-per-round", "break-even $\\alpha$", "peak GB"], rows)
    write_table("t3_spec_time", ["Draft", "$\\gamma$", "draft \\%", "verify \\%", "accept \\%", "cache \\%", "prefill \\%", "host \\%", "EOS stops"], rows2)
    boot = {}
    for d in DRAFTS[1:]:
        for g in (2, 4):
            xa = {r["prompt_id"]: [] for r in by[(d, g)]}
            for r in by[(d, g)]:
                xa[r["prompt_id"]].append(r["spec"]["accepted"] / max(r["spec"]["proposed"], 1))
            xo = {r["prompt_id"]: [] for r in by[("original", g)]}
            for r in by[("original", g)]:
                xo[r["prompt_id"]].append(r["spec"]["accepted"] / max(r["spec"]["proposed"], 1))
            pr = sorted(set(xa) & set(xo))
            a = np.array([np.mean(xa[p]) for p in pr])
            o = np.array([np.mean(xo[p]) for p in pr])
            boot[f"{d}-original_g{g}"] = paired_boot(lambda i: a[i].mean() - o[i].mean(), len(pr))
    write_table("t3_spec_boot", ["Difference in per-prompt acceptance (acc/prop)", "point [95\\% CI]"], [[k.replace("_", r"\_"), fmt_ci(v, 3)] for k, v in boot.items()], colspec="lr")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, d in enumerate(DRAFTS):
        for g, mk in ((2, "o"), (4, "s")):
            j = js[f"{d}_g{g}"]
            ax[0].scatter(j["exp_accept_teacher_bank"], j["acc_over_exam"], color=COLORS[i], marker=mk)
            ax[0].scatter(j["exp_accept_teacher_bank"], j["acc_over_prop"], color=COLORS[i], marker=mk, facecolors="none")
            ax[1].scatter(j["pred_speedup"], j["speedup"]["point"], color=COLORS[i], marker=mk, facecolors="none")
            ax[1].scatter(j["pred_speedup_measured_tpr"], j["speedup"]["point"], color=COLORS[i], marker=mk)
    from matplotlib.lines import Line2D
    lim = [0.6, 0.95]
    ax[0].plot(lim, lim, "k:", lw=0.8)
    ax[0].set(xlabel="expected acceptance 1$-$TV (teacher bank)", ylabel="measured acceptance rate", title="Predicted vs measured acceptance")
    ax[0].legend(handles=[Line2D([], [], ls="", marker="o", color=COLORS[i], label=DN[d]) for i, d in enumerate(DRAFTS)] +
                 [Line2D([], [], ls="", marker="o", color="k", mfc="none", label="$\\gamma$=2"),
                  Line2D([], [], ls="", marker="s", color="k", mfc="none", label="$\\gamma$=4"),
                  Line2D([], [], ls="", marker="o", color="k", label="filled: acc/examined"),
                  Line2D([], [], ls="", marker="o", color="k", mfc="none", label="open: acc/proposed")],
                 frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    ax[1].plot([0.6, 1.0], [0.6, 1.0], "k:", lw=0.8)
    ax[1].set(xlabel="analytical speedup from measured $\\alpha$, c, v", ylabel="measured tok/s ratio", title="Predicted vs measured speedup")
    ax[1].legend(handles=[Line2D([], [], ls="", marker="o", color="k", mfc="none", label="$\\gamma$=2"),
                          Line2D([], [], ls="", marker="s", color="k", mfc="none", label="$\\gamma$=4"),
                          Line2D([], [], ls="", marker="o", color="k", mfc="none", label="open: iid $\\alpha$"),
                          Line2D([], [], ls="", marker="o", color="k", label="filled: measured tokens/round")],
                 frameon=False, fontsize=7.5, loc="upper left")
    fig_save(fig, "t3_spec_predicted")
    f64 = read_jsonl(f"{T3}/spec/fixed64_runs.jsonl")
    um = read_jsonl(f"{T3}/spec/unmerged_runs.jsonl")
    m4 = [r for r in f64 if r["draft"] == "off_6304" and r["gamma"] == 4]
    merged = {"spec_tps": np.mean([r["spec"]["tok_per_s"] for r in m4]), "acc": sum(r["spec"]["accepted"] for r in m4) / sum(r["spec"]["proposed"] for r in m4),
              "draft_s_per_tok": np.mean([r["spec"]["timing"]["draft_s"] / r["spec"]["tokens"] for r in m4])}
    unm = {"spec_tps": np.mean([r["spec"]["tok_per_s"] for r in um]), "acc": sum(r["spec"]["accepted"] for r in um) / sum(r["spec"]["proposed"] for r in um),
           "draft_s_per_tok": np.mean([r["spec"]["timing"]["draft_s"] / r["spec"]["tokens"] for r in um])}
    fx = {}
    for d in DRAFTS:
        for g in (2, 4):
            x = [r for r in f64 if r["draft"] == d and r["gamma"] == g]
            fx[f"{d}_g{g}"] = {"spec_tps": np.mean([r["spec"]["tok_per_s"] for r in x]), "target_tps": np.mean([r["target"]["tok_per_s"] for r in x]),
                               "acc": sum(r["spec"]["accepted"] for r in x) / sum(r["spec"]["proposed"] for r in x)}
    rows3 = []
    wl = {}
    lbin = lambda n: "1-16" if n <= 16 else "17-32" if n <= 32 else "33-63" if n < 64 else "64 (cap)"
    for d in DRAFTS:
        for g in (2, 4):
            x = by[(d, g)]
            for key, f in (("split", lambda r: r["split"]), ("length", lambda r: lbin(r["spec"]["tokens"]))):
                for v in sorted({f(r) for r in x}):
                    y = [r for r in x if f(r) == v]
                    acc = sum(r["spec"]["accepted"] for r in y) / max(sum(r["spec"]["proposed"] for r in y), 1)
                    ratio = np.mean([r["spec"]["tok_per_s"] for r in y]) / np.mean([r["target"]["tok_per_s"] for r in y])
                    wl[f"{d}_g{g}_{key}_{v}"] = {"n": len(y), "acc_over_prop": acc, "tps_ratio": ratio,
                                                "passes_per_tok": float(np.mean([r["spec"]["target_passes_per_token"] for r in y]))}
    for g in (2, 4):
        for key, vals in (("split", ("math", "familiar", "shifted")), ("length", ("1-16", "17-32", "33-63", "64 (cap)"))):
            for v in vals:
                k0 = f"original_g{g}_{key}_{v}"
                if k0 not in wl:
                    continue
                rows3.append([str(g), f"{key}: {v}", str(wl[k0]["n"])] + [f"{wl[f'{d}_g{g}_{key}_{v}']['acc_over_prop']:.3f} / {wl[f'{d}_g{g}_{key}_{v}']['tps_ratio']:.2f}"
                                                                     if f"{d}_g{g}_{key}_{v}" in wl else "--" for d in DRAFTS])
    write_table("t3_spec_workload", ["$\\gamma$", "subset", "n (orig.)"] + [DN[d] for d in DRAFTS], rows3, colspec="lll" + "r" * 5)
    return {"by_condition": js, "by_workload": wl, "acceptance_bootstrap": boot, "merged_vs_unmerged_off6304_g4": {"merged": merged, "unmerged": unm}, "fixed64": fx}


def quality():
    rows, out = [], {}
    for m in ["target"] + DRAFTS:
        q = load_json(f"{T3}/quality/{m}.json")["accuracy"]
        out[m] = q
        rows.append(["target (1.5B)" if m == "target" else DN[m]] + [f"{100 * q[s]['accuracy']:.1f}" for s in ("math", "familiar", "shifted")] +
                    [f"{100 * q['familiar']['contains']:.0f} / {100 * q['shifted']['contains']:.0f}", f"{100 * q['math']['truncated']:.0f}"])
    write_table("t3_quality", ["Model", "GSM8K", "short familiar EM", "short shifted EM", "contains fam/shift", "math cap \\%"], rows)
    return out


def amortized(sp, dist):
    out = {}
    for tag in ("off_6304", "on_6304"):
        T = dist[tag]["timing"]
        cost = T["train_total_s"] + T["teacher_pool_generation_s"]
        j = sp[f"{tag}_g4"]
        o = sp["original_g4"]
        save_per_tok = 1 / o["spec_tps"] - 1 / j["spec_tps"]
        out[tag] = {"training_cost_s": cost, "seconds_saved_per_token_vs_original_draft": save_per_tok,
                    "break_even_tokens": cost / save_per_tok if save_per_tok > 0 else None,
                    "vs_target_only_saved_per_token": 1 / j["target_tps"] - 1 / j["spec_tps"]}
    return out


def examples():
    runs = read_jsonl(f"{T3}/spec/A_runs.jsonl")
    q = {m: {r["prompt_id"]: r for r in read_jsonl(f"{T3}/quality/{m}_generations.jsonl.gz") if r["rep"] == 0} for m in ["target", "original", "off_6304", "on_6304"]}
    pick = [p for p in sorted(q["target"]) if p.startswith("GSM8K")][:2] + [p for p in sorted(q["target"]) if "shift" in q["target"][p]["split"]][:2]
    return {p: {m: {"text": q[m][p]["text"][:400], "correct": q[m][p]["correct"], "tokens": q[m][p]["tokens"]} for m in q} for p in pick}


def main():
    out = {"toy": toy(), "distill": distill(), "align": align()}
    out["spec"] = spec()
    out["quality"] = quality()
    out["amortized"] = amortized(out["spec"]["by_condition"], out["distill"])
    out["examples"] = examples()
    save_json("results/analysis/task3_summary.json", out)
    for k, v in out["spec"]["by_condition"].items():
        print(k, round(v["acc_over_prop"], 3), round(v["speedup"]["point"], 3), round(v["pred_speedup"], 3), v["break_even_alpha"])
    print(out["spec"]["acceptance_bootstrap"])
    print(out["amortized"], out["spec"]["merged_vs_unmerged_off6304_g4"])


if __name__ == "__main__":
    main()
