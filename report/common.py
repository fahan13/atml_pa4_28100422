from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.utils import load_json, repo_path, save_json

plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 9,
                     "xtick.labelsize": 10, "ytick.labelsize": 10, "figure.dpi": 150, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#2E5EAA", "#E07A1F", "#3A9D5D", "#C0392B", "#7D4EA6", "#7F7F7F", "#B8860B", "#17A2B8"]
B = 2000


def fig_save(fig, name):
    p = repo_path(f"report/figures/{name}")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p.with_suffix(".pdf"))
    fig.savefig(p.with_suffix(".png"))
    plt.close(fig)


def esc(x):
    s = str(x)
    return s if "\\%" in s else s.replace("%", r"\%")


def write_table(name, header, rows, caption=None, colspec=None):
    p = repo_path(f"report/tables/{name}.tex")
    p.parent.mkdir(parents=True, exist_ok=True)
    colspec = colspec or ("l" + "r" * (len(header) - 1))
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MID" else " & ".join(esc(x) for x in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def paired_boot(fn, n, reps=B, seed=6304):
    rng = np.random.default_rng(seed)
    pt = fn(np.arange(n))
    vals = np.array([fn(rng.integers(0, n, n)) for _ in range(reps)])
    return {"point": float(pt), "lo": float(np.quantile(vals, 0.025)), "hi": float(np.quantile(vals, 0.975)), "reps": reps}


def fmt_ci(d, k=3):
    return f"{d['point']:+.{k}f} [{d['lo']:+.{k}f}, {d['hi']:+.{k}f}]"
