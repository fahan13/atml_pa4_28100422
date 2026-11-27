from __future__ import annotations

import itertools

import numpy as np
import torch
from scipy.stats import chisquare

from common.utils import save_json, SEED
from task3_spec.lm import MarkovLM
from task3_spec.sampler import speculative_generate, summarize_rounds, target_generate

V, BOS, LEN, N = 3, 3, 3, 100_000


def chain(seed: int, conc: float):
    g = torch.Generator().manual_seed(seed)
    d = torch.distributions.Dirichlet(torch.full((V,), conc, dtype=torch.float64))
    torch.manual_seed(seed)
    first = d.sample()
    trans = d.sample((V + 1, V))
    return first, trans


def joint(first, trans) -> dict:
    out = {}
    for s in itertools.product(range(V), repeat=LEN):
        p = first[s[0]] * trans[BOS, s[0]][s[1]] * trans[s[0], s[1]][s[2]]
        out[s] = float(p)
    return out


def run(target, draft, gamma, residual="positive", n=N, seed=SEED):
    gen = torch.Generator().manual_seed(seed)
    counts = {s: 0 for s in itertools.product(range(V), repeat=LEN)}
    rounds = []
    for _ in range(n):
        r = speculative_generate(target, draft, [BOS], gamma, LEN, set(), gen, residual=residual)
        counts[tuple(r["tokens"])] += 1
        rounds += r["rounds"]
    return counts, summarize_rounds(rounds)


def chi2(counts, probs) -> dict:
    keys = sorted(probs)
    obs = np.array([counts[k] for k in keys], dtype=float)
    exp = np.array([probs[k] for k in keys]) * obs.sum()
    st = chisquare(obs, exp)
    return {"chi2": float(st.statistic), "p": float(st.pvalue), "df": len(keys) - 1, "min_expected": float(exp.min()),
            "max_abs_freq_gap": float(np.abs(obs / obs.sum() - exp / obs.sum()).max())}


def main() -> None:
    ft, tt = chain(SEED, 1.5)
    fd, td = chain(SEED + 1, 1.5)
    target, draft = MarkovLM(ft, tt, BOS), MarkovLM(fd, td, BOS)
    pt = joint(ft, tt)
    res = {"vocab": V, "length": LEN, "samples": N, "order": 2, "target_joint": {"".join(map(str, k)): v for k, v in pt.items()}}
    for gamma in (1, 2, 4):
        c, s = run(target, draft, gamma)
        res[f"exact_gamma{gamma}"] = {"test": chi2(c, pt), "rounds": s,
                                     "empirical": {"".join(map(str, k)): v / N for k, v in c.items()}}
        print(gamma, res[f"exact_gamma{gamma}"]["test"], s, flush=True)
    c, s = run(target, draft, 2, residual="target")
    res["negative_control_gamma2"] = {"test": chi2(c, pt), "rounds": s, "description": "rejected proposals resampled from p instead of the positive residual"}
    print("neg", res["negative_control_gamma2"]["test"], flush=True)
    c, s = run(target, MarkovLM(ft, tt, BOS), 2, n=2000)
    res["draft_equals_target"] = {"rounds": s, "test": chi2(c, pt)}
    gen = torch.Generator().manual_seed(SEED)
    c = {k: 0 for k in pt}
    for _ in range(20000):
        c[tuple(target_generate(target, [BOS], LEN, set(), gen)["tokens"])] += 1
    res["target_only_reference"] = {"test": chi2(c, pt), "samples": 20000}
    edge = {}
    gen = torch.Generator().manual_seed(SEED)
    r = speculative_generate(target, draft, [BOS], 4, 2, set(), gen)
    edge["truncation_len2_gamma4"] = {"len": len(r["tokens"]), "gammas": [x["gamma"] for x in r["rounds"]]}
    r = speculative_generate(target, draft, [BOS], 2, 1, set(), gen)
    edge["one_token"] = {"len": len(r["tokens"]), "gammas": [x["gamma"] for x in r["rounds"]]}
    hits, lens = 0, []
    for _ in range(500):
        r = speculative_generate(target, draft, [BOS], 2, 10, {0}, gen)
        lens.append(len(r["tokens"]))
        ok = (r["stop"] == "eos" and r["tokens"][-1] == 0 and 0 not in r["tokens"][:-1]) or \
             (r["stop"] == "length" and 0 not in r["tokens"] and len(r["tokens"]) == 10)
        hits += ok
    edge["eos_stops_correctly"] = hits / 500
    edge["eos_mean_len"] = float(np.mean(lens))
    res["edge_cases"] = edge
    print(edge)
    save_json("results/task3/sampler/toy_markov.json", res)


if __name__ == "__main__":
    main()
