from __future__ import annotations

import argparse

import numpy as np
import torch

from common.utils import SEED, Timer, sync, append_jsonl, env_info, repo_path, save_json, summarize, timed_reps
from task3_spec.banks import load_draft
from task3_spec.common import DEV, EOS_IDS, chat_ids, load, test_prompts
from task3_spec.lm import HFLM
from task3_spec.lora import add_lora, load_state
from task3_spec.sampler import speculative_generate, summarize_rounds, target_generate

OUT = "results/task3/spec"


def one(T, D, ids, gamma, cap, eos, seed, spec_first):
    res = {}
    order = ("spec", "target") if spec_first else ("target", "spec")
    for kind in order:
        gen = torch.Generator(device=DEV).manual_seed(seed)
        sync()
        t = Timer()
        if kind == "spec":
            r = speculative_generate(T, D, ids, gamma, cap, eos, gen, timed=True)
        else:
            r = target_generate(T, ids, cap, eos, gen, timed=True)
        r["wall_s"] = t()
        res[kind] = r
    return res


def record(p, draft, gamma, rep, seed, spec_first, res):
    s, t = res["spec"], res["target"]
    rs = summarize_rounds(s["rounds"])
    n_s, n_t = len(s["tokens"]), len(t["tokens"])
    dec_s = s["wall_s"] - s["timing"]["prefill_s"]
    dec_t = t["wall_s"] - t["timing"]["prefill_s"]
    return {"prompt_id": p["id"], "domain": p["domain"], "split": p["split"], "draft": draft, "gamma": gamma, "rep": rep,
            "seed": seed, "spec_first": spec_first,
            "spec": {"tokens": n_s, "stop": s["stop"], **rs, "target_verify_passes": s["target_forwards"] - 1,
                     "draft_forwards": s["draft_forwards"] - 1, "timing": s["timing"], "wall_s": s["wall_s"],
                     "host_overhead_s": s["wall_s"] - sum(s["timing"].values()), "decode_s": dec_s,
                     "tok_per_s": n_s / s["wall_s"], "target_passes_per_token": (s["target_forwards"] - 1) / max(n_s, 1),
                     "output_ids": s["tokens"]},
            "target": {"tokens": n_t, "stop": t["stop"], "wall_s": t["wall_s"], "timing": t["timing"], "decode_s": dec_t,
                       "tok_per_s": n_t / t["wall_s"], "target_passes": t["target_forwards"] - 1}}


def warm(T, D, ids):
    for g in (2, 4):
        gen = torch.Generator(device=DEV).manual_seed(0)
        speculative_generate(T, D, ids, g, 16, EOS_IDS, gen)
        target_generate(T, ids, 16, EOS_IDS, gen)


@torch.no_grad()
def cost_model(tgt, drafts: dict, prompt_ids: list[int]) -> dict:
    out = {}
    for L in (64, 256, 512):
        ids = (prompt_ids * (L // len(prompt_ids) + 1))[:L]
        row = {}

        def step(m, k):
            lm = HFLM(m)
            lm.reset()
            lm.forward(ids)
            n = lm.length()

            def f():
                lm.forward(list(range(100, 100 + k)))
                lm.crop(n)
            return f
        tt = summarize(timed_reps(step(tgt, 1), 10, 3))
        row["target_step_s"] = tt
        for g in (2, 4):
            row[f"target_verify_{g + 1}tok_s"] = summarize(timed_reps(step(tgt, g + 1), 10, 3))
            row[f"v_gamma{g}"] = row[f"target_verify_{g + 1}tok_s"]["mean"] / tt["mean"]
        for d, m in drafts.items():
            dt = summarize(timed_reps(step(m, 1), 10, 3))
            row[f"draft_{d}_step_s"] = dt
            row[f"c_{d}"] = dt["mean"] / tt["mean"]
        out[str(L)] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafts", default="original")
    ap.add_argument("--gammas", default="2,4")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--cap", type=int, default=64)
    ap.add_argument("--extras", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    drafts = [d for d in args.drafts.split(",") if d]
    gammas = [int(g) for g in args.gammas.split(",")]
    tgt, tok, _ = load("target")
    T = HFLM(tgt)
    prompts = test_prompts()[:args.limit] if args.limit else test_prompts()
    path = f"{OUT}/{args.tag}_runs.jsonl"
    done = set()
    if repo_path(path).exists():
        from common.utils import read_jsonl
        done = {(r["draft"], r["gamma"], r["rep"], r["prompt_id"]) for r in read_jsonl(path)}
    ids0 = chat_ids(tok, prompts[0]["text"])
    peaks = {}
    for di, d in enumerate(drafts):
        dm, _, dsrc = load_draft(d)
        D = HFLM(dm)
        warm(T, D, ids0)
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for pi, p in enumerate(prompts):
            ids = chat_ids(tok, p["text"])
            for rep in range(args.reps):
                for gamma in gammas:
                    if (d, gamma, rep, p["id"]) in done:
                        continue
                    seed = SEED + 1000 * pi + 10 * rep + gamma
                    spec_first = (pi + rep + gamma // 2 + di) % 2 == 0
                    res = one(T, D, ids, gamma, args.cap, EOS_IDS, seed, spec_first)
                    append_jsonl(path, record(p, d, gamma, rep, seed, spec_first, res))
            if (pi + 1) % 20 == 0:
                print(f"[spec {d}] {pi + 1}/{len(prompts)}", flush=True)
        peaks[d] = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0.0
        save_json(f"{OUT}/{args.tag}_peak_{d}.json", {"draft": d, "source": dsrc, "peak_alloc_gb": peaks[d], "env": env_info()})
        del D, dm
        if DEV == "cuda":
            torch.cuda.empty_cache()
    if args.extras:
        extras(tgt, tok, T, prompts)


def extras(tgt, tok, T, prompts) -> None:
    math = [p for p in prompts if p["domain"] == "math"][:24]
    names = ["original", "off_6304", "off_6305", "on_6304", "on_6305"]
    dmods = {}
    for d in names:
        try:
            dmods[d] = load_draft(d)[0]
        except Exception as e:
            print("missing draft", d, e)
    path = f"{OUT}/fixed64_runs.jsonl"
    if not repo_path(path).exists():
        for di, (d, dm) in enumerate(dmods.items()):
            D = HFLM(dm)
            warm(T, D, chat_ids(tok, math[0]["text"]))
            for pi, p in enumerate(math):
                ids = chat_ids(tok, p["text"])
                for gamma in (2, 4):
                    seed = SEED + 1000 * pi + gamma
                    res = one(T, D, ids, gamma, 64, set(), seed, (pi + gamma // 2 + di) % 2 == 0)
                    append_jsonl(path, record(p, d, gamma, 0, seed, (pi + gamma // 2 + di) % 2 == 0, res))
    if repo_path("outputs/task3/adapters/off_6304.pt").exists() and not repo_path(f"{OUT}/unmerged_runs.jsonl").exists():
        base, _, _ = load("draft")
        mods = add_lora(base, seed=SEED)
        load_state(mods, torch.load(repo_path("outputs/task3/adapters/off_6304.pt")))
        D = HFLM(base)
        warm(T, D, chat_ids(tok, math[0]["text"]))
        for pi, p in enumerate(math):
            ids = chat_ids(tok, p["text"])
            seed = SEED + 1000 * pi + 4
            res = one(T, D, ids, 4, 64, set(), seed, pi % 2 == 0)
            append_jsonl(f"{OUT}/unmerged_runs.jsonl", record(p, "off_6304_unmerged", 4, 0, seed, pi % 2 == 0, res))
        dmods["off_6304_unmerged"] = base
    cm = cost_model(tgt, dmods, chat_ids(tok, math[0]["text"]))
    save_json(f"{OUT}/cost_model.json", {"isolated_step_timing": cm, "reps": 10, "warmup": 3, "batch": 1,
                                          "unit": "seconds, cuda-synchronized", "env": env_info()})


if __name__ == "__main__":
    main()
