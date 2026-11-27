from __future__ import annotations

import argparse

import torch

from common.utils import SEED, Timer, repo_path, save_json, write_jsonl
from task3_spec.banks import load_draft
from task3_spec.common import EVAL_CAPS, load, score, test_prompts
from task3_spec.distill import generate

OUT = "results/task3/quality"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="target,original,off_6304,off_6305,on_6304,on_6305")
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()
    prompts = test_prompts()
    for name in args.models.split(","):
        if repo_path(f"{OUT}/{name}.json").exists():
            continue
        m, tok, src = load("target") if name == "target" else load_draft(name)
        if name == "target":
            m, tok = m, tok
        t = Timer()
        rows = []
        for rep in range(args.reps):
            for dom in ("math", "short"):
                ps = [p for p in prompts if p["domain"] == dom]
                gens = generate(m, tok, ps, EVAL_CAPS[dom], SEED + 31 * rep + (0 if dom == "math" else 7), batch=20)
                for p, g in zip(ps, gens):
                    text = tok.decode(g["response"], skip_special_tokens=True)
                    rows.append({"model": name, "rep": rep, "prompt_id": p["id"], "domain": dom, "split": p["split"],
                                 "text": text, "tokens": len(g["response"]), "termination": g["termination"], **score(p, text)})
        acc = {}
        for split in ("math", "familiar", "shifted"):
            rs = [r for r in rows if r["split"] == split]
            acc[split] = {"n": len(rs), "accuracy": sum(r["correct"] for r in rs) / len(rs),
                          "truncated": sum(r["termination"] == "cap" for r in rs) / len(rs),
                          "extracted": sum(r["extracted"] for r in rs) / len(rs)}
            if split != "math":
                acc[split]["contains"] = sum(r["contains"] for r in rs) / len(rs)
        write_jsonl(f"{OUT}/{name}_generations.jsonl.gz", rows)
        save_json(f"{OUT}/{name}.json", {"model": name, "source": src, "accuracy": acc, "time_s": t(),
                                          "sampling": "temperature 1, top-p 1, no top-k, no repetition penalty; caps math 512 / short 32"})
        print(name, acc, flush=True)
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
