from __future__ import annotations

import argparse
import random

import torch

from common.utils import SEED, Timer, read_jsonl, repo_path, save_json, write_jsonl
from task3_spec.common import DEV, EOS_IDS, chat_ids, load, test_prompts
from task3_spec.lm import HFLM
from task3_spec.sampler import speculative_generate, summarize_rounds, target_generate

OUT = "results/task3/banks"
BINS = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]


def positions(pid: str, which: str, n: int) -> list[int]:
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{which}")
    out = []
    for lo, hi, k in BINS:
        cand = list(range(lo, min(hi, n) + 1))
        out.extend(sorted(rng.sample(cand, min(k, len(cand)))))
    return out


def load_draft(name: str):
    if name == "original":
        return load("draft")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = repo_path(f"outputs/task3/merged/{name}")
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tok, str(path)


def build(which: str, limit: int | None = None) -> None:
    path = repo_path(f"{OUT}/{which}.jsonl.gz")
    if path.exists():
        print("skip bank", which)
        return
    prompts = test_prompts()[:limit] if limit else test_prompts()
    t = Timer()
    rows, spec_stats = [], []
    if which == "exact_spec_original_gamma4":
        tgt, tok, _ = load("target")
        dr, _, _ = load("draft")
        T, D = HFLM(tgt), HFLM(dr)
    elif which == "teacher":
        tgt, tok, _ = load("target")
        T = HFLM(tgt)
    else:
        dname = "original" if which == "original_draft" else which.removeprefix("student_")
        dr, tok, _ = load_draft(dname)
        T = HFLM(dr)
    for j, p in enumerate(prompts):
        seed = SEED + 10007 * j + {"teacher": 0, "original_draft": 123}.get(which, 777)
        gen = torch.Generator(device=DEV).manual_seed(seed)
        ids = chat_ids(tok, p["text"])
        if which == "exact_spec_original_gamma4":
            r = speculative_generate(T, D, ids, 4, 192, EOS_IDS, gen)
            spec_stats.append(summarize_rounds(r["rounds"]))
        else:
            r = target_generate(T, ids, 192, EOS_IDS, gen)
        seq = r["tokens"]
        for pos in positions(p["id"], which, len(seq)):
            rows.append({"prompt_id": p["id"], "domain": p["domain"], "split": p["split"], "bank": which, "position": pos,
                         "response_prefix_token_ids": seq[:pos - 1], "source_length": len(seq),
                         "source_generation_seed": seed, "stop": r["stop"]})
        if (j + 1) % 20 == 0:
            print(which, j + 1, "/", len(prompts), flush=True)
    write_jsonl(path, rows)
    meta = {"bank": which, "records": len(rows), "prompts": len(prompts), "generation_s": t(),
            "sampling": "own exact sampler, temperature 1, top-p 1, no top-k, no repetition penalty, max 192 new tokens",
            "positions": "course recipe: per prompt up to 8/8/16/16 positions from bins [1,16],[17,32],[33,64],[65,192]"}
    if spec_stats:
        meta["speculative"] = {k: sum(s[k] for s in spec_stats) for k in ("proposed", "accepted", "examined", "rounds")}
    save_json(f"{OUT}/{which}_meta.json", meta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("banks", nargs="+")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    for b in args.banks:
        build(b, args.limit)


if __name__ == "__main__":
    main()
