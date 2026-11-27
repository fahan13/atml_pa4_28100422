from __future__ import annotations

import argparse
import glob
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from common.utils import Timer, read_jsonl, repo_path, save_json, write_jsonl
from task3_spec.banks import load_draft
from task3_spec.common import DEV, chat_ids, load, test_prompts

OUT = "results/task3/align"


def pbin(pos: int) -> str:
    return "1-16" if pos <= 16 else "17-32" if pos <= 32 else "33-64" if pos <= 64 else "65-192"


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafts", default="original,off_6304,off_6305,on_6304,on_6305")
    args = ap.parse_args()
    drafts = args.drafts.split(",")
    tgt, tok, _ = load("target")
    models = {d: load_draft(d)[0] for d in drafts}
    prompts = {p["id"]: p for p in test_prompts()}
    banks = sorted(glob.glob(str(repo_path("results/task3/banks/*.jsonl.gz"))))
    t = Timer()
    recs = []
    for bpath in banks:
        rows = read_jsonl(bpath)
        groups = defaultdict(list)
        for r in rows:
            groups[r["prompt_id"]].append(r)
        for pid, rs in groups.items():
            longest = max(rs, key=lambda r: len(r["response_prefix_token_ids"]))["response_prefix_token_ids"]
            for r in rs:
                assert longest[:len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"]
            pids = chat_ids(tok, prompts[pid]["text"])
            x = torch.tensor([pids + longest], device=DEV)
            idx = torch.tensor([len(pids) - 1 + r["position"] - 1 for r in rs], device=DEV)
            lp = F.log_softmax(tgt(input_ids=x, use_cache=False).logits[0, idx].float(), -1)
            p = lp.exp()
            for d, m in models.items():
                lq = F.log_softmax(m(input_ids=x, use_cache=False).logits[0, idx].float(), -1)
                q = lq.exp()
                fkl = (p * (lp - lq)).sum(-1)
                rkl = (q * (lq - lp)).sum(-1)
                tv = 0.5 * (p - q).abs().sum(-1)
                agree = (p.argmax(-1) == q.argmax(-1)).float()
                for i, r in enumerate(rs):
                    recs.append({"bank": r["bank"], "prompt_id": pid, "domain": r["domain"], "split": r["split"],
                                 "position": r["position"], "bin": pbin(r["position"]), "draft": d,
                                 "fwd_kl": float(fkl[i]), "rev_kl": float(rkl[i]), "tv": float(tv[i]),
                                 "exp_accept": float(1 - tv[i]), "greedy_agree": float(agree[i]),
                                 "target_entropy": float(-(p[i] * lp[i]).sum())})
        print("done", bpath, flush=True)
    write_jsonl(f"{OUT}/records.jsonl.gz", recs)
    summ = defaultdict(list)
    for r in recs:
        for key in [(r["bank"], r["draft"], "all", "all"), (r["bank"], r["draft"], r["split"], "all"),
                    (r["bank"], r["draft"], "all", r["bin"]), (r["bank"], r["draft"], r["split"], r["bin"])]:
            summ[key].append(r)
    out = []
    for (b, d, s, pb), rs in sorted(summ.items()):
        row = {"bank": b, "draft": d, "split": s, "bin": pb, "n": len(rs)}
        for k in ("fwd_kl", "rev_kl", "tv", "exp_accept", "greedy_agree", "target_entropy"):
            row[k] = float(np.mean([r[k] for r in rs]))
        out.append(row)
    save_json(f"{OUT}/summary.json", {"rows": out, "time_s": t(), "drafts": drafts,
                                       "note": "position-weighted means over saved prefix records; same prefix IDs for every draft"})


if __name__ == "__main__":
    main()
