from __future__ import annotations

from collections import defaultdict

from common.utils import read_jsonl, save_json

DRAFTS = ["original", "off_6304", "off_6305", "on_6304", "on_6305"]


def main() -> None:
    recs = read_jsonl("results/task3/align/records.jsonl.gz")
    banks = {(r["prompt_id"], r["position"]): r for r in read_jsonl("results/task3/banks/teacher.jsonl.gz")}
    key = defaultdict(dict)
    for r in recs:
        if r["bank"] == "teacher":
            key[(r["prompt_id"], r["position"])][r["draft"]] = r
    picks = []
    for split in ("math", "familiar", "shifted"):
        cand = [(k, v) for k, v in sorted(key.items()) if v["original"]["split"] == split and len(v) == 5
                and v["original"]["greedy_agree"] == 0 and v["off_6304"]["greedy_agree"] == 1]
        picks += cand[:3]
    tok = None
    try:
        from transformers import AutoTokenizer
        from common.utils import revisions
        import os
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "10")
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", revision=revisions()["model_target"])
    except Exception:
        pass
    out = []
    for (pid, pos), v in picks:
        ids = banks[(pid, pos)]["response_prefix_token_ids"]
        out.append({"prompt_id": pid, "split": v["original"]["split"], "position": pos,
                    "prefix_tail": tok.decode(ids[-40:]) if tok else None, "prefix_tail_ids": ids[-40:],
                    "per_draft": {d: {k: v[d][k] for k in ("tv", "fwd_kl", "greedy_agree")} for d in DRAFTS},
                    "target_entropy": v["original"]["target_entropy"]})
    save_json("results/analysis/task3_aligned_disagreements.json", {
        "rule": "teacher bank; per split, the first 3 records (sorted by prompt id, position) where the original draft's greedy "
                "token differs from the target's and the off-policy s6304 draft's agrees", "cases": out})
    print(len(out), "cases")


if __name__ == "__main__":
    main()
