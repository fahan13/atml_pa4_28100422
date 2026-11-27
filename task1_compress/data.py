from __future__ import annotations

import re

import torch

from common.utils import find_data, read_jsonl

FILES = {
    "calibration": "public_locked/c4_calibration_locked.jsonl.gz",
    "development": "public_locked/c4_development_locked.jsonl.gz",
    "wikitext2": "public_locked/wikitext2_test_windows_locked.jsonl.gz",
    "c4_val": "public_locked/c4_validation_windows_locked.jsonl.gz",
    "hellaswag": "public_locked/hellaswag_val_locked.jsonl.gz",
}
HELLASWAG_TASK = "lm-eval-harness hellaswag (v1.0 formatting): query = preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize()), continuation = ' ' + preprocess(ending)"


def load_sequences(name: str) -> tuple[torch.Tensor, list[int]]:
    rows = read_jsonl(find_data(FILES[name]))
    return torch.tensor([r["token_ids"] for r in rows], dtype=torch.long), [r["source_row"] for r in rows]


def load_windows(name: str) -> list[dict]:
    rows = read_jsonl(find_data(FILES[name]))
    out = []
    for i, r in enumerate(rows):
        a, b = r["score_target_offsets"]
        out.append({"idx": i, "source_row": r["source_row"], "token_offset": r["token_offset"],
                    "token_ids": r["token_ids"], "start": a, "end": b, "scored": r["scored_tokens"]})
    assert sum(w["end"] - w["start"] for w in out) == sum(w["scored"] for w in out)
    return out


def _pre(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def hellaswag_examples(limit: int | None = None) -> list[dict]:
    rows = sorted(read_jsonl(find_data(FILES["hellaswag"])), key=lambda r: r["order"])
    if limit:
        rows = rows[:limit]
    out = []
    for r in rows:
        ex = r["example"]
        ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        out.append({"order": r["order"], "row": r["source_row_index"], "ind": ex["ind"],
                    "query": _pre(ex["activity_label"] + ": " + ctx),
                    "choices": [_pre(e) for e in ex["endings"]], "gold": int(ex["label"])})
    return out
