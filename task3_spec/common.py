from __future__ import annotations

import re

import torch

from common.utils import find_data, read_jsonl, revisions

TARGET_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
EOS_IDS = {151645, 151643}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CAPS = {"math": 192, "short": 32}
EVAL_CAPS = {"math": 512, "short": 32}


def load(which: str, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mid, key = (TARGET_ID, "model_target") if which == "target" else (DRAFT_ID, "model_draft")
    rev = revisions()[key]
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.generation_config.repetition_penalty = 1.0
    model.generation_config.top_k = 0
    model.generation_config.top_p = 1.0
    model.generation_config.temperature = 1.0
    return model, tok, rev


def chat_ids(tok, text: str) -> list[int]:
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)


def gsm_gold(ans: str) -> str:
    return ans.split("####")[-1].strip().replace(",", "")


def train_prompts() -> dict:
    math = [{"id": f"GSM8KTRAIN-{r['order']:04d}", "text": r["example"]["question"], "gold": gsm_gold(r["example"]["answer"]),
             "domain": "math"} for r in sorted(read_jsonl(find_data("public_locked/gsm8k_train_locked.jsonl.gz")), key=lambda r: r["order"])]
    short = [{"id": r["id"], "text": r["input"], "gold": r["answer"], "domain": "short", "family": r["family"]}
             for r in read_jsonl(find_data("short_form/short_train.jsonl"))]
    return {"math": math, "short": short}


def test_prompts() -> list[dict]:
    math = [{"id": f"GSM8K-{r['order']:04d}", "text": r["example"]["question"], "gold": gsm_gold(r["example"]["answer"]),
             "domain": "math", "split": "math"} for r in sorted(read_jsonl(find_data("public_locked/gsm8k_test_locked.jsonl.gz")), key=lambda r: r["order"])]
    short = [{"id": r["id"], "text": r["input"], "gold": r["answer"], "domain": "short", "split": r["split"], "family": r["family"]}
             for r in read_jsonl(find_data("short_form/short_test.jsonl"))]
    return math + short


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_number(text: str):
    m = NUM.findall(text)
    if not m:
        return None
    s = m[-1].replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def score(prompt: dict, text: str) -> dict:
    if prompt["domain"] == "math":
        pred = extract_number(text)
        return {"correct": pred is not None and abs(pred - float(prompt["gold"])) < 1e-6, "extracted": pred is not None}
    norm = text.strip().strip(".").strip().strip('"').strip()
    exact = norm.lower() == prompt["gold"].lower()
    return {"correct": exact, "contains": prompt["gold"].lower() in text.lower(), "format_compliant": exact,
            "extracted": bool(norm)}
