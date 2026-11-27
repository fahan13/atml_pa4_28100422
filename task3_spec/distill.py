from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from common.utils import SEED, Timer, append_jsonl, env_info, gpu_peak, load_json, read_jsonl, repo_path, save_json, set_seed, write_jsonl
from task3_spec.common import CAPS, EOS_IDS, chat_ids, load, train_prompts
from task3_spec.lora import add_lora, init_hash, lora_params, merge_into, state

OUT = "results/task3/distill"
QUOTA = {"math": 30000, "short": 10000}
UPDATE_TOKENS = 256
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def schedule_order(seed: int, prompts: dict) -> dict:
    rng = np.random.default_rng(seed)
    return {c: [prompts[c][i] for i in rng.permutation(len(prompts[c]))] for c in ("math", "short")}


@torch.no_grad()
def generate(model, tok, prompts: list[dict], cap: int, seed: int, batch: int = 16) -> list[dict]:
    out = []
    tok.padding_side = "left"
    for i in range(0, len(prompts), batch):
        chunk = prompts[i:i + batch]
        enc = [chat_ids(tok, p["text"]) for p in chunk]
        L = max(len(e) for e in enc)
        ids = torch.full((len(enc), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, e in enumerate(enc):
            ids[j, L - len(e):] = torch.tensor(e)
            mask[j, L - len(e):] = 1
        torch.manual_seed(seed + i)
        g = model.generate(input_ids=ids.to(DEV), attention_mask=mask.to(DEV), do_sample=True, temperature=1.0, top_p=1.0,
                           top_k=0, repetition_penalty=1.0, max_new_tokens=cap, pad_token_id=tok.pad_token_id,
                           eos_token_id=list(EOS_IDS))
        for j, p in enumerate(chunk):
            r = g[j, L:].tolist()
            cut = next((k + 1 for k, t in enumerate(r) if t in EOS_IDS), None)
            r = r[:cut] if cut else r
            out.append({"id": p["id"], "domain": p["domain"], "rollout_seed": seed + i, "response": r,
                        "termination": "eos" if cut else "cap"})
    return out


def teacher_pool(teacher, tok, prompts: dict):
    path = repo_path(f"{OUT}/teacher_pool.jsonl.gz")
    meta_path = f"{OUT}/teacher_pool_meta.json"
    if path.exists():
        return {r["id"]: r for r in read_jsonl(path)}, load_json(meta_path)
    t = Timer()
    rows = []
    for c in ("math", "short"):
        rows += generate(teacher, tok, prompts[c], CAPS[c], SEED + (0 if c == "math" else 50000))
    meta = {"teacher_generation_s": t(), "responses": len(rows), "tokens": sum(len(r["response"]) for r in rows),
            "cap_hits": sum(r["termination"] == "cap" for r in rows), "sampling": "temperature 1, top-p 1, top-k off, repetition penalty 1.0",
            "batch": 16, "peak": gpu_peak()}
    write_jsonl(path, rows)
    save_json(meta_path, meta)
    return {r["id"]: r for r in rows}, meta


def kl_terms(teacher, student, ids: list[int], lo: int, hi: int, T: dict):
    x = torch.tensor([ids], device=DEV)
    t = Timer()
    with torch.no_grad():
        lp_t = F.log_softmax(teacher(input_ids=x, use_cache=False).logits[0, lo:hi].float(), -1)
    T["teacher_scoring_s"] += t()
    with torch.autocast(DEV, dtype=torch.float16):
        sl = student(input_ids=x, use_cache=False).logits[0, lo:hi]
    lq = F.log_softmax(sl.float(), -1)
    return (lp_t.exp() * (lp_t - lq)).sum(-1)


def train(method: str, seed: int, args) -> None:
    tag = f"{method}_{seed}"
    if repo_path(f"{OUT}/{tag}/summary.json").exists() and not args.force:
        print("skip", tag)
        return
    quota = {c: v // (20 if args.smoke else 1) for c, v in QUOTA.items()}
    set_seed(seed)
    teacher, tok, rev_t = load("target")
    student, stok, rev_s = load("draft")
    prompts = train_prompts()
    if args.smoke:
        prompts = {c: v[:24] for c, v in prompts.items()}
    pool, pool_meta = (teacher_pool(teacher, tok, prompts) if method == "off" else (None, None))
    mods = add_lora(student, seed=seed)
    ihash = init_hash(mods)
    params = lora_params(mods)
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler(DEV)
    order = schedule_order(SEED, prompts)
    nxt = {"math": 0, "short": 0}
    done = {"math": 0, "short": 0}
    T = {"student_generation_s": 0.0, "teacher_scoring_s": 0.0, "student_fwd_bwd_s": 0.0, "optimizer_s": 0.0}
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    left = sum(quota.values())
    target_upd = min(UPDATE_TOKENS, left)
    buf, upd, buf_loss, skipped_n = 0, 0, 0.0, 0
    logf, presf = f"{OUT}/{tag}/updates.jsonl", f"{OUT}/{tag}/presentations.jsonl"
    for f in (logf, presf):
        if repo_path(f).exists():
            repo_path(f).unlink()
    t_all = Timer()
    k = 0
    while any(done[c] < quota[c] for c in quota):
        c = min((c for c in quota if done[c] < quota[c]), key=lambda c: (done[c] / quota[c], c != "math"))
        pr = order[c][nxt[c] % len(order[c])]
        nxt[c] += 1
        if method == "off":
            r = pool[pr["id"]]
        else:
            t = Timer()
            r = generate(student, stok, [pr], CAPS[c], seed * 1000003 + k, batch=1)[0]
            T["student_generation_s"] += t()
        resp = r["response"]
        allowed = min(len(resp), quota[c] - done[c])
        pids = chat_ids(tok, pr["text"])
        P = len(pids)
        seg0 = 0
        while seg0 < allowed:
            seg1 = min(allowed, seg0 + (target_upd - buf))
            t = Timer()
            kl = kl_terms(teacher, student, pids + resp[:seg1 - 1], P - 1 + seg0, P - 1 + seg1, T)
            scaler.scale(kl.sum() / target_upd).backward()
            T["student_fwd_bwd_s"] += t()
            buf_loss += float(kl.detach().sum())
            buf += seg1 - seg0
            left -= seg1 - seg0
            seg0 = seg1
            if buf == target_upd:
                t = Timer()
                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                sc = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                skipped = scaler.get_scale() < sc
                skipped_n += skipped
                opt.zero_grad(set_to_none=True)
                T["optimizer_s"] += t()
                upd += 1
                append_jsonl(logf, {"update": upd, "tokens": buf, "kl_per_token": buf_loss / buf, "lr": 3e-4,
                                    "grad_norm": gn, "skipped": bool(skipped), "loss_scale": sc,
                                    "scored_math": done["math"] + (seg1 if c == "math" else 0),
                                    "scored_short": done["short"] + (seg1 if c == "short" else 0),
                                    "elapsed_s": t_all()})
                buf, buf_loss = 0, 0.0
                target_upd = min(UPDATE_TOKENS, left) if left > 0 else 0
        done[c] += allowed
        append_jsonl(presf, {"k": k, "source_id": pr["id"], "domain": c, "rollout_seed": r["rollout_seed"],
                             "producer": "teacher_pool" if method == "off" else f"student_{tag}_current",
                             "response_ids": resp, "response_len": len(resp), "termination": r["termination"],
                             "scored_tokens": allowed, "quota_truncated": allowed < len(resp)})
        k += 1
        if k % 100 == 0:
            print(f"[{tag}] presentations {k} math {done['math']} short {done['short']} updates {upd} "
                  f"elapsed {t_all():.0f}s", flush=True)
    assert buf == 0 and left == 0
    train_s = t_all()
    peak = gpu_peak()
    sd = state(mods)
    repo_path("outputs/task3/adapters").mkdir(parents=True, exist_ok=True)
    torch.save(sd, repo_path(f"outputs/task3/adapters/{tag}.pt"))
    del teacher
    if DEV == "cuda":
        torch.cuda.empty_cache()
    fresh, _, _ = load("draft")
    t = Timer()
    merge_into(fresh, sd)
    merge_s = t()
    chk = []
    with torch.no_grad():
        for p in prompts["math"][:2] + prompts["short"][:2]:
            x = torch.tensor([chat_ids(tok, p["text"])], device=DEV)
            a = student(input_ids=x, use_cache=False).logits.float()
            b = fresh(input_ids=x, use_cache=False).logits.float()
            chk.append({"id": p["id"], "max_abs_logit_diff": float((a - b).abs().max()),
                        "argmax_agree": float((a.argmax(-1) == b.argmax(-1)).float().mean())})
    merged_dir = repo_path(f"outputs/task3/merged/{tag}")
    fresh.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    save_json(f"{OUT}/{tag}/summary.json", {
        "method": method, "seed": seed, "smoke": args.smoke, "env": env_info(), "teacher_revision": rev_t,
        "student_revision": rev_s,
        "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
                 "trainable_params": sum(p.numel() for p in params), "init_A_hash": ihash,
                 "init": "A ~ U(-1/sqrt(d_in), 1/sqrt(d_in)) from torch.Generator(seed), B = 0"},
        "student_params": sum(p.numel() for p in {id(p): p for p in fresh.parameters()}.values()),
        "teacher_params": None,
        "optimizer": {"name": "AdamW", "lr": 3e-4, "weight_decay": 0.01, "schedule": "constant", "clip": 1.0,
                      "update_tokens": UPDATE_TOKENS, "precision": "fp16 frozen backbone, fp32 adapters, fp16 autocast + GradScaler"},
        "prompt_schedule": "seeded (6304) permutation per category, choose category with the lower filled fraction of its quota",
        "quota": quota, "scored": done, "updates": upd, "skipped_updates": skipped_n, "presentations": k,
        "timing": {**T, "train_total_s": train_s, "merge_s": merge_s,
                   "teacher_pool_generation_s": pool_meta["teacher_generation_s"] if pool_meta else 0.0},
        "peak_gpu": peak, "merge_check": chk})
    print(f"[{tag}] done: updates {upd} presentations {k} train {train_s:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["off", "on"], required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        global OUT
        OUT = "results/task3_smoke/distill"
    train(args.method, args.seed, args)


if __name__ == "__main__":
    main()
