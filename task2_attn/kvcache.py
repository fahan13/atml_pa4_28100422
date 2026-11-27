from __future__ import annotations

import argparse
import math
import re

import numpy as np
import torch
import torch.nn.functional as F

from common.utils import SEED, Timer, sync, env_info, find_data, read_jsonl, repo_path, revisions, save_json, summarize, timed_reps, write_jsonl
from task2_attn.kvquant import GROUP, fake_quant_tokens, m16_bytes, mb_bytes, pack, packed_bytes, unpack

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT = "results/task2/part_c"
SINK, RECENT, POOL = 8, 64, 7
MAX_NEW = 16
IDX_BYTES = 4
DEV = "cuda" if torch.cuda.is_available() else "cpu"
def reset_peak():
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak():
    return torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0.0


POLICIES = ["full", "sink_recent", "qa_evict", "int4_token", "int4_kivi", "hybrid"]
CODE_RE = re.compile(r"\d{5}")


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rev = revisions()["model_target"]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=rev)
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=rev, torch_dtype=torch.float16, attn_implementation="sdpa").to(DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tok, rev


def build(tok, case) -> dict:
    text = tok.apply_chat_template([{"role": "user", "content": case["user_text"]}], add_generation_prompt=True, tokenize=False)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    base = text.index(case["user_text"])
    qchar = base + case["user_text"].index("QUESTION_BEGIN")
    qstart = next(i for i, (a, b) in enumerate(offs) if b > qchar)
    es, ee = base + case["evidence_char_start"], base + case["evidence_char_end"]
    ev = [i for i, (a, b) in enumerate(offs) if a < ee and b > es]
    assert ev and max(ev) < qstart
    return {"ids": ids, "qstart": qstart, "evidence": ev, "n_tokens": len(ids)}


def kv(cache, i):
    return cache.layers[i].keys, cache.layers[i].values


def make_cache(layers):
    from transformers import DynamicCache

    c = DynamicCache()
    for i, (k, v) in enumerate(layers):
        c.update(k.contiguous(), v.contiguous(), i)
    return c


@torch.no_grad()
def forward(model, ids, cache, logical_start, physical_start):
    x = torch.tensor([ids], device=DEV)
    n = len(ids)
    out = model(input_ids=x, past_key_values=cache, use_cache=True,
                position_ids=torch.arange(logical_start, logical_start + n, device=DEV).unsqueeze(0),
                cache_position=torch.arange(physical_start, physical_start + n, device=DEV))
    return out.logits[0].float(), out.past_key_values


@torch.no_grad()
def question_scores(model, cache, suffix, Lc) -> torch.Tensor:
    cfg = model.config
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = cfg.hidden_size // nh
    qs = {}
    hooks = [layer.self_attn.q_proj.register_forward_hook(lambda m, a, o, i=i: qs.__setitem__(i, o.detach()))
             for i, layer in enumerate(model.model.layers)]
    forward(model, suffix, cache, Lc, Lc)
    for h in hooks:
        h.remove()
    n = len(suffix)
    pos = torch.arange(Lc, Lc + n, device=DEV).unsqueeze(0)
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    cos, sin = model.model.rotary_emb(qs[0].view(1, n, nh, hd).transpose(1, 2), pos)
    score = torch.zeros(Lc, device=DEV, dtype=torch.float32)
    causal = torch.ones(n, Lc + n, dtype=torch.bool, device=DEV)
    causal[:, Lc:] = torch.tril(torch.ones(n, n, dtype=torch.bool, device=DEV))
    for i in range(len(model.model.layers)):
        q = qs[i].view(1, n, nh, hd).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        k, _ = kv(cache, i)
        k = k.float().repeat_interleave(nh // nkv, dim=1)
        s = (q.float() @ k.transpose(-1, -2)) / math.sqrt(hd)
        s = s.masked_fill(~causal, float("-inf"))
        p = torch.softmax(s, -1)[..., :Lc]
        score += p.sum(dim=(0, 1, 2))
    cache.crop(Lc)
    return F.max_pool1d(score.view(1, 1, -1), POOL, stride=1, padding=POOL // 2).view(-1)


def budget(L, cfg) -> dict:
    nl, hkv, dh = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
    tokb = m16_bytes(1, nl, hkv, dh)
    ref = mb_bytes(L, 4, nl, hkv, dh)
    return {"ref_int4_bytes": ref, "fp16_bytes": m16_bytes(L, nl, hkv, dh), "fp16_token_bytes": tokb,
            "int2_block_bytes": mb_bytes(GROUP, 2, nl, hkv, dh), "nl": nl, "hkv": hkv, "dh": dh}


def evict_count(L, bd) -> int:
    return min(L, bd["ref_int4_bytes"] // (bd["fp16_token_bytes"] + IDX_BYTES))


def hybrid_plan(L, bd) -> dict:
    best = None
    for extra in range(0, L - SINK - RECENT + 1):
        fp = SINK + RECENT + extra
        rest = L - fp
        blocks = rest // GROUP
        resid = rest % GROUP
        nfp = fp + resid
        b = nfp * (bd["fp16_token_bytes"] + IDX_BYTES) + blocks * bd["int2_block_bytes"]
        if b <= bd["ref_int4_bytes"]:
            best = {"extra_selected": extra, "fp16_positions": nfp, "residual_fp16": resid, "int2_blocks": blocks, "bytes": b}
        else:
            break
    return best


def select(scores, L, n, kind) -> list[int]:
    keep = set(range(min(SINK, L))) | set(range(max(0, L - RECENT), L))
    order = list(range(L - 1, -1, -1)) if kind == "recent" else torch.argsort(scores, descending=True, stable=True).tolist()
    for j in order:
        if len(keep) >= n:
            break
        keep.add(j)
    return sorted(keep)


def compress(policy, layers, L, scores, bd):
    info = {"policy": policy}
    t = Timer()
    if policy == "full":
        new = layers
        info.update({"bytes": bd["fp16_bytes"], "kept": list(range(L)), "fp16_positions": L})
    elif policy in ("sink_recent", "qa_evict"):
        n = evict_count(L, bd)
        keep = select(scores, L, n, "recent" if policy == "sink_recent" else "score")
        idx = torch.tensor(keep, device=DEV)
        new = [(k.index_select(2, idx), v.index_select(2, idx)) for k, v in layers]
        info.update({"bytes": len(keep) * (bd["fp16_token_bytes"] + IDX_BYTES), "kept": keep, "fp16_positions": len(keep),
                     "index_bytes": IDX_BYTES * len(keep)})
    elif policy in ("int4_token", "int4_kivi"):
        full = (L // GROUP) * GROUP
        klay = "channel" if policy == "int4_kivi" else "token"
        new, errs = [], {"k": [], "v": []}
        for k, v in layers:
            kq, vq = k.clone(), v.clone()
            if full:
                kq[:, :, :full] = fake_quant_tokens(k[:, :, :full], 4, klay)
                vq[:, :, :full] = fake_quant_tokens(v[:, :, :full], 4, "token")
            errs["k"].append(float((kq.float() - k.float()).norm() / k.float().norm()))
            errs["v"].append(float((vq.float() - v.float()).norm() / v.float().norm()))
            new.append((kq, vq))
        info.update({"bytes": mb_bytes(L, 4, bd["nl"], bd["hkv"], bd["dh"]), "kept": list(range(L)), "fp16_positions": L - full,
                     "k_rel_err": float(np.mean(errs["k"])), "v_rel_err": float(np.mean(errs["v"])), "trailing_fp16": L - full})
    elif policy == "hybrid":
        plan = hybrid_plan(L, bd)
        sel = select(scores, L, SINK + RECENT + plan["extra_selected"], "score")
        rest = [j for j in range(L) if j not in set(sel)]
        nlow = plan["int2_blocks"] * GROUP
        low, resid = rest[:nlow], rest[nlow:]
        fp16 = sorted(set(sel) | set(resid))
        lidx = torch.tensor(low, device=DEV, dtype=torch.long)
        new, errs = [], {"k": [], "v": []}
        for k, v in layers:
            kq, vq = k.clone(), v.clone()
            if nlow:
                kl, vl = k.index_select(2, lidx), v.index_select(2, lidx)
                kq[:, :, lidx] = fake_quant_tokens(kl, 2, "channel")
                vq[:, :, lidx] = fake_quant_tokens(vl, 2, "token")
            errs["k"].append(float((kq.float() - k.float()).norm() / k.float().norm()))
            errs["v"].append(float((vq.float() - v.float()).norm() / v.float().norm()))
            new.append((kq, vq))
        info.update({"bytes": plan["bytes"], "kept": fp16, "fp16_positions": len(fp16), "plan": plan, "index_bytes": IDX_BYTES * len(fp16),
                     "k_rel_err": float(np.mean(errs["k"])), "v_rel_err": float(np.mean(errs["v"]))})
    sync()
    info["compress_s"] = t()
    info["budget_bytes"] = bd["ref_int4_bytes"]
    info["fraction_of_fp16"] = info["bytes"] / bd["fp16_bytes"]
    assert info["bytes"] <= bd["ref_int4_bytes"] or policy == "full"
    return make_cache(new), info


def requant_trailing(cache, start, layout, nl):
    for i in range(nl):
        k, v = kv(cache, i)
        k[:, :, start:start + GROUP] = fake_quant_tokens(k[:, :, start:start + GROUP], 4, layout)
        v[:, :, start:start + GROUP] = fake_quant_tokens(v[:, :, start:start + GROUP], 4, "token")


def run_policy(model, tok, pr, policy, layers, scores, bd, gold_ids, ref_logits):
    L = pr["qstart"]
    suffix = pr["ids"][L:]
    cache, info = compress(policy, layers, L, scores, bd)
    phys = cache.get_seq_length()
    reset_peak()
    t = Timer()
    lg, cache = forward(model, suffix, cache, L, phys)
    info["suffix_s"] = t()
    first = lg[-1]
    tf, cache = forward(model, gold_ids[:-1], cache, L + len(suffix), phys + len(suffix)) if len(gold_ids) > 1 else (None, cache)
    tf_logits = torch.cat([first[None], tf]) if tf is not None else first[None]
    lp = F.log_softmax(tf_logits, -1)
    info["ref_answer_nll"] = float(-lp[torch.arange(len(gold_ids)), torch.tensor(gold_ids, device=DEV)].sum())
    if ref_logits is not None:
        pr_ = F.log_softmax(ref_logits, -1)
        kl = (pr_.exp() * (pr_ - lp)).sum(-1)
        info["kl_first"] = float(kl[0])
        info["kl_teacher_forced_mean"] = float(kl.mean())
    cache.crop(phys + len(suffix))
    out, cur, nxt = [], phys + len(suffix), int(first.argmax())
    trailing = (L % GROUP if policy in ("int4_token", "int4_kivi") else 0) + len(suffix)
    tstart = (L // GROUP) * GROUP if policy in ("int4_token", "int4_kivi") else None
    if policy in ("int4_token", "int4_kivi") and trailing >= GROUP:
        requant_trailing(cache, tstart, "channel" if policy == "int4_kivi" else "token", bd["nl"])
        tstart += GROUP
        trailing -= GROUP
        info["requant_groups"] = info.get("requant_groups", 0) + 1
    t = Timer()
    for s in range(MAX_NEW):
        out.append(nxt)
        if nxt in (tok.eos_token_id, 151645, 151643):
            break
        lg, cache = forward(model, [nxt], cache, L + len(suffix) + s, cur)
        cur += 1
        if tstart is not None:
            trailing += 1
            if trailing >= GROUP:
                requant_trailing(cache, tstart, "channel" if policy == "int4_kivi" else "token", bd["nl"])
                tstart += GROUP
                trailing -= GROUP
                info["requant_groups"] = info.get("requant_groups", 0) + 1
        nxt = int(lg[-1].argmax())
    info["decode_s"] = t()
    info["peak_alloc_gb_after_prefill"] = peak()
    text = tok.decode([x for x in out if x not in (151645, 151643)], skip_special_tokens=True)
    m = CODE_RE.search(text)
    info.update({"generated": text, "gen_ids": out, "pred_code": m.group(0) if m else None})
    info["shared_suffix_generated_fp16_bytes"] = (len(suffix) + len(out)) * bd["fp16_token_bytes"]
    info["total_live_bytes"] = info["bytes"] + info["shared_suffix_generated_fp16_bytes"]
    return info, tf_logits


@torch.no_grad()
def validate(model, tok, cases) -> dict:
    out = []
    for case in cases:
        pr = build(tok, case)
        ids, L = pr["ids"], pr["qstart"]
        full = model(input_ids=torch.tensor([ids], device=DEV), use_cache=False).logits[0].float()
        from transformers import DynamicCache
        c = DynamicCache()
        a, c = forward(model, ids[:L], c, 0, 0)
        b, c = forward(model, ids[L:], c, L, L)
        split = torch.cat([a, b])
        g = model.generate(input_ids=torch.tensor([ids], device=DEV), do_sample=False, max_new_tokens=MAX_NEW,
                           repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)[0, len(ids):].tolist()
        c2 = DynamicCache()
        _, c2 = forward(model, ids[:L], c2, 0, 0)
        layers = [kv(c2, i) for i in range(model.config.num_hidden_layers)]
        bd = budget(L, model.config)
        info, _ = run_policy(model, tok, pr, "full", layers, None, bd, tok.encode(case["code"]), None)
        idx = torch.arange(L, device=DEV)
        ev = make_cache([(k.index_select(2, idx), v.index_select(2, idx)) for k, v in layers])
        lg_e, _ = forward(model, ids[L:], ev, L, L)
        out.append({"id": case["id"], "tokens": len(ids), "split_vs_full_max_abs": float((split - full).abs().max()),
                    "max_abs_logit": float(full.abs().max()), "argmax_agree": float((split.argmax(-1) == full.argmax(-1)).float().mean()),
                    "finite": bool(torch.isfinite(split).all()), "hf_generate": g[:len(info["gen_ids"])], "ours_full_cache": info["gen_ids"],
                    "generation_match": g[:len(info["gen_ids"])] == info["gen_ids"],
                    "index_select_all_vs_split_max_abs": float((lg_e - b).abs().max())})
        print("validate", out[-1]["id"], out[-1]["split_vs_full_max_abs"], out[-1]["generation_match"], flush=True)
    return {"cases": out}


@torch.no_grad()
def evaluate(model, tok, cases, limit=None) -> None:
    path = repo_path(f"{OUT}/records.jsonl.gz")
    done = {}
    if path.exists():
        for r in read_jsonl(path):
            done.setdefault(r["id"], []).append(r)
    rows = [r for rs in done.values() for r in rs]
    for ci, case in enumerate(cases[:limit] if limit else cases):
        if case["id"] in done:
            continue
        pr = build(tok, case)
        L = pr["qstart"]
        suffix = pr["ids"][L:]
        gold = tok.encode(case["code"])
        from transformers import DynamicCache
        reset_peak()
        t = Timer()
        _, c = forward(model, pr["ids"][:L], DynamicCache(), 0, 0)
        prefill_s = t()
        prefill_peak = peak()
        layers = [tuple(x.clone() for x in kv(c, i)) for i in range(model.config.num_hidden_layers)]
        t = Timer()
        scores = question_scores(model, c, suffix, L)
        scoring_s = t()
        del c
        bd = budget(L, model.config)
        ref_logits = None
        for pol in POLICIES:
            info, tfl = run_policy(model, tok, pr, pol, layers, scores, bd, gold, ref_logits)
            if pol == "full":
                ref_logits = tfl
            kept = set(info["kept"])
            r = {"id": case["id"], "context_target": case["target_tokens"], "position": case["position"],
                 "distractors": case["distractors"], "prompt_tokens": pr["n_tokens"], "context_tokens": L,
                 "suffix_tokens": len(suffix), "gold": case["code"], "correct": info["pred_code"] == case["code"],
                 "evidence_tokens": len(pr["evidence"]), "evidence_retained_fp16": float(np.mean([e in kept for e in pr["evidence"]])),
                 "prefill_s": prefill_s, "prefill_peak_gb": prefill_peak, "scoring_s": scoring_s if pol in ("qa_evict", "hybrid") else 0.0,
                 **{k: v for k, v in info.items() if k != "kept"}}
            if pol in ("sink_recent", "qa_evict", "hybrid") and ci < 12:
                r["kept_positions"] = info["kept"]
                r["evidence_positions"] = pr["evidence"]
            rows.append(r)
        if (ci + 1) % 10 == 0:
            write_jsonl(path, rows)
            acc = {p: np.mean([x["correct"] for x in rows if x["policy"] == p]) for p in POLICIES}
            print(f"[kv] {ci + 1}/{len(cases)} " + " ".join(f"{p}={a:.2f}" for p, a in acc.items()), flush=True)
        (torch.cuda.empty_cache() if DEV == "cuda" else None)
    write_jsonl(path, rows)


@torch.no_grad()
def systems(model) -> dict:
    from transformers import DynamicCache
    cfg = model.config
    nl, hkv, dh = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
    rows = []
    for Bn in (1, 8):
        for L in (2048, 4096):
            g = torch.Generator(device=DEV).manual_seed(SEED)
            layers = [(torch.randn(Bn, hkv, L, dh, device=DEV, generator=g).half() * 2,
                       torch.randn(Bn, hkv, L, dh, device=DEV, generator=g).half()) for _ in range(nl)]
            for lay in ("kivi", "token"):
                kl = "channel" if lay == "kivi" else "token"

                def do_pack():
                    return [(pack(k, 4, kl), pack(v, 4, "token")) for k, v in layers]
                packed = do_pack()
                sbytes = sum(packed_bytes(a) + packed_bytes(b) for a, b in packed)

                def do_unpack():
                    return [(unpack(a), unpack(b)) for a, b in packed]
                tp = summarize(timed_reps(do_pack, 10, 3))
                tu = summarize(timed_reps(do_unpack, 10, 3))
                x = torch.full((Bn, 1), 100, device=DEV)
                pos = torch.full((Bn, 1), L, device=DEV)
                cp = torch.tensor([L], device=DEV)

                def step_fp16():
                    c = make_cache(layers)
                    model(input_ids=x, past_key_values=c, position_ids=pos, cache_position=cp, use_cache=True)

                def step_unpack():
                    c = make_cache(do_unpack())
                    model(input_ids=x, past_key_values=c, position_ids=pos, cache_position=cp, use_cache=True)
                reset_peak()
                s16 = summarize(timed_reps(step_fp16, 10, 3))
                p16 = peak()
                reset_peak()
                su = summarize(timed_reps(step_unpack, 10, 3))
                pu = peak()
                rows.append({"batch": Bn, "L": L, "layout": lay, "bits": 4, "serialized_bytes": sbytes,
                             "formula_bytes": Bn * mb_bytes(L, 4, nl, hkv, dh), "fp16_bytes": Bn * m16_bytes(L, nl, hkv, dh),
                             "pack_s": tp, "unpack_s": tu, "decode_step_fp16_s": s16, "decode_step_unpack_s": su,
                             "peak_alloc_gb_fp16_step": p16, "peak_alloc_gb_unpack_step": pu,
                             "note": "decode step time includes rebuilding the HF cache object in both arms"})
                print("sys", Bn, L, lay, tp["mean"], tu["mean"], s16["mean"], su["mean"], flush=True)
            del layers
            (torch.cuda.empty_cache() if DEV == "cuda" else None)
    return {"rows": rows, "reps": 10, "warmup": 3, "env": env_info()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["validate", "eval", "systems", "all"], default="all")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    model, tok, rev = load()
    cases = sorted(read_jsonl(find_data("kv_retrieval/kv_retrieval_cases.jsonl.gz")), key=lambda c: c["id"])
    meta = {"model": MODEL, "revision": rev, "sink": SINK, "recent": RECENT, "pool": POOL, "max_new": MAX_NEW, "index_bytes": IDX_BYTES,
            "selection": "one shared position set for all layers and heads (scores summed over layers, heads and suffix queries, "
                         "max-pooled with kernel 7); FP32 attention of suffix queries (post-RoPE) against cached keys",
            "quant": "asymmetric min/max per group of 64, FP16 scale and FP16 offset (min), round-half-even codes, dequantised to FP16 for SDPA",
            "answer_extractor": "first 5-digit run in the decoded greedy output"}
    if args.part in ("validate", "all"):
        pick = [c for c in cases if c["id"].endswith("-00")][:6]
        save_json(f"{OUT}/validation.json", {**meta, **validate(model, tok, pick)})
    if args.part in ("eval", "all"):
        evaluate(model, tok, cases, args.limit)
        save_json(f"{OUT}/meta.json", {**meta, "env": env_info()})
    if args.part in ("systems", "all"):
        save_json(f"{OUT}/systems.json", systems(model))


if __name__ == "__main__":
    main()
