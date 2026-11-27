from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _pad(seqs: list[list[int]], pad_id: int):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


@torch.no_grad()
def token_logprobs(model, seqs: list[list[int]], pad_id: int) -> list[torch.Tensor]:
    dev = next(model.parameters()).device
    ids, mask = _pad(seqs, pad_id)
    ids, mask = ids.to(dev), mask.to(dev)
    h = model.model(input_ids=ids, attention_mask=mask if (mask == 0).any() else None, use_cache=False).last_hidden_state
    out = []
    for i, s in enumerate(seqs):
        lg = model.lm_head(h[i, :len(s) - 1]).float()
        tgt = ids[i, 1:len(s)]
        out.append(-F.cross_entropy(lg, tgt, reduction="none"))
    return out


@torch.no_grad()
def window_nll(model, windows: list[dict], pad_id: int, batch: int = 4) -> dict:
    sums, counts = [], []
    for i in range(0, len(windows), batch):
        chunk = windows[i:i + batch]
        lps = token_logprobs(model, [w["token_ids"] for w in chunk], pad_id)
        for w, lp in zip(chunk, lps):
            seg = lp[w["start"] - 1:w["end"] - 1]
            sums.append(float(-seg.double().sum()))
            counts.append(int(seg.numel()))
    n = sum(counts)
    nll = sum(sums) / n
    return {"N": n, "mean_nll": nll, "ppl": math.exp(nll), "windows": len(windows),
            "window_nll_sum": sums, "window_tokens": counts, "finite": bool(np.isfinite(sums).all())}


@torch.no_grad()
def sequence_nll(model, ids: torch.Tensor, batch: int = 4) -> dict:
    dev = next(model.parameters()).device
    tot, n = 0.0, 0
    per = []
    for i in range(0, len(ids), batch):
        x = ids[i:i + batch].to(dev)
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        for j in range(x.shape[0]):
            v = float(F.cross_entropy(model.lm_head(h[j, :-1]).float(), x[j, 1:], reduction="sum"))
            per.append(v)
            tot += v
            n += x.shape[1] - 1
        del h
    return {"N": n, "mean_nll": tot / n, "ppl": math.exp(tot / n), "seq_nll_sum": per}


def encode_pair(tok, context: str, continuation: str) -> tuple[list[int], list[int]]:
    n_space = len(context) - len(context.rstrip())
    if n_space:
        continuation = context[-n_space:] + continuation
        context = context[:-n_space]
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    ctx = tok(context, add_special_tokens=False)["input_ids"]
    return ctx, whole[len(ctx):]


@torch.no_grad()
def hellaswag(model, tok, examples: list[dict], batch: int = 32) -> dict:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    reqs = []
    for e in examples:
        for c in e["choices"]:
            ctx, cont = encode_pair(tok, e["query"], " " + c)
            reqs.append((ctx, cont))
    order = sorted(range(len(reqs)), key=lambda i: -(len(reqs[i][0]) + len(reqs[i][1])))
    ll = [0.0] * len(reqs)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        seqs = [reqs[i][0] + reqs[i][1] for i in idx]
        lps = token_logprobs(model, seqs, pad_id)
        for i, lp in zip(idx, lps):
            nc = len(reqs[i][1])
            ll[i] = float(lp[-nc:].double().sum())
    per, acc, accn = [], 0, 0
    for k, e in enumerate(examples):
        lls = ll[4 * k:4 * k + 4]
        lens = [float(len(c)) for c in e["choices"]]
        pred = int(np.argmax(lls))
        predn = int(np.argmax(np.array(lls) / np.array(lens)))
        acc += pred == e["gold"]
        accn += predn == e["gold"]
        per.append({"order": e["order"], "gold": e["gold"], "ll": lls, "char_len": lens, "pred": pred, "pred_norm": predn})
    n = len(examples)
    return {"n": n, "acc": acc / n, "acc_norm": accn / n, "per_example": per}
