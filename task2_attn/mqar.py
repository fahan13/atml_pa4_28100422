from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.utils import SEED, Timer, append_jsonl, data_root, env_info, find_data, read_jsonl, repo_path, save_json, set_seed

T, V, D, H, HD, NL = 256, 256, 128, 4, 32, 2
UPDATES, BATCH, WARMUP, LR, FINAL_FRAC, WD = 4500, 32, 200, 8e-4, 0.15, 0.01
EVAL_AT = [500, 1000, 1500, 2000, 3000, 4500]
W = 64
OUT = "results/task2/part_b"
LOCAL_W_HYBRID = 47


def generator():
    sys.path.insert(0, str(data_root().parent / "scripts"))
    import mqar_generator
    return mqar_generator


def train_stream(k: int, regime: str, n: int) -> dict:
    path = repo_path(f"outputs/task2/mqar_train_K{k}_{regime}_{n}.npz")
    if path.exists():
        z = np.load(path)
        return {key: z[key] for key in z.files}
    g = generator()
    tok = np.zeros((n, T), dtype=np.int16)
    qp = np.zeros((n, k), dtype=np.int16)
    ans = np.zeros((n, k), dtype=np.int16)
    for i in range(n):
        ex = g.make_example("train", k, regime, i)
        tok[i] = ex["tokens"]
        qp[i] = ex["query_positions"]
        ans[i] = ex["answer_ids"]
    path.parent.mkdir(parents=True, exist_ok=True)
    import os
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, tokens=tok, qpos=qp, ans=ans)
    os.replace(tmp, path)
    return {"tokens": tok, "qpos": qp, "ans": ans}


def load_eval(split: str) -> list[dict]:
    return read_jsonl(find_data(f"mqar/mqar_{split}.jsonl.gz"))


def sinusoidal(T_: int, d: int) -> torch.Tensor:
    pos = torch.arange(T_).float().unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(T_, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def band_mask(T_: int, w: int, device) -> torch.Tensor:
    i = torch.arange(T_, device=device).view(-1, 1)
    j = torch.arange(T_, device=device).view(1, -1)
    return (j <= i) & (j > i - w)


def dilated_mask(T_: int, device, stride: int = 4, n: int = 64) -> torch.Tensor:
    i = torch.arange(T_, device=device).view(-1, 1)
    j = torch.arange(T_, device=device).view(1, -1)
    off = i - j
    return (off >= 0) & (off % stride == 0) & (off < stride * n)


def elu1(x):
    return F.elu(x) + 1


def linear_attn(q, k, v, eps=1e-6):
    fq, fk = elu1(q.float()), elu1(k.float())
    S = torch.cumsum(fk.unsqueeze(-1) * v.float().unsqueeze(-2), dim=2)
    z = torch.cumsum(fk, dim=2)
    num = (fq.unsqueeze(-2) @ S).squeeze(-2)
    den = (fq * z).sum(-1, keepdim=True) + eps
    return (num / den).to(q.dtype)


class Attn(nn.Module):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.qkv = nn.Linear(D, 3 * D)
        self.o = nn.Linear(D, D)
        if kind == "hybrid":
            self.gate = nn.Linear(D, H)
        self.test_mask = None

    def mask(self, T_, device):
        if self.test_mask is not None:
            return band_mask(T_, self.test_mask, device)
        if self.kind == "window":
            return band_mask(T_, W, device)
        if self.kind == "dilated":
            loc = band_mask(T_, W, device)
            dil = dilated_mask(T_, device)
            return torch.stack([loc, loc, dil, dil]).unsqueeze(0)
        return None

    def forward(self, x):
        Bn, T_, _ = x.shape
        q, k, v = self.qkv(x).view(Bn, T_, 3, H, HD).permute(2, 0, 3, 1, 4)
        if self.kind == "linear":
            y = linear_attn(q, k, v)
        elif self.kind == "hybrid":
            loc = F.scaled_dot_product_attention(q, k, v, attn_mask=band_mask(T_, LOCAL_W_HYBRID, x.device))
            glob = linear_attn(q, k, v)
            g = torch.sigmoid(self.gate(x)).permute(0, 2, 1).unsqueeze(-1)
            y = g * loc + (1 - g) * glob
        else:
            m = self.mask(T_, x.device)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=m) if m is not None else \
                F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(Bn, T_, D))


class Block(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = Attn(kind)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class MQARModel(nn.Module):
    def __init__(self, kind: str, T_: int = T) -> None:
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.register_buffer("pe", sinusoidal(max(T_, T), D), persistent=False)
        self.blocks = nn.ModuleList([Block(kind) for _ in range(NL)])
        self.nf = nn.LayerNorm(D)
        self.head = nn.Linear(D, V)

    def set_test_window(self, w):
        for b in self.blocks:
            b.attn.test_mask = w

    def forward(self, tok):
        x = self.emb(tok) + self.pe[:tok.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.head(self.nf(x))


def lr_at(u: int) -> float:
    if u <= WARMUP:
        return LR * u / WARMUP
    return LR * (1 - (1 - FINAL_FRAC) * (u - WARMUP) / (UPDATES - WARMUP))


def qa_loss(logits, qpos, ans):
    sel = logits.gather(1, qpos.long().unsqueeze(-1).expand(-1, -1, V))
    return F.cross_entropy(sel.reshape(-1, V), ans.long().reshape(-1)), sel


@torch.no_grad()
def evaluate(model, rows: list[dict], dev, batch=256) -> list[dict]:
    model.eval()
    out = []
    for i in range(0, len(rows), batch):
        ch = rows[i:i + batch]
        tok = torch.tensor([r["tokens"] for r in ch], device=dev)
        lg = model(tok)
        for j, r in enumerate(ch):
            qp = torch.tensor(r["query_positions"], device=dev)
            pred = lg[j, qp].argmax(-1).tolist()
            vals_present = sorted(r["answer_ids"])
            nll = F.cross_entropy(lg[j, qp], torch.tensor(r["answer_ids"], device=dev), reduction="none").tolist()
            out.append({"id": r["id"], "K": r["K"], "regime": r["regime"], "correct": [int(a == b) for a, b in zip(pred, r["answer_ids"])],
                        "distances": r["distances"], "nll": nll, "in_value_set": [int(p in vals_present) for p in pred]})
    model.train()
    return out


def summarize_eval(recs: list[dict]) -> dict:
    out = {}
    bins = [(0, 32), (32, 64), (64, 128), (128, 256)]
    for k in (4, 8, 16):
        for reg in ("near", "far", "mixed"):
            rs = [r for r in recs if r["K"] == k and r["regime"] == reg]
            if not rs:
                continue
            c = [x for r in rs for x in r["correct"]]
            out[f"K{k}_{reg}"] = {"acc": float(np.mean(c)), "queries": len(c), "nll": float(np.mean([x for r in rs for x in r["nll"]])),
                                 "pred_in_value_set": float(np.mean([x for r in rs for x in r["in_value_set"]]))}
        rs = [r for r in recs if r["K"] == k]
        for lo, hi in bins:
            c = [x for r in rs for x, d in zip(r["correct"], r["distances"]) if lo <= d < hi]
            if c:
                out[f"K{k}_dist{lo}-{hi}"] = {"acc": float(np.mean(c)), "queries": len(c)}
    return out


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def train(kind: str, k: int, regime: str, seed: int, tag: str, dev) -> None:
    name = f"{tag}_K{k}_{regime}_s{seed}"
    if repo_path(f"{OUT}/runs/{name}/final.json").exists():
        print("skip", name)
        return
    set_seed(seed)
    model = MQARModel(kind).to(dev)
    stream = train_stream(k, regime, UPDATES * BATCH)
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD}, {"params": no_decay, "weight_decay": 0.0}], lr=LR)
    devset = [r for r in load_eval("development")]
    tok_all = torch.from_numpy(stream["tokens"].astype(np.int64))
    qp_all = torch.from_numpy(stream["qpos"].astype(np.int64))
    an_all = torch.from_numpy(stream["ans"].astype(np.int64))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(tok_all), generator=g)
    curve = []
    t = Timer()
    logp = f"{OUT}/runs/{name}/curve.jsonl"
    if repo_path(logp).exists():
        repo_path(logp).unlink()
    for u in range(1, UPDATES + 1):
        idx = perm[(u - 1) * BATCH:u * BATCH]
        tok, qp, an = tok_all[idx].to(dev), qp_all[idx].to(dev), an_all[idx].to(dev)
        for gr in opt.param_groups:
            gr["lr"] = lr_at(u)
        loss, sel = qa_loss(model(tok), qp, an)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        if u % 50 == 0 or u == 1:
            acc = float((sel.argmax(-1) == an).float().mean())
            append_jsonl(logp, {"update": u, "loss": float(loss.detach()), "train_acc": acc, "lr": lr_at(u), "grad_norm": gn, "elapsed_s": t()})
        if u in EVAL_AT:
            ev = summarize_eval(evaluate(model, devset, dev))
            append_jsonl(f"{OUT}/runs/{name}/dev.jsonl", {"update": u, **ev})
            print(f"[{name}] u{u} loss {float(loss):.3f} dev K{k} mixed {ev.get(f'K{k}_mixed', {}).get('acc', float('nan')):.3f} "
                  f"near {ev.get(f'K{k}_near', {}).get('acc', float('nan')):.3f} far {ev.get(f'K{k}_far', {}).get('acc', float('nan')):.3f}", flush=True)
    train_s = t()
    ck = repo_path(f"outputs/task2/ckpt/{name}.pt")
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck)
    test = load_eval("test")
    t = Timer()
    recs = evaluate(model, test, dev)
    ev_s = t()
    summ = {"name": name, "kind": kind, "train_K": k, "train_regime": regime, "seed": seed, "params": n_params(model),
            "train_s": train_s, "test_eval_s": ev_s, "test": summarize_eval(recs), "env": env_info(),
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0}
    if kind == "dense":
        model.set_test_window(W)
        summ["test_with_window64_mask_at_test"] = summarize_eval(evaluate(model, test, dev))
        model.set_test_window(None)
    save_json(f"{OUT}/runs/{name}/final.json", summ)
    from common.utils import write_jsonl
    write_jsonl(f"{OUT}/runs/{name}/test_records.jsonl.gz", recs)


RUNS = ([("dense", k, "mixed") for k in (4, 8, 16)] + [("dense", 16, "near")] + [("window", k, "near") for k in (4, 8, 16)] +
        [("window", 16, "mixed")] + [("linear", k, "mixed") for k in (4, 8, 16)] + [("dilated", k, "mixed") for k in (4, 16)] +
        [("hybrid", 16, "mixed")])


def resources(dev) -> dict:
    out = {"T": T, "pairs_per_head": {}, "state": {}}
    i = torch.arange(T)
    out["pairs_per_head"]["dense"] = int((i + 1).sum())
    out["pairs_per_head"]["window64"] = int(torch.clamp(i + 1, max=W).sum())
    out["pairs_per_head"]["dilated_stride4"] = int(dilated_mask(T, "cpu").sum())
    out["pairs_per_head"]["hybrid_local47"] = int(band_mask(T, LOCAL_W_HYBRID, "cpu").sum())
    out["accessible_per_query_mean"] = {"dense": float((i + 1).float().mean()), "window64": float(torch.clamp(i + 1, max=W).float().mean()),
                                        "dilated_heads": float(dilated_mask(T, "cpu").sum(1).float().mean()),
                                        "dilated_model_union": float((band_mask(T, W, "cpu") | dilated_mask(T, "cpu")).sum(1).float().mean())}
    fp32 = 4
    out["state"]["dense_kv_cache_bytes_per_layer_T256"] = 2 * T * D * fp32
    out["state"]["window64_buffer_bytes_per_layer"] = 2 * W * D * fp32
    out["state"]["linear_state_bytes_per_layer"] = H * (HD * HD + HD) * fp32
    out["state"]["hybrid_bytes_per_layer"] = H * (2 * LOCAL_W_HYBRID * HD + HD * HD + HD) * fp32
    out["state"]["note"] = ("FP32 elements. Hybrid local window 47 chosen so local buffer + linear state (47*64 + 1056 = 4064 floats/head) "
                            "matches the W=64 window buffer (4096 floats/head) within 1%")
    out["params"] = {kind: n_params(MQARModel(kind)) for kind in ("dense", "window", "linear", "dilated", "hybrid")}
    return out


@torch.no_grad()
def sweep(dev) -> dict:
    rows = []
    Bn = 8
    for T_ in (256, 1024, 4096, 8192):
        g = torch.Generator(device=dev).manual_seed(SEED)
        q, k, v = (torch.randn(Bn, H, T_, HD, device=dev, generator=g) for _ in range(3))
        ops = {"dense_sdpa_causal": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
               "window64_dense_bool_mask": lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=band_mask(T_, W, dev)),
               "dilated_dense_bool_mask": lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=torch.stack(
                   [band_mask(T_, W, dev)] * 2 + [dilated_mask(T_, dev)] * 2).unsqueeze(0)),
               "linear_cumsum_prefix": lambda: linear_attn(q, k, v),
               "hybrid": lambda: (F.scaled_dot_product_attention(q, k, v, attn_mask=band_mask(T_, LOCAL_W_HYBRID, dev)), linear_attn(q, k, v))}
        for name, fn in ops.items():
            row = {"T": T_, "B": Bn, "H": H, "d": HD, "op": name}
            try:
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                ts = []
                for _ in range(10):
                    t = Timer()
                    fn()
                    ts.append(t())
                row.update({"mean_s": float(np.mean(ts)), "std_s": float(np.std(ts)), "peak_extra_gb": (torch.cuda.max_memory_allocated() - base) / 1e9})
            except torch.cuda.OutOfMemoryError:
                row["error"] = "OutOfMemoryError"
            torch.cuda.empty_cache()
            rows.append(row)
            print("sweep", row, flush=True)
    return {"rows": rows, "note": "forward only, FP32, random q/k/v; window and dilated use a dense boolean mask (T x T) with SDPA, "
                                  "linear attention materialises the B x H x T x d x d prefix tensor"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["train", "sweep", "check", "streams"], default="train")
    ap.add_argument("--only", default="")
    ap.add_argument("--seeds", default="6304,6305,6306")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.part == "check":
        g = generator()
        n = 0
        for regime in ("near", "far", "mixed"):
            for k in (4, 8, 16):
                for idx in range(1024):
                    g.make_example("test", k, regime, idx)
                    n += 1
        test, devs = load_eval("test"), load_eval("development")
        for r in test + devs:
            g.validate(r)
        regen = all(g.make_example("test", r["K"], r["regime"], int(r["id"].split("-")[-1]))["tokens"] == r["tokens"] for r in test[:300])
        far = [d for r in test if r["regime"] == "far" for d in r["distances"]]
        near = [d for r in test if r["regime"] == "near" for d in r["distances"]]
        save_json(f"{OUT}/generator_checks.json", {"regenerated_invariant_checks": n, "frozen_test_validated": len(test),
                                                    "frozen_dev_validated": len(devs), "test_matches_generator_first300": regen,
                                                    "far_distance_range": [min(far), max(far)], "far_not_div4_frac": float(np.mean([d % 4 != 0 for d in far])),
                                                    "near_distance_range": [min(near), max(near)],
                                                    "far_exactly_128_frac": float(np.mean([d == 128 for d in far])),
                                                    "train_test_disjoint": "split name is part of the per-example seed (train vs test vs development)",
                                                    "receptive_field_two_layer_W64": 2 * (W - 1), **resources("cpu")})
        print("checks ok", n, regen)
        return
    if args.part == "streams":
        for k, regime in sorted({(k, r) for _, k, r in RUNS}):
            train_stream(k, regime, UPDATES * BATCH)
            print("stream", k, regime, flush=True)
        return
    if args.part == "sweep":
        save_json(f"{OUT}/inference_sweep.json", {**sweep(dev), "env": env_info()})
        return
    seeds = [int(s) for s in args.seeds.split(",")]
    sel = [r for r in RUNS if not args.only or r[0] in args.only.split(",")]
    for seed in seeds:
        for kind, k, regime in sel:
            train(kind, k, regime, seed, kind, dev)


if __name__ == "__main__":
    main()
