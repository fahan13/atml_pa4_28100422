from __future__ import annotations

import argparse
import math

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from common.utils import SEED, Timer, env_info, save_json, summarize
from task2_attn.ops import dense_attention, sdpa_attention, tiled_attention

LENGTHS = [256, 512, 1024, 2048, 4096, 8192]
B, H, D = 2, 4, 64
OUT = "results/task2/part_a"
BACKENDS = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "math": SDPBackend.MATH, "cudnn": SDPBackend.CUDNN_ATTENTION}


def tensors(L, dtype, seed=SEED, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed + L)
    q, k, v = (torch.randn(B, H, L, D, device="cuda", generator=g) for _ in range(3))
    do = torch.randn(B, H, L, D, device="cuda", generator=g)
    return [x.to(dtype) for x in (q * scale, k, v)], do.to(dtype)


def run(fn, qkv, do, backward: bool):
    q, k, v = (x.detach().clone().requires_grad_(backward) for x in qkv)
    o = fn(q, k, v)
    if backward:
        o.backward(do)
        return o.detach(), [q.grad, k.grad, v.grad]
    return o.detach(), None


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30))


def maxabs(a, b):
    return float((a.float() - b.float()).abs().max())


def bench(fn, qkv, do, backward: bool, reps=10, warm=3):
    def once():
        q, k, v = (x.detach().clone().requires_grad_(backward) for x in qkv)
        o = fn(q, k, v)
        if backward:
            o.backward(do)
    for _ in range(warm):
        once()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ts = []
    for _ in range(reps):
        t = Timer()
        once()
        ts.append(t())
    return {"time_s": summarize(ts), "peak_alloc_gb": (torch.cuda.max_memory_allocated() - base) / 1e9,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}


def impls():
    out = {"dense": dense_attention, "tiled128": lambda q, k, v: tiled_attention(q, k, v, 128, 128),
           "sdpa_default": sdpa_attention}
    for name, be in BACKENDS.items():
        def f(q, k, v, be=be):
            with sdpa_kernel(be):
                return sdpa_attention(q, k, v)
        out[f"sdpa_{name}"] = f
    return out


def correctness(args) -> dict:
    res = {"cases": []}
    for L in [x for x in LENGTHS if x <= args.ref_max]:
        ref_qkv32, do32 = tensors(L, torch.float32)
        ref_o, ref_g = run(dense_attention, ref_qkv32, do32, True)
        for dtype in (torch.float32, torch.float16):
            qkv = [x.to(dtype) for x in ref_qkv32]
            do = do32.to(dtype)
            for name, fn in impls().items():
                if name.startswith("tiled") and L > 4096:
                    continue
                row = {"L": L, "dtype": str(dtype).split(".")[-1], "impl": name}
                try:
                    o, g = run(fn, qkv, do, True)
                    row.update({"out_rel": rel(o, ref_o), "out_maxabs": maxabs(o, ref_o),
                                "grad_rel": [rel(a, b) for a, b in zip(g, ref_g)],
                                "grad_maxabs": [maxabs(a, b) for a, b in zip(g, ref_g)], "finite": bool(torch.isfinite(o).all())})
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                res["cases"].append(row)
                print("corr", row.get("L"), row["dtype"], name, row.get("out_rel"), row.get("error", ""), flush=True)
            torch.cuda.empty_cache()
    L = 512
    (q, k, v), _ = tensors(L, torch.float32)
    tiles = {}
    ref = dense_attention(q, k, v)
    for bq, bk in [(32, 32), (64, 128), (128, 64), (128, 128), (256, 256), (512, 512)]:
        for dtype in (torch.float32, torch.float16):
            o = tiled_attention(q.to(dtype), k.to(dtype), v.to(dtype), bq, bk)
            tiles[f"{bq}x{bk}_{str(dtype).split('.')[-1]}"] = {"out_rel": rel(o, ref), "out_maxabs": maxabs(o, ref)}
    res["tile_sizes_L512"] = tiles
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 300:] = torch.randn_like(k2[:, :, 300:]) * 10
    v2[:, :, 300:] = torch.randn_like(v2[:, :, 300:]) * 10
    caus = {}
    for name, fn in [("dense", dense_attention), ("tiled", lambda a, b, c: tiled_attention(a, b, c, 128, 128)), ("sdpa", sdpa_attention)]:
        a, b = fn(q, k, v), fn(q, k2, v2)
        caus[name] = {"max_change_before_300": float((a[:, :, :300] - b[:, :, :300]).abs().max()),
                      "max_change_after_300": float((a[:, :, 300:] - b[:, :, 300:]).abs().max())}
    res["causality_perturb_future_kv"] = caus
    ext = {}
    for sc in (10.0, 100.0, 1000.0):
        (qe, ke, ve), _ = tensors(L, torch.float32, scale=sc)
        r = dense_attention(qe.double(), ke.double(), ve.double())
        row = {}
        for dtype in (torch.float32, torch.float16):
            a = [x.to(dtype) for x in (qe, ke, ve)]
            for name, fn in [("dense", dense_attention), ("tiled", lambda x, y, z: tiled_attention(x, y, z, 128, 128)),
                             ("sdpa", sdpa_attention)]:
                try:
                    o = fn(*a)
                    row[f"{name}_{str(dtype).split('.')[-1]}"] = {"out_rel_vs_fp64": rel(o, r), "finite": bool(torch.isfinite(o).all())}
                except Exception as e:
                    row[f"{name}_{str(dtype).split('.')[-1]}"] = {"error": str(e)[:120]}
        ext[f"q_scale_{sc}"] = row
    res["extreme_scores"] = ext
    m = torch.ones(L, L, dtype=torch.bool, device="cuda")
    m[10] = False
    o = dense_attention(q, k, v, mask=m)
    res["all_masked_row"] = {"dense_row_output_maxabs": float(o[:, :, 10].abs().max()), "dense_finite": bool(torch.isfinite(o).all()),
                             "convention": "fully masked rows return zeros"}
    om = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m & torch.tril(torch.ones_like(m)))
    res["all_masked_row"]["sdpa_row_finite"] = bool(torch.isfinite(om[:, :, 10]).all())
    return res


def timing(args) -> dict:
    rows = []
    for L in LENGTHS:
        for dtype in (torch.float32, torch.float16):
            qkv, do = tensors(L, dtype)
            for name, fn in impls().items():
                if name == "sdpa_default":
                    continue
                for bw in (False, True):
                    row = {"L": L, "dtype": str(dtype).split(".")[-1], "impl": name, "mode": "fwd+bwd" if bw else "fwd"}
                    if name == "tiled128" and L > 4096 and bw:
                        row["skipped"] = "python tiled backward through autograd at L=8192 skipped (time)"
                        rows.append(row)
                        continue
                    try:
                        row.update(bench(fn, qkv, do, bw, reps=args.reps))
                    except torch.cuda.OutOfMemoryError as e:
                        row["error"] = "OutOfMemoryError"
                    except RuntimeError as e:
                        row["error"] = f"RuntimeError: {str(e)[:160]}"
                    torch.cuda.empty_cache()
                    rows.append(row)
                    print("time", L, row["dtype"], name, row["mode"], row.get("time_s", {}).get("mean"), row.get("error", ""), flush=True)
    return {"rows": rows}


def backend_probe() -> dict:
    out = {}
    for L in (1024,):
        for dtype in (torch.float32, torch.float16):
            qkv, _ = tensors(L, dtype)
            for name, be in BACKENDS.items():
                try:
                    with sdpa_kernel(be):
                        sdpa_attention(*qkv)
                    out[f"{name}_{str(dtype).split('.')[-1]}"] = "supported"
                except Exception as e:
                    out[f"{name}_{str(dtype).split('.')[-1]}"] = f"unsupported: {str(e)[:160]}"
    q, k, v = tensors(1024, torch.float16)[0]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        sdpa_attention(q, k, v)
        torch.cuda.synchronize()
    out["default_fp16_kernels"] = sorted({e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})[:12]
    q, k, v = tensors(1024, torch.float32)[0]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        sdpa_attention(q, k, v)
        torch.cuda.synchronize()
    out["default_fp32_kernels"] = sorted({e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})[:12]
    out["flags"] = {"flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
                    "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
                    "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled()}
    out["device_capability"] = list(torch.cuda.get_device_capability())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--ref-max", type=int, default=4096)
    args = ap.parse_args()
    meta = {"B": B, "H": H, "d": D, "lengths": LENGTHS, "env": env_info(), "seed": SEED,
            "reference": "dense FP32 attention (explicit scores) with autograd",
            "tiled_note": "Python loops over 128x128 tiles with online softmax in FP32 accumulators; backward via autograd "
                          "(stores per-tile intermediates); not a fused kernel"}
    save_json(f"{OUT}/backends.json", {**meta, **backend_probe()})
    save_json(f"{OUT}/correctness.json", {**meta, **correctness(args)})
    save_json(f"{OUT}/timing.json", {**meta, **timing(args)})


if __name__ == "__main__":
    main()
