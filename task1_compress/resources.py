from __future__ import annotations

import torch

from common.utils import summarize, timed_reps


@torch.no_grad()
def latency(model, prompt: torch.Tensor, reps: int = 5, warmup: int = 2, decode_tokens: int = 64) -> dict:
    dev = next(model.parameters()).device
    out = {}
    for L in (512, 2048):
        x = prompt[:, :L].to(dev)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t = timed_reps(lambda: model(input_ids=x, use_cache=True, logits_to_keep=1), reps, warmup)
        out[f"prefill_{L}_s"] = summarize(t)
        if torch.cuda.is_available():
            out[f"prefill_{L}_peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 1e9
    x = prompt[:, :512].to(dev)

    def decode():
        o = model(input_ids=x, use_cache=True, logits_to_keep=1)
        past = o.past_key_values
        nxt = o.logits[:, -1:].argmax(-1)
        from common.utils import Timer
        t = Timer()
        for _ in range(decode_tokens):
            o = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = o.logits[:, -1:].argmax(-1)
        return t()

    for _ in range(warmup):
        decode()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ts = [decode() for _ in range(reps)]
    out[f"decode_{decode_tokens}_s"] = summarize(ts)
    out["decode_ms_per_token"] = 1000 * out[f"decode_{decode_tokens}_s"]["mean"] / decode_tokens
    if torch.cuda.is_available():
        out["decode_peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 1e9
    out["protocol"] = {"batch": 1, "reps": reps, "warmup": warmup, "unit": "seconds, cuda-synchronized",
                       "decode": f"greedy, {decode_tokens} tokens after an untimed 512-token prefill", "prefill_logits": "last position only (logits_to_keep=1)",
                       "execution": "dense FP16 (zeros / dequantized weights stored as FP16; no sparse or low-bit kernel)"}
    return out
