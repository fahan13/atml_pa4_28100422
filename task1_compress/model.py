from __future__ import annotations

import math

import torch

from common.utils import revisions

BASE_ID = "Qwen/Qwen2.5-1.5B"
ELIGIBLE = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
GROUP = 128
META_BYTES = 3


def load_model(device: str = "cuda", model_id: str = BASE_ID, revision: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if revision is None:
        revision = revisions()["model_base"]
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok, revision


def layers(model):
    return model.model.layers


def proj_module(layer, proj: str):
    return getattr(layer.self_attn if proj in ELIGIBLE[:4] else layer.mlp, proj)


def eligible(model) -> list[tuple[str, int, str, torch.nn.Linear]]:
    out = []
    for i, layer in enumerate(layers(model)):
        for p in ELIGIBLE:
            out.append((f"model.layers.{i}.{'self_attn' if p in ELIGIBLE[:4] else 'mlp'}.{p}", i, p, proj_module(layer, p)))
    return out


def snapshot(model) -> dict:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def restore(model, snap: dict) -> None:
    sd = model.state_dict()
    with torch.no_grad():
        for k, v in snap.items():
            sd[k].copy_(v, non_blocking=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def restore_layer(model, snap: dict, idx: int) -> None:
    pre = f"model.layers.{idx}."
    sd = model.state_dict()
    with torch.no_grad():
        for k, v in snap.items():
            if k.startswith(pre):
                sd[k].copy_(v)


def param_inventory(model) -> dict:
    elig_ids = {id(m.weight) for _, _, _, m in eligible(model)}
    seen, n_elig, n_other, tied = set(), 0, 0, []
    names = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        if id(p) in seen:
            tied.append((names[id(p)], name))
            continue
        seen.add(id(p))
        names[id(p)] = name
        if id(p) in elig_ids:
            n_elig += p.numel()
        else:
            n_other += p.numel()
    if getattr(model.config, "tie_word_embeddings", False):
        emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
        if emb.data_ptr() == head.data_ptr() and not any("lm_head" in b for _, b in tied):
            tied.append(("model.embed_tokens.weight", "lm_head.weight"))
    return {"eligible_params": n_elig, "other_params": n_other, "unique_params": n_elig + n_other,
            "eligible_matrices": len(elig_ids), "tied": tied,
            "other_bytes_fp16": 2 * n_other, "dense_fp16_bytes": 2 * (n_elig + n_other)}


def packed_quant_bytes(rows: int, cols: int, bits: int, group: int = GROUP) -> int:
    groups = math.ceil(cols / group)
    payload = rows * math.ceil(groups * group * bits / 8)
    return payload + rows * groups * META_BYTES


def sparse_bytes(numel: int, nnz: int) -> int:
    return math.ceil(numel / 8) + 2 * nnz
