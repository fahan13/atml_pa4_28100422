from __future__ import annotations

import torch

from common.utils import Timer
from task1_compress.model import layers

GROUPS = {"qkv": ("self_attn", "q_proj"), "o": ("self_attn", "o_proj"),
          "gateup": ("mlp", "gate_proj"), "down": ("mlp", "down_proj")}
GROUP_PROJS = {"qkv": ("q_proj", "k_proj", "v_proj"), "o": ("o_proj",), "gateup": ("gate_proj", "up_proj"),
               "down": ("down_proj",)}
PROJ_GROUP = {p: g for g, ps in GROUP_PROJS.items() for p in ps}


class Stats:
    def __init__(self, dim: int, device, gram: bool) -> None:
        self.gram = torch.zeros(dim, dim, device=device, dtype=torch.float32) if gram else None
        self.sq = torch.zeros(dim, device=device, dtype=torch.float32)
        self.abs = torch.zeros(dim, device=device, dtype=torch.float32)
        self.n = 0

    def add(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        if self.gram is not None:
            self.gram.addmm_(x.T, x)
        self.sq += (x * x).sum(0)
        self.abs += x.abs().sum(0)
        self.n += x.shape[0]

    @property
    def absmean(self) -> torch.Tensor:
        return self.abs / max(self.n, 1)


def _call_layer(layer, h, pe, pos):
    out = layer(h, attention_mask=None, position_ids=pos, position_embeddings=pe, use_cache=False)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def run_layerwise(model, ids: torch.Tensor, process, propagate_compressed: bool, batch: int = 8,
                  gram: bool = True, stop_after: int | None = None) -> dict:
    tm = {"forward_stats_s": 0.0, "process_s": 0.0, "propagate_s": 0.0}
    dev = next(model.parameters()).device
    ids = ids.to(dev)
    hs = torch.cat([model.model.embed_tokens(ids[i:i + batch]) for i in range(0, len(ids), batch)])
    pos = torch.arange(ids.shape[1], device=dev).unsqueeze(0)
    pe = model.model.rotary_emb(hs[:1], pos)
    for li, layer in enumerate(layers(model)):
        stats = {}
        handles = []
        for g, (parent, proj) in GROUPS.items():
            mod = getattr(getattr(layer, parent), proj)
            stats[g] = Stats(mod.in_features, dev, gram)
            handles.append(mod.register_forward_pre_hook(lambda m, a, g=g: stats[g].add(a[0])))
        t = Timer()
        outs = torch.empty_like(hs)
        for i in range(0, len(hs), batch):
            outs[i:i + batch] = _call_layer(layer, hs[i:i + batch], pe, pos)
        for h in handles:
            h.remove()
        tm["forward_stats_s"] += t()
        t = Timer()
        process(li, layer, stats)
        tm["process_s"] += t()
        del stats
        if propagate_compressed:
            t = Timer()
            for i in range(0, len(hs), batch):
                outs[i:i + batch] = _call_layer(layer, hs[i:i + batch], pe, pos)
            tm["propagate_s"] += t()
        hs = outs
        if stop_after is not None and li >= stop_after:
            break
    del hs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return tm
