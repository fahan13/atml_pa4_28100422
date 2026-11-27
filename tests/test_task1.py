from __future__ import annotations

import torch

from task1_compress import methods
from task1_compress.calib import run_layerwise
from task1_compress.model import eligible, param_inventory, snapshot, restore
from task1_compress.prune import nm_mask, row_mask
from tests.tiny import tiny_qwen2


def _ids(n=6, L=64, vocab=1000):
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, vocab, (n, L), generator=g)


def test_inventory():
    m = tiny_qwen2()
    inv = param_inventory(m)
    assert inv["eligible_matrices"] == 2 * 7
    assert ("model.embed_tokens.weight", "lm_head.weight") in [tuple(t) for t in inv["tied"]]
    total = sum(p.numel() for p in {id(p): p for p in m.parameters()}.values())
    assert inv["unique_params"] == total
    return inv


def test_layerwise_matches_model():
    m = tiny_qwen2()
    ids = _ids()
    seen = []
    run_layerwise(m, ids, lambda li, layer, st: seen.append(li), propagate_compressed=False, batch=2)
    hs = {}
    h = m.model.layers[-1].register_forward_hook(lambda mod, a, o: hs.setdefault("x", o[0] if isinstance(o, tuple) else o))
    m(ids, use_cache=False)
    h.remove()
    cap = {}

    def last(li, layer, st):
        pass
    import task1_compress.calib as C
    orig = C._call_layer
    outs = []

    def spy(layer, x, pe, pos):
        y = orig(layer, x, pe, pos)
        if layer is m.model.layers[-1]:
            outs.append(y)
        return y
    C._call_layer = spy
    run_layerwise(m, ids, last, propagate_compressed=False, batch=2)
    C._call_layer = orig
    y = torch.cat(outs)
    return float((y - hs["x"]).abs().max())


def test_awq_rescale_preserves():
    m = tiny_qwen2()
    ids = _ids()
    with torch.no_grad():
        ref = m(ids[:2], use_cache=False).logits
    methods.compress_quant(m, ids, [4, 4], awq=True, rescale_only=True, batch=2)
    with torch.no_grad():
        out = m(ids[:2], use_cache=False).logits
    return float((out - ref).abs().max()), float(ref.abs().max())


def test_counts_exact():
    m = tiny_qwen2(layers=4)
    shp = methods.shapes(m)
    for tgt in (0.5, 0.75):
        bs = [tgt + d for d in (-0.13, 0.05, 0.11, -0.03)]
        k = methods.block_counts(shp, bs, tgt)
        assert sum(int(v.sum()) for v in k.values()) == methods.target_zeros(shp, tgt)
    return True


def test_masks():
    s = torch.rand(8, 16)
    keep = row_mask(s, 4)
    assert (keep.sum(1) == 12).all()
    keep2 = row_mask(s, torch.tensor([3, 4, 5, 6, 3, 4, 5, 6]))
    assert keep2.sum(1).tolist() == [13, 12, 11, 10, 13, 12, 11, 10]
    nm = nm_mask(s)
    assert (nm.view(8, 4, 4).sum(-1) == 2).all()
    return True


def test_run_methods():
    m = tiny_qwen2()
    snap = snapshot(m)
    ids = _ids()
    shp = methods.shapes(m)
    out = {}
    for meth in ("magnitude", "wanda"):
        restore(m, snap)
        r = methods.compress_prune(m, ids, meth, methods.uniform_counts(shp, 0.5), batch=2)
        z = sum(x["zeros"] for x in r["per_proj"])
        out[meth] = (z, methods.target_zeros(shp, 0.5), sum(x["rel_out_err"] for x in r["per_proj"]))
    restore(m, snap)
    r = methods.compress_prune(m, ids, "wanda", {}, nm=True, batch=2)
    out["nm"] = sum(x["zeros"] for x in r["per_proj"])
    for awq in (False, True):
        restore(m, snap)
        r = methods.compress_quant(m, ids, [3, 3], awq=awq, batch=2)
        out[f"q3_awq{awq}"] = sum(x["rel_out_err"] for x in r["per_proj"])
    restore(m, snap)
    assert all(torch.equal(v, m.state_dict()[k].cpu()) for k, v in snap.items())
    return out


if __name__ == "__main__":
    print("inventory", test_inventory())
    print("layerwise max diff", test_layerwise_matches_model())
    print("awq rescale max diff / max logit", test_awq_rescale_preserves())
    print("counts", test_counts_exact(), "masks", test_masks())
    print("methods", test_run_methods())
