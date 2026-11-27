from __future__ import annotations

import torch

from common.utils import save_json
from task1_compress import methods
from task1_compress.calib import run_layerwise
import task1_compress.calib as C
from task1_compress.data import load_sequences
from task1_compress.model import load_model, param_inventory, restore, snapshot


@torch.no_grad()
def main() -> None:
    model, tok, rev = load_model()
    inv = param_inventory(model)
    calib, _ = load_sequences("calibration")
    x = calib[:4].cuda()
    out = {"revision": rev, "inventory": inv, "eligible_matrices_expected": 28 * 7}
    ref = model(x, use_cache=False).logits.float()
    out["baseline_logits_finite"] = bool(torch.isfinite(ref).all())
    cap = []
    orig = C._call_layer

    def spy(layer, h, pe, pos):
        y = orig(layer, h, pe, pos)
        if layer is model.model.layers[-1]:
            cap.append(y)
        return y
    C._call_layer = spy
    run_layerwise(model, calib[:4], lambda *a: None, propagate_compressed=False, gram=False, batch=2)
    C._call_layer = orig
    hs = model.model(x, use_cache=False, output_hidden_states=True).hidden_states[-2]
    last = model.model.layers[-1]
    pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    full_last = orig(last, hs, model.model.rotary_emb(hs, pos), pos)
    lw = torch.cat(cap).float()
    fl = full_last.float()
    out["layerwise_vs_model_last_block"] = {"max_abs": float((lw - fl).abs().max()), "max_ref": float(fl.abs().max()),
                                           "rel_fro": float((lw - fl).norm() / fl.norm()),
                                           "note": "FP16 block outputs; differences come from batch size and SDPA mask path"}
    snap = snapshot(model)
    methods.compress_quant(model, calib, [4] * 28, awq=True, rescale_only=True)
    resc = model(x, use_cache=False).logits.float()
    out["awq_rescale_only"] = {"max_abs_logit_diff": float((resc - ref).abs().max()), "max_abs_logit": float(ref.abs().max()),
                               "argmax_agreement": float((resc.argmax(-1) == ref.argmax(-1)).float().mean()),
                               "rel_fro": float((resc - ref).norm() / ref.norm()),
                               "note": "scales folded in FP16 without rounding to the low-bit grid"}
    restore(model, snap)
    again = model(x, use_cache=False).logits.float()
    out["restore_exact"] = bool(torch.equal(again, ref))
    save_json("results/sanity/task1.json", out)
    print(out)


if __name__ == "__main__":
    main()
