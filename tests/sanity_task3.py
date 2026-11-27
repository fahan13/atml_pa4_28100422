from __future__ import annotations

import torch

from common.utils import SEED, save_json
from task3_spec.common import EOS_IDS, chat_ids, load, test_prompts, train_prompts
from task3_spec.lm import HFLM
from task3_spec.sampler import speculative_generate, summarize_rounds, target_generate


@torch.no_grad()
def main() -> None:
    tgt, tt, rt = load("target")
    dr, dt, rd = load("draft")
    out = {"target_revision": rt, "draft_revision": rd, "target_vocab": tgt.config.vocab_size, "draft_vocab": dr.config.vocab_size,
           "eos_ids": sorted(EOS_IDS)}
    texts = ["Example 123", "Hello there", "A complicated example with 𝜋", "Invoice: purchased 8441 crates."]
    ps = test_prompts()[:5] + train_prompts()["short"][:5]
    out["tokenizer_ids_equal"] = all(tt.encode(s) == dt.encode(s) for s in texts)
    out["chat_template_equal"] = all(chat_ids(tt, p["text"]) == chat_ids(dt, p["text"]) for p in ps)
    out["chat_template_example"] = tt.decode(chat_ids(tt, ps[0]["text"]))
    ids = chat_ids(tt, ps[0]["text"])
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    cont = target_generate(HFLM(tgt), ids, 24, set(), gen)["tokens"]
    full = tgt(input_ids=torch.tensor([ids + cont], device="cuda"), use_cache=False).logits[0].float()
    T = HFLM(tgt)
    T.reset()
    T.forward(ids[:-1])
    parts = [T.forward([ids[-1]] + cont[:7]), T.forward(cont[7:15]), T.forward(cont[15:])]
    split = torch.cat(parts)
    ref = full[len(ids) - 1:]
    out["split_prefill_vs_full"] = {"max_abs_logit_diff": float((split - ref).abs().max()), "max_abs_logit": float(ref.abs().max()),
                                    "argmax_agree": float((split.argmax(-1) == ref.argmax(-1)).float().mean()),
                                    "finite": bool(torch.isfinite(split).all())}
    T.reset()
    T.forward(ids)
    n = T.length()
    T.forward([100, 200, 300, 400])
    T.crop(n)
    a = T.forward(cont[:6])
    T.reset()
    T.forward(ids)
    b = T.forward(cont[:6])
    out["crop_refeed_vs_direct_max_abs"] = float((a - b).abs().max())
    out["cache_length_after_crop_consistent"] = T.length() == len(ids) + 6
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    r = speculative_generate(HFLM(tgt), HFLM(tgt), ids, 4, 64, EOS_IDS, gen)
    out["draft_equals_target"] = summarize_rounds(r["rounds"])
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    r = speculative_generate(HFLM(tgt), HFLM(dr), ids, 4, 64, EOS_IDS, gen, timed=True)
    out["original_draft_gamma4_example"] = {**summarize_rounds(r["rounds"]), "stop": r["stop"], "tokens": len(r["tokens"]),
                                            "timing": r["timing"], "text": tt.decode(r["tokens"])}
    save_json("results/sanity/task3.json", out)
    print(out)


if __name__ == "__main__":
    main()
