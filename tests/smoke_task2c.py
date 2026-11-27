from __future__ import annotations

import random
import sys

import task2_attn.kvcache as K
from tests.tiny import tiny_qwen2


class Tok:
    eos_token_id = 151645
    pad_token_id = 151643

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False):
        return "<s>user\n" + msgs[0]["content"] + "</s>\n<s>assistant\n"

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
        ids = [10 + (ord(c) % 900) for c in text]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def encode(self, text):
        return self(text)["input_ids"]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(48 + (i % 10)) for i in ids)


def cases():
    out = []
    for i, pos in enumerate(["start", "middle", "end"]):
        filler = "".join(random.Random(i).choice("abcdefgh ") for _ in range(2200))
        ev = f"IMPORTANT RECORD: code for CASE-{i} is 1234{i}."
        if pos == "start":
            ctx = ev + filler
        elif pos == "middle":
            ctx = filler[:1100] + ev + filler[1100:]
        else:
            ctx = filler + ev
        ut = ctx + "\nQUESTION_BEGIN\nWhat is the code for CASE? Reply with five digits."
        s = ut.index(ev)
        out.append({"id": f"KV-T-{pos}-0-00", "user_text": ut, "code": f"1234{i}", "position": pos, "distractors": 0,
                    "target_tokens": 2048, "evidence_char_start": s, "evidence_char_end": s + len(ev)})
    return out


if __name__ == "__main__":
    m = tiny_qwen2(layers=2, hidden=256, inter=256, vocab=151936)
    tok = Tok()
    K.load = lambda: (m, tok, "tiny")
    K.read_jsonl = lambda p: cases()
    K.find_data = lambda p: p
    sys.argv = [sys.argv[0]] + sys.argv[1:]
    K.main()
