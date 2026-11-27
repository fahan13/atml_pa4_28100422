from __future__ import annotations

import sys

import torch

import task3_spec.common as C
from tests.tiny import tiny_qwen2


class ChatTok:
    pad_token_id = 151643
    eos_token_id = 151645
    padding_side = "left"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + (ord(c) % 900) for c in text]}

    def encode(self, text):
        return self(text)["input_ids"]

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True):
        return [151644] + self.encode(msgs[0]["content"])[:60] + [151645, 151644, 77]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + (i % 26)) for i in ids if i < 151643)

    def save_pretrained(self, path):
        pass


def fake_load(which, device=None):
    m = tiny_qwen2(layers=2, hidden=128 if which == "target" else 64, inter=256, vocab=151936,
                   seed=0 if which == "target" else 1, dtype=torch.float32)
    m.generation_config.pad_token_id = 151643
    return m, ChatTok(), which


if __name__ == "__main__":
    C.load = fake_load
    import task3_spec.distill as D
    D.load = fake_load
    sys.argv = [sys.argv[0]] + sys.argv[1:]
    D.main()
