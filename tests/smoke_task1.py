from __future__ import annotations

import sys

import torch

import task1_compress.model as M
from tests.tiny import tiny_qwen2


class CharTok:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(c) % 997) for c in text]}


def fake_load(device="cpu", model_id=M.BASE_ID, revision=None):
    m = tiny_qwen2(layers=3, hidden=128, inter=256, vocab=152000)
    return m, CharTok(), "tiny"


if __name__ == "__main__":
    import task1_compress.run as R
    import task1_compress.select as S
    R.load_model = fake_load
    S.load_model = fake_load
    which = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    (R.main if which == "run" else S.main)()
