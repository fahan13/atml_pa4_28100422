from __future__ import annotations

import torch


def tiny_qwen2(layers: int = 2, hidden: int = 256, inter: int = 512, vocab: int = 1000, seed: int = 0, dtype=torch.float32):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      tie_word_embeddings=True, attn_implementation="sdpa")
    m = Qwen2ForCausalLM(cfg).to(dtype).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "layernorm" in n or n.endswith("norm.weight"):
                p.uniform_(0.5, 1.5)
            if n.endswith("bias"):
                p.normal_(0, 0.02)
    return m
