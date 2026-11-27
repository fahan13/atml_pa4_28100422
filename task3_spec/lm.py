from __future__ import annotations

import torch


class HFLM:
    def __init__(self, model) -> None:
        self.model = model
        self.device = next(model.parameters()).device
        self.cache = None
        self.forwards = 0

    def reset(self) -> None:
        from transformers import DynamicCache

        self.cache = DynamicCache()
        self.forwards = 0

    def length(self) -> int:
        return 0 if self.cache is None else self.cache.get_seq_length()

    @torch.no_grad()
    def forward(self, tokens: list[int]) -> torch.Tensor:
        x = torch.tensor([tokens], device=self.device)
        out = self.model(input_ids=x, past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        self.forwards += 1
        return out.logits[0].float()

    def crop(self, n: int) -> None:
        self.cache.crop(n)


class MarkovLM:
    def __init__(self, first: torch.Tensor, trans: torch.Tensor, bos: int) -> None:
        self.first, self.trans, self.bos = first, trans, bos
        self.device = first.device
        self.state: list[int] = []
        self.forwards = 0

    def reset(self) -> None:
        self.state = []
        self.forwards = 0

    def length(self) -> int:
        return len(self.state)

    def _logits(self) -> torch.Tensor:
        gen = [t for t in self.state if t != self.bos]
        if not gen:
            return self.first.log()
        if len(gen) == 1:
            return self.trans[self.bos, gen[-1]].log()
        return self.trans[gen[-2], gen[-1]].log()

    def forward(self, tokens: list[int]) -> torch.Tensor:
        rows = []
        for t in tokens:
            self.state.append(t)
            rows.append(self._logits())
        self.forwards += 1
        return torch.stack(rows)

    def crop(self, n: int) -> None:
        self.state = self.state[:n]
