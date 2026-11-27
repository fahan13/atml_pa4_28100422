from __future__ import annotations

import time

import torch


def _sync(dev) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


class Clock:
    def __init__(self, dev, on: bool) -> None:
        self.dev, self.on = dev, on
        self.t = {"draft_s": 0.0, "target_s": 0.0, "accept_s": 0.0, "cache_s": 0.0, "prefill_s": 0.0}
        self._k, self._s = None, 0.0

    def start(self, k: str) -> None:
        if self.on:
            _sync(self.dev)
            self._k, self._s = k, time.perf_counter()

    def stop(self) -> None:
        if self.on:
            _sync(self.dev)
            self.t[self._k] += time.perf_counter() - self._s


def dist(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    return torch.softmax(logits.double() / temperature, dim=-1) if logits.dtype == torch.float64 else \
        torch.softmax(logits.float() / temperature, dim=-1)


def sample(p: torch.Tensor, gen: torch.Generator) -> int:
    return int(torch.multinomial(p, 1, generator=gen))


def speculative_generate(target, draft, prompt: list[int], gamma: int, max_new: int, eos: set[int],
                         gen: torch.Generator, temperature: float = 1.0, timed: bool = False,
                         residual: str = "positive") -> dict:
    dev = target.device
    clk = Clock(dev, timed)
    target.reset()
    draft.reset()
    clk.start("prefill_s")
    if len(prompt) > 1:
        target.forward(prompt[:-1])
        draft.forward(prompt[:-1])
    clk.stop()
    pend_t, pend_d = [prompt[-1]], [prompt[-1]]
    out, rounds = [], []
    stop = None
    while len(out) < max_new and stop is None:
        g = min(gamma, max_new - len(out) - 1)
        d, qs = [], []
        clk.start("draft_s")
        if g > 0:
            lg = draft.forward(pend_d)[-1]
            ld0 = draft.length() - 1
            for i in range(g):
                q = dist(lg, temperature)
                qs.append(q)
                x = sample(q, gen)
                d.append(x)
                if i < g - 1:
                    lg = draft.forward([x])[-1]
        clk.stop()
        lt0 = target.length()
        clk.start("target_s")
        P = dist(target.forward(pend_t + d)[-(g + 1):], temperature)
        clk.stop()
        clk.start("accept_s")
        n, new, kind = 0, None, "bonus"
        for i in range(g):
            x = d[i]
            u = float(torch.rand((), generator=gen, device=gen.device))
            if u < min(1.0, float(P[i, x] / qs[i][x])):
                n += 1
                continue
            if residual == "positive":
                r = torch.clamp(P[i] - qs[i], min=0)
                r = r / r.sum() if float(r.sum()) > 0 else P[i]
            else:
                r = P[i]
            new, kind = sample(r, gen), "residual"
            break
        if new is None:
            new = sample(P[g], gen)
        clk.stop()
        emitted = d[:n] + [new]
        for j, t in enumerate(emitted):
            if t in eos:
                emitted = emitted[:j + 1]
                stop = "eos"
                break
        clk.start("cache_s")
        target.crop(lt0 + len(pend_t) + n)
        pend_t = [new]
        if g > 0:
            if n <= g - 1:
                draft.crop(ld0 + 1 + n)
                pend_d = [new]
            else:
                pend_d = [d[g - 1], new]
        else:
            pend_d = pend_d + [new]
        clk.stop()
        out += emitted
        rounds.append({"gamma": g, "proposed": g, "accepted": n, "kind": kind, "emitted": len(emitted)})
    if stop is None:
        stop = "length"
    return {"tokens": out, "stop": stop, "rounds": rounds, "timing": clk.t,
            "target_forwards": target.forwards, "draft_forwards": draft.forwards}


def target_generate(target, prompt: list[int], max_new: int, eos: set[int], gen: torch.Generator,
                    temperature: float = 1.0, timed: bool = False) -> dict:
    clk = Clock(target.device, timed)
    target.reset()
    clk.start("prefill_s")
    if len(prompt) > 1:
        target.forward(prompt[:-1])
    clk.stop()
    pend, out, stop = [prompt[-1]], [], "length"
    clk.start("target_s")
    while len(out) < max_new:
        x = sample(dist(target.forward(pend)[-1], temperature), gen)
        out.append(x)
        pend = [x]
        if x in eos:
            stop = "eos"
            break
    clk.stop()
    return {"tokens": out, "stop": stop, "timing": clk.t, "target_forwards": target.forwards}


def summarize_rounds(rounds: list[dict]) -> dict:
    prop = sum(r["proposed"] for r in rounds)
    acc = sum(r["accepted"] for r in rounds)
    examined = sum(min(r["accepted"] + 1, r["proposed"]) for r in rounds)
    vr = [r for r in rounds if r["proposed"] > 0]
    return {"rounds": len(rounds), "proposed": prop, "accepted": acc, "examined": examined,
            "accepted_over_proposed": acc / prop if prop else None,
            "accepted_over_examined": acc / examined if examined else None,
            "mean_accepted_prefix": sum(r["accepted"] for r in vr) / len(vr) if vr else None,
            "bonus_rounds": sum(r["kind"] == "bonus" and r["proposed"] > 0 for r in rounds),
            "full_accept_rounds": sum(r["accepted"] == r["proposed"] and r["proposed"] > 0 for r in rounds)}
