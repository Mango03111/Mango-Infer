"""Device probability filtering; no logits or probability vectors copied to CPU."""

from __future__ import annotations

import torch

from mango.sampling import SamplingParams


def filtered_probabilities(logits: torch.Tensor, params: SamplingParams):
    """Return probabilities and vocabulary indices (optionally reduced by top-k)."""
    scores = logits.float()
    if params.top_k and params.top_k < scores.numel():
        scores, indices = torch.topk(scores, params.top_k)
    else:
        indices = None
    # Subtract before dividing: tiny positive temperatures cannot overflow
    # positive logits into +inf. The best token remains a finite zero.
    scores = (scores - scores.max()) / max(params.temperature, torch.finfo(torch.float32).tiny)
    probs = torch.softmax(scores, -1)
    if params.min_p:
        probs = probs.masked_fill(probs < probs.max() * params.min_p, 0)
    if params.top_p < 1:
        probs = probs / probs.sum()
        probs, order = probs.sort(descending=True)
        indices = order if indices is None else indices[order]
        # Keep the token crossing the threshold, including top-1 for tiny p.
        remove = probs.cumsum(-1) - probs >= params.top_p
        probs = probs.masked_fill(remove, 0)
    return probs, indices


def sample_batch(logits, requests):
    if all(req.temperature == 0 for req in requests):
        return logits.argmax(-1)
    samples = []
    for row, req in zip(logits, requests):
        params = req.sampling_params
        if (
            params.temperature == 0
            or params.top_k == 1
            or getattr(req, "cached_tokens", 0) < getattr(req, "prefill_end", 0)
        ):
            samples.append(row.argmax())
        else:
            probs, indices = filtered_probabilities(row, params)
            selected = torch.multinomial(probs, 1, generator=req.generator)[0]
            samples.append(selected if indices is None else indices[selected])
    return torch.stack(samples)
