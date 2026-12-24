"""Slow, obviously-correct greedy reference for Drafts on Two Clocks.

Each request is run alone, prefilled in 128-token chunks, then decoded one
token at a time with greedy argmax.  EOS is an ordinary token.
"""

from __future__ import annotations

import torch


def _out_cache(out):
    """Return the KV cache from a model output across transformers versions."""
    cache = getattr(out, "past_key_values", None)
    if cache is None:
        cache = getattr(out, "cache", None)
    return cache


def run_oracle(model, request, chunk_size: int = 128, device: str = "cpu") -> list[int]:
    """Return the greedy token IDs for one request."""
    prompt_ids = list(request["prompt_ids"])
    output_tokens = int(request["output_tokens"])

    past = None
    out = None
    with torch.no_grad():
        for start in range(0, len(prompt_ids), chunk_size):
            chunk = prompt_ids[start : start + chunk_size]
            input_ids = torch.tensor([chunk], dtype=torch.long, device=device)
            out = model(
                input_ids=input_ids,
                past_key_values=past,
                use_cache=True,
            )
            past = _out_cache(out)

        token = int(out.logits[0, -1].argmax())
        generated = [token]
        for _ in range(output_tokens - 1):
            input_ids = torch.tensor([[token]], dtype=torch.long, device=device)
            out = model(
                input_ids=input_ids,
                past_key_values=past,
                use_cache=True,
            )
            past = _out_cache(out)
            token = int(out.logits[0, -1].argmax())
            generated.append(token)

    return generated


def run_oracle_all(model, requests, chunk_size: int = 128, device: str = "cpu"):
    """Return ``{request_id: token_ids}`` for every request."""
    return {
        request["request_id"]: run_oracle(
            model, request, chunk_size=chunk_size, device=device
        )
        for request in requests
    }
