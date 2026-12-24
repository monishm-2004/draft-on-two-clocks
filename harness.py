"""Simulated-clock driver and token comparison for Drafts on Two Clocks.

The driver mirrors the judge contract: it releases each request once, sorted by
scheduled arrival (ties in fixture order), calls ``engine.step(arrivals, emit)``
with the due delta, timestamps commits inside the callback, and sleeps to the
next release when no delivered work remains.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SimpleContext:
    target: object
    device: str = "cpu"
    eos_id: int = 0
    max_active: int = 8


def run_engine(engine, requests, step_cost_ms: float = 1.0, max_steps: int = 100000):
    """Run ``engine`` over ``requests`` on a simulated clock.

    Returns ``(tokens, commits)`` where each is keyed by request ID.  ``tokens``
    holds emitted token IDs and ``commits`` holds the simulated commit times in
    milliseconds.
    """
    pending = sorted(
        enumerate(requests), key=lambda pair: (pair[1]["arrival_ms"], pair[0])
    )
    tokens = {r["request_id"]: [] for r in requests}
    commits = {r["request_id"]: [] for r in requests}
    clock = 0.0
    steps = 0

    def emit(request_id, token_id):
        tokens[request_id].append(int(token_id))
        commits[request_id].append(clock)

    def finished(request):
        return len(tokens[request["request_id"]]) >= request["output_tokens"]

    while not all(finished(r) for r in requests):
        if steps >= max_steps:
            raise RuntimeError(f"exceeded max_steps={max_steps}")

        due = [r for _, r in pending if r["arrival_ms"] <= clock]
        pending = [(i, r) for i, r in pending if r["arrival_ms"] > clock]

        delivered_unfinished = any(
            not finished(r) for r in requests if r["arrival_ms"] <= clock
        )
        if not due and not delivered_unfinished:
            if not pending:
                break
            clock = pending[0][1]["arrival_ms"]
            continue

        engine.step(due, emit)
        steps += 1
        clock += step_cost_ms

    return tokens, commits


def compare(oracle_tokens, engine_tokens):
    """Compare two token sequences.

    Returns ``"OK"``, ``("DIVERGE", index, expected, got)`` or
    ``("LENGTH", expected_len, got_len)``.
    """
    if len(oracle_tokens) != len(engine_tokens):
        return ("LENGTH", len(oracle_tokens), len(engine_tokens))
    for index, (expected, got) in enumerate(zip(oracle_tokens, engine_tokens)):
        if expected != got:
            return ("DIVERGE", index, expected, got)
    return "OK"


if __name__ == "__main__":  # pragma: no cover - manual demo
    import warnings

    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from engine import make_engine
    from oracle import run_oracle_all

    warnings.filterwarnings("ignore")

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(config).eval()

    requests = [
        {"request_id": "a", "arrival_ms": 0, "prompt_ids": [5, 9, 17, 23, 31], "output_tokens": 4},
        {"request_id": "b", "arrival_ms": 0, "prompt_ids": [3, 19, 27, 33, 41, 2, 14], "output_tokens": 3},
        {"request_id": "c", "arrival_ms": 5, "prompt_ids": [8, 16, 24, 32], "output_tokens": 5},
    ]
    oracle = run_oracle_all(model, requests)
    context = SimpleContext(target=model, device="cpu", eos_id=0, max_active=8)

    for variant in ("baseline", "ablation", "optimized"):
        engine = make_engine(context, variant)
        tokens, commits = run_engine(engine, requests)
        results = {rid: compare(oracle[rid], tokens[rid]) for rid in oracle}
        print(f"{variant:>10}: {results}")
