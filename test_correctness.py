"""Correctness tests for the Phase 1 engine, oracle, and harness.

Run with:  .venv/bin/python -m pytest test_correctness.py -v
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

from engine import make_engine
from harness import SimpleContext, compare, run_engine
from oracle import run_oracle, run_oracle_all

warnings.filterwarnings("ignore")

VOCAB = 128
VARIANTS = ("baseline", "ablation", "optimized")


# ---------------------------------------------------------------------------
# Tiny model + helpers
# ---------------------------------------------------------------------------
def build_tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    return Qwen2ForCausalLM(config).eval()


@pytest.fixture(scope="module")
def model():
    return build_tiny_model()


def make_context(model, max_active: int = 8, eos_id: int = 0):
    return SimpleContext(target=model, device="cpu", eos_id=eos_id, max_active=max_active)


def run_variant(model, requests, variant, max_active: int = 8, eos_id: int = 0):
    context = make_context(model, max_active=max_active, eos_id=eos_id)
    engine = make_engine(context, variant)
    return run_engine(engine, requests)


def assert_matches_oracle(model, requests, variant, max_active: int = 8, eos_id: int = 0):
    oracle = run_oracle_all(model, requests)
    tokens, commits = run_variant(
        model, requests, variant, max_active=max_active, eos_id=eos_id
    )
    for request in requests:
        rid = request["request_id"]
        assert len(tokens[rid]) == request["output_tokens"], (
            rid,
            len(tokens[rid]),
            request["output_tokens"],
        )
        result = compare(oracle[rid], tokens[rid])
        assert result == "OK", (rid, result, oracle[rid], tokens[rid])
    return tokens, commits


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", VARIANTS)
def test_variants_match_oracle(model, variant):
    requests = [
        {"request_id": "r0", "arrival_ms": 0, "prompt_ids": [5, 9, 17, 23, 31], "output_tokens": 4},
        {"request_id": "r1", "arrival_ms": 0, "prompt_ids": [3, 19, 27, 33, 41, 2, 14], "output_tokens": 3},
        {"request_id": "r2", "arrival_ms": 5, "prompt_ids": [8, 16, 24, 32], "output_tokens": 5},
        {"request_id": "r3", "arrival_ms": 12, "prompt_ids": [1, 2, 3], "output_tokens": 1},
    ]
    assert_matches_oracle(model, requests, variant)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("prompt_len", [1, 127, 128, 129, 256, 300])
def test_long_prompt_chunked_prefill(model, variant, prompt_len):
    prompt = [(i * 7 + 3) % VOCAB for i in range(prompt_len)]
    requests = [
        {"request_id": "long", "arrival_ms": 0, "prompt_ids": prompt, "output_tokens": 5}
    ]
    assert_matches_oracle(model, requests, variant)


@pytest.mark.parametrize("variant", VARIANTS)
def test_more_than_max_active_queued(model, variant):
    requests = [
        {
            "request_id": f"q{i}",
            "arrival_ms": 0,
            "prompt_ids": [(i * 11 + j) % VOCAB for j in range(6)],
            "output_tokens": 3,
        }
        for i in range(12)
    ]
    assert_matches_oracle(model, requests, variant, max_active=8)


@pytest.mark.parametrize("variant", VARIANTS)
def test_repeated_prompts(model, variant):
    prompt = [5, 9, 17, 23, 31, 42, 7, 11]
    requests = [
        {"request_id": "dup0", "arrival_ms": 0, "prompt_ids": prompt, "output_tokens": 4},
        {"request_id": "dup1", "arrival_ms": 0, "prompt_ids": prompt, "output_tokens": 6},
        {"request_id": "dup2", "arrival_ms": 3, "prompt_ids": prompt, "output_tokens": 2},
    ]
    assert_matches_oracle(model, requests, variant)


@pytest.mark.parametrize("variant", VARIANTS)
def test_eos_is_ordinary(model, variant):
    requests = [
        {"request_id": "eos", "arrival_ms": 0, "prompt_ids": [5, 9, 17, 23, 31], "output_tokens": 6}
    ]
    oracle = run_oracle(model, requests[0])
    eos_id = oracle[0]  # force the first generated token to be EOS
    assert oracle[0] == eos_id
    tokens, _ = assert_matches_oracle(model, requests, variant, eos_id=eos_id)
    assert len(tokens["eos"]) == 6


@pytest.mark.parametrize("variant", VARIANTS)
def test_empty_arrivals_still_progress(model, variant):
    requests = [
        {"request_id": "late", "arrival_ms": 10, "prompt_ids": [5, 9, 17], "output_tokens": 3}
    ]
    context = make_context(model)
    engine = make_engine(context, variant)
    emitted = []

    def emit(rid, tok):
        emitted.append((rid, tok))

    # No work yet: must be a no-op.
    engine.step([], emit)
    assert emitted == []

    # Deliver the request, then advance with empty arrivals.
    engine.step(requests, emit)
    for _ in range(10):
        engine.step([], emit)
    assert len(emitted) == 3
    assert all(rid == "late" for rid, _ in emitted)


@pytest.mark.parametrize("variant", VARIANTS)
def test_commit_and_active_limits(model, variant):
    requests = [
        {
            "request_id": f"lim{i}",
            "arrival_ms": 0,
            "prompt_ids": [(i * 13 + j) % VOCAB for j in range(4)],
            "output_tokens": 4,
        }
        for i in range(12)
    ]
    context = make_context(model, max_active=8)
    inner = make_engine(context, variant)

    class CheckingEngine:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.max_active_seen = 0
            self.max_commits_per_step = 0

        def step(self, arrivals, emit):
            counts: dict[str, int] = {}

            def wrapped_emit(rid, tok):
                counts[rid] = counts.get(rid, 0) + 1
                emit(rid, tok)

            self.wrapped.step(arrivals, wrapped_emit)
            self.max_active_seen = max(
                self.max_active_seen, len(self.wrapped.active)
            )
            self.max_commits_per_step = max(
                self.max_commits_per_step, max(counts.values(), default=0)
            )

    checker = CheckingEngine(inner)
    tokens, _ = run_engine(checker, requests)
    assert checker.max_active_seen <= 8
    assert checker.max_commits_per_step <= 8
    oracle = run_oracle_all(model, requests)
    for request in requests:
        rid = request["request_id"]
        assert compare(oracle[rid], tokens[rid]) == "OK"


# ---------------------------------------------------------------------------
# Synthetic canary (adapter-canary.json): argmax ties + EOS ordinary
# ---------------------------------------------------------------------------
class _FakeModel:
    """Returns fixed next-token logits keyed by the token position."""

    def __init__(self, rows, prompt_len):
        self.rows = torch.tensor(rows, dtype=torch.float32)
        self.prompt_len = prompt_len

    def __call__(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        position_ids=None,
        use_cache=True,
    ):
        batch, seq = input_ids.shape
        past_len = 0 if past_key_values is None else int(past_key_values.get_seq_length())
        if position_ids is not None:
            positions = position_ids[:, -1].tolist()
        else:
            positions = [past_len + seq - 1] * batch
        logits = torch.zeros(batch, seq, self.rows.shape[1])
        for i, pos in enumerate(positions):
            row = int(pos) - (self.prompt_len - 1)
            logits[i, -1] = self.rows[row]
        new_len = past_len + seq
        kv = [(torch.zeros(batch, 1, new_len, 1), torch.zeros(batch, 1, new_len, 1))]
        cache = DynamicCache(ddp_cache_data=kv)
        return SimpleNamespace(logits=logits, past_key_values=cache)


@pytest.mark.parametrize("variant", VARIANTS)
def test_canary_synthetic_logits(variant):
    rows = [
        [0, 0, 0, 0, 0, 3, 0, 0],
        [0, 0, 4, 0, 0, 0, 4, 0],
        [5, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 6],
    ]
    expected = [5, 2, 0, 7]
    fake = _FakeModel(rows, prompt_len=2)
    context = SimpleContext(target=fake, device="cpu", eos_id=0, max_active=8)
    engine = make_engine(context, variant)
    requests = [
        {"request_id": "adapter-canary", "arrival_ms": 0, "prompt_ids": [1, 4], "output_tokens": 4}
    ]
    tokens, _ = run_engine(engine, requests)
    assert tokens["adapter-canary"] == expected


def test_submission_exports_make_engine():
    import submission

    assert callable(submission.make_engine)
