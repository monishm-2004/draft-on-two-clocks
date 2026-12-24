# Phase 1 Handoff — Foundation (engine, oracle, harness, correctness tests)

> Status: **implemented (Phase 1 complete).** `engine.py`, `oracle.py`,
> `harness.py`, and `test_correctness.py` are in place; `submission.py`
> exports `make_engine`. All 40 correctness tests pass on the tiny model.

## Goal of Phase 1

Build the correctness foundation so every later optimization (batching, prefix
reuse, speculative decoding) can be verified against a trusted reference:

1. `engine.py` — the submission engine (`make_engine`), with `baseline`,
   `ablation`, and `optimized` variants.
2. `oracle.py` — slow, obviously-correct greedy reference (one request at a
   time, 128-token prefill chunks).
3. `harness.py` — simulated-clock driver + token comparison.
4. `test_correctness.py` — pytest suite on the tiny model.
5. Wire `submission.py` to export `make_engine` from `engine.py`.

## Environment (already set up)

- Workspace: `/home/monish-m/Downloads/iicpc hackathon/participant-kit (1) (1)/drafts-on-two-clocks`
- Repo: `https://github.com/monishm-2004/draft-on-two-clocks.git`, branch `main`
- Git identity: `monishm-2004`, `ec23i1009@iiitdm.ac.in`
- Local `.venv` (CPU only, no GPU): torch `2.16.0+cpu`, transformers `5.27.1`,
  pytest `9.2.0`
- Judge pins torch `2.12.0+cu126`, transformers `5.15.1` (newer locally).
  Write compatibility code; prefer `past_key_values` over the newer `cache`
  keyword.
- `.gitignore` excludes `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`,
  `public-inputs.json`, `*.safetensors`, `*.bin`.
- Real Qwen2.5-1.5B runs must happen on Colab T4 (Phase 2).

## Contract essentials (from problem-statement.md)

`submission.py` exports:

```python
def make_engine(context, variant: Literal["optimized", "ablation"]) -> Engine
```

- `context`: `target` (loaded `Qwen2ForCausalLM`), `device`, `eos_id`,
  `max_active` (8).
- `Engine.step(arrivals: list[Request], emit: Callable[[str, int], None]) -> None`
- `Request`: `request_id`, `arrival_ms`, `prompt_ids`, `output_tokens`
  (`steady` stripped).
- `arrivals` is a **delta** of newly due requests, often empty; engine must
  retain unfinished state and progress when empty.
- `emit` is synchronous inside `step`, timestamped on receipt. Must emit
  **exactly** `output_tokens` tokens, even after EOS (EOS is ordinary).
- At most **8 commits per request per step**.
- At most **8 active requests**; queue excess.
- No future arrivals, no ID-based workload sniffing, no cross-trial state reuse.
- Prefix reuse within a replay is allowed.
- 90s replay limit.
- Driver supplies each request once, sorted by scheduled arrival, ties fixture
  order. TTFT is measured from scheduled arrival, not delivery.

## Reference baseline behavior

FIFO admit up to 8. Each step: decode one token for each already-decoding
request in admission order (one request per forward), then one 128-token
prefill chunk for the oldest request still in prefill. One request per forward.
First token comes from the final prefill chunk logits; feed the committed token
into the next decode forward.

Oracle: each request alone, same 128-token chunk size, greedy argmax.

## Phase 1 file plan

### `engine.py`

- `RequestState`: `request_id`, `prompt_ids`, `output_tokens`, `generated`,
  `prefilled`, `cache`, `pending_input`.
- `Engine(context, variant)`:
  - `queue`, `active` dict (insertion order).
  - `step`: absorb arrivals; admit FIFO up to `max_active`; decode all decoding
    requests (batched if `optimized`, single if `ablation`/`baseline`); then one
    128-token prefill chunk for the oldest prefilling request; emit tokens.
  - `_prefill_chunk`: chunk prompt, forward with cache, update cache/prefilled;
    when prefill completes, argmax last logits, emit first token, set
    `pending_input`; remove if done.
  - `_single_decode`: feed `pending_input`, update cache, argmax, emit, remove
    if done.
  - `_batched_decode`: left-pad caches, mask, `position_ids`, forward, extract
    caches, argmax each, emit, remove done.
  - `make_engine(context, variant)`.
- Variants: `baseline` and `ablation` single decode; `optimized` batched decode.
  (Phase 4 will add prefix cache / other mechanism so ablation is distinct.)

### `oracle.py`

- `run_oracle(model, request, chunk_size=128, device="cpu")`: prefill chunks,
  greedy decode `output_tokens`.
- `run_oracle_all(model, requests, ...)`.

### `harness.py`

- `SimpleContext(target, device, eos_id, max_active)`.
- `run_engine(engine, requests, step_cost_ms=1.0, max_steps=100000)`:
  simulated-clock driver; due arrivals; emit records tokens and commit times;
  sleep to next arrival when idle; guard `max_steps`.
- `compare(oracle_tokens, engine_tokens)` → OK / DIVERGE(first index, expected,
  got) / LENGTH.
- Optional `__main__` demo on tiny model.

### `test_correctness.py` (pytest)

- Tiny model builder.
- Parametrized variants `baseline`/`optimized`/`ablation` vs oracle.
- Long prompt >128 (chunked prefill).
- >8 requests queued (12 requests, `max_active=8`).
- Repeated prompts.
- EOS ordinary (set `eos_id` to a generated token, still full output length).
- Maybe canary synthetic-logits test.

### `submission.py`

- Export `make_engine` from `engine.py`, keep Protocol/TypedDict definitions.

## Key technical findings (already verified)

### Tiny model

Config: vocab 128, hidden 64, 2 layers, 4 query heads, 2 KV heads, head_dim 16,
intermediate 128, max_position 512, ~90,688 params. See `tiny_model_demo.py`.

### Cache API (transformers 5.27.1 local)

- `DynamicCache` has `.layers` list; each `DynamicLayer` has `.keys`, `.values`,
  `.is_initialized`.
- `DynamicCache(ddp_cache_data=kv_list)` works where `kv_list` is a list of
  `(keys, values)` tensors.
- Passing a tuple as `past_key_values` fails
  (`'tuple' object has no attribute 'get_query_offset'`).
- `past_key_values` keyword works but emits a deprecation warning; use it for
  judge compatibility.
- `cache.get_seq_length()` works.
- `DynamicLayer()` then set `.keys`, `.values`, `.is_initialized=True` works.
- Older-transformers fallback: handle `.key_cache`/`.value_cache` if `.layers`
  absent.

### Verified batched decode approach

Tested with two prompts of lengths 5 and 7:

1. Prefill each request separately to get per-request cache.
2. Left-pad caches to max length `L` (real tokens at the end).
3. Build `DynamicCache(ddp_cache_data=...)` with batch `B`.
4. `attention_mask` shape `[B, L+1]`: for each request set positions
   `L - len_i` through `L` to 1 (real tokens + new token).
5. `position_ids` shape `[B, 1]` = actual cache length per request.
6. Run model with `input_ids` shape `[B, 1]`, `past_key_values=padded_cache`,
   `attention_mask`, `position_ids`, `use_cache=True`.
7. Extract each request's cache from output: contiguous slice
   `[:, :, L+1-new_len:, :]` where `new_len = old_len + 1` (left-padded layout).
8. Verified batched argmax matched single-request argmax; extracted cache
   round-trip matched full recompute.

## Next actions

1. Write `engine.py`, `oracle.py`, `harness.py`, `test_correctness.py`.
2. Update `submission.py` to export `make_engine`.
3. Run `.venv/bin/python -m pytest test_correctness.py -v`.
4. Run the harness demo on the tiny model.
5. Commit and push to `origin main`.
6. Phase 2: Colab T4 real-model correctness (user needs a T4 session ready).

## Gotchas

- `past_key_values` keyword (not `cache`) for judge compatibility.
- First token comes from prefill logits; last emitted token is not fed back.
- Cache length after N generated tokens = `prompt_len + (N - 1)`.
- `emit` must be called synchronously inside `step`.
- EOS is ordinary — never stop early.
- `arrivals` is a delta; empty arrivals still require progress.
- TTFT measured from scheduled arrival, not delivery.
