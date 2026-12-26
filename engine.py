"""Submission engine for Drafts on Two Clocks.

Implements the ``make_engine(context, variant)`` factory required by
``submission.py``.  Three variants are supported:

* ``baseline``  -- FIFO admission, one request per forward (reference shape).
* ``ablation``  -- same single-request decode path as ``baseline``.
* ``optimized`` -- decodes all currently-decoding requests in one batched
  forward (left-padded KV caches), while keeping prefill chunked at 128 tokens.

All variants are greedy and must match the oracle token-for-token.  EOS is an
ordinary token: every request emits exactly ``output_tokens`` tokens.
"""

from __future__ import annotations

from typing import Callable, Literal

import torch

try:  # transformers >= 4.36
    from transformers import DynamicCache
except ImportError:  # pragma: no cover - judge pins transformers 5.x
    DynamicCache = None  # type: ignore[assignment]


CHUNK_SIZE = 128


# ---------------------------------------------------------------------------
# KV-cache helpers (compatible with transformers 4.x and 5.x)
# ---------------------------------------------------------------------------
def _cache_kv(cache):
    """Return a list of ``(keys, values)`` tensors, one pair per layer."""
    if cache is None:
        return []
    layers = getattr(cache, "layers", None)
    if layers is not None:  # transformers 5.x
        return [(layer.keys, layer.values) for layer in layers]
    if hasattr(cache, "key_cache"):  # transformers 4.x
        return list(zip(cache.key_cache, cache.value_cache))
    # legacy tuple/list of (keys, values) pairs
    return [(pair[0], pair[1]) for pair in cache]

#Hugging Face models (model.generate() or model.forward(past_key_values=...)) won't accept a raw list[tuple[Tensor, Tensor]] directly in modern versions. They require a Cache object.
def _make_cache(kv_list):
    """Build a ``DynamicCache`` from a list of ``(keys, values)`` tensors."""
    if DynamicCache is None:  # pragma: no cover
        raise RuntimeError("transformers DynamicCache is required")
    try:
        return DynamicCache(ddp_cache_data=kv_list)
    except TypeError:  # older transformers signature
        cache = DynamicCache()
        for layer_idx, (keys, values) in enumerate(kv_list):
            cache.update(keys, values, layer_idx)
        return cache


def _cache_len(cache) -> int:
    if cache is None:
        return 0
    try:
        return int(cache.get_seq_length())
    except AttributeError:
        kv = _cache_kv(cache)
        return int(kv[0][0].shape[-2]) if kv else 0


def _out_cache(out):
    """Return the KV cache from a model output across transformers versions."""
    cache = getattr(out, "past_key_values", None)
    if cache is None:
        cache = getattr(out, "cache", None)
    return cache


# ---------------------------------------------------------------------------
# Per-request state
# ---------------------------------------------------------------------------
class RequestState:
    __slots__ = (
        "request_id",
        "prompt_ids",
        "output_tokens",
        "generated",
        "prefilled",
        "cache",
        "pending_input",
    )

    def __init__(self, request):
        self.request_id = request["request_id"]
        self.prompt_ids = list(request["prompt_ids"])
        self.output_tokens = int(request["output_tokens"])
        self.generated: list[int] = []
        self.prefilled = 0
        self.cache = None
        self.pending_input = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def prefilling(self) -> bool:
        return self.prefilled < self.prompt_len

    @property
    def done(self) -> bool:
        return len(self.generated) >= self.output_tokens


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self, context, variant: Literal["optimized", "ablation", "baseline"]): #literal is type hint that restricts variant to on of those list values 
        if variant not in ("optimized", "ablation", "baseline"):
            raise ValueError(f"unknown variant: {variant!r}")
        self.target = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = int(context.max_active)
        self.variant = variant
        self.chunk_size = CHUNK_SIZE
        self.queue: list[RequestState] = []
        self.active: dict[str, RequestState] = {}

    # -- driver entry point -------------------------------------------------
    def step(self, arrivals, emit: Callable[[str, int], None]) -> None: #emit is a callable function that takes a request_id and a token and does something with them (like sending them to the output)
        # 1. Absorb newly released requests.
        for request in arrivals:
            self.queue.append(RequestState(request))    

        # 2. Admit FIFO up to max_active.
        while len(self.active) < self.max_active and self.queue:
            state = self.queue.pop(0)
            self.active[state.request_id] = state

        # 3. Decode every request that already has a pending input token.
        decoding = [st for st in self.active.values() if st.pending_input is not None]
        if decoding:
            if self.variant == "optimized":
                self._batched_decode(decoding, emit)
            else:
                for state in decoding:
                    self._single_decode(state, emit)

        # 4. One 128-token prefill chunk for the oldest request still prefilling.
        oldest = next((st for st in self.active.values() if st.prefilling), None)
        if oldest is not None:
            self._prefill_chunk(oldest, emit)

    # -- commit helper ------------------------------------------------------
    def _commit(self, state: RequestState, token: int, emit) -> None:
        state.generated.append(token)
        emit(state.request_id, int(token))
        if len(state.generated) >= state.output_tokens:
            self.active.pop(state.request_id, None)
            state.cache = None
            state.pending_input = None
        else:
            state.pending_input = token

    # -- prefill ------------------------------------------------------------
    def _prefill_chunk(self, state: RequestState, emit) -> None:
        start = state.prefilled
        end = min(start + self.chunk_size, state.prompt_len)
        chunk = state.prompt_ids[start:end]
        input_ids = torch.tensor([chunk], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.target(
                input_ids=input_ids,
                past_key_values=state.cache,
                use_cache=True,
            )
        state.cache = _out_cache(out)
        state.prefilled = end
        if state.prefilled >= state.prompt_len:
            token = int(out.logits[0, -1].argmax())
            self._commit(state, token, emit)

    # -- single-request decode ---------------------------------------------
    def _single_decode(self, state: RequestState, emit) -> None:
        input_ids = torch.tensor(
            [[state.pending_input]], dtype=torch.long, device=self.device
        )
        with torch.no_grad():
            out = self.target(
                input_ids=input_ids,
                past_key_values=state.cache,
                use_cache=True,
            )
        state.cache = _out_cache(out)
        token = int(out.logits[0, -1].argmax())
        self._commit(state, token, emit)

    # -- batched decode -----------------------------------------------------
    def _batched_decode(self, states: list[RequestState], emit) -> None:
        batch = len(states)
        per_state_kv = [_cache_kv(st.cache) for st in states]
        lengths = [_cache_len(st.cache) for st in states]
        max_len = max(lengths)
        num_layers = len(per_state_kv[0])

        # Left-pad each request's cache to max_len and stack along batch.
        padded_kv = []
        for layer_idx in range(num_layers):
            keys_list = []
            values_list = []
            for state_kv in per_state_kv:
                keys, values = state_kv[layer_idx]
                pad = max_len - keys.shape[-2]
                if pad:
                    keys = torch.cat(
                        [
                            keys.new_zeros(
                                keys.shape[0], keys.shape[1], pad, keys.shape[3]
                            ),
                            keys,
                        ],
                        dim=-2,
                    )
                    values = torch.cat(
                        [
                            values.new_zeros(
                                values.shape[0], values.shape[1], pad, values.shape[3]
                            ),
                            values,
                        ],
                        dim=-2,
                    )
                keys_list.append(keys)
                values_list.append(values)
            padded_kv.append(
                (torch.cat(keys_list, dim=0), torch.cat(values_list, dim=0))
            )

        padded_cache = _make_cache(padded_kv)

        attention_mask = torch.zeros(
            batch, max_len + 1, dtype=torch.long, device=self.device
        )
        for i, length in enumerate(lengths):
            attention_mask[i, max_len - length :] = 1

        position_ids = torch.tensor(
            [[length] for length in lengths], dtype=torch.long, device=self.device
        )
        input_ids = torch.tensor(
            [[st.pending_input] for st in states],
            dtype=torch.long,
            device=self.device,
        )

        with torch.no_grad():
            out = self.target(
                input_ids=input_ids,
                past_key_values=padded_cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=True,
            )

        out_kv = _cache_kv(_out_cache(out))
        tokens = out.logits[:, -1].argmax(-1).tolist()

        # Extract each request's real (unpadded) cache slice.
        for i, state in enumerate(states):
            new_len = lengths[i] + 1
            start = max_len + 1 - new_len
            state_kv = [
                (
                    keys[i : i + 1, :, start:, :].clone(),
                    values[i : i + 1, :, start:, :].clone(),
                )
                for keys, values in out_kv
            ]
            state.cache = _make_cache(state_kv)

        for state, token in zip(states, tokens):
            self._commit(state, int(token), emit)


def make_engine(context, variant: Literal["optimized", "ablation"]):
    """Factory exported by ``submission.py``."""
    return Engine(context, variant)
