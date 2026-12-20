"""
tiny_model_demo.py -- a real (but tiny) Qwen2 model on CPU.

No download, no GPU, random weights: 2 layers, 64 hidden units.
The point is to watch the *mechanics* -- prefill, KV cache, greedy decode,
batching -- on a model small enough to run in milliseconds.

Run:  /tmp/tinyllm-venv/bin/python tiny_model_demo.py
"""

import warnings

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

warnings.filterwarnings("ignore")   # transformers 5.x deprecation chatter

torch.manual_seed(0)
VOCAB = 128


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def build_model():
    cfg = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    return Qwen2ForCausalLM(cfg).eval()


def cache_len(past):
    """How many tokens are stored in the KV cache."""
    if past is None:
        return 0
    try:
        return past.get_seq_length()
    except AttributeError:
        return past[0][0].shape[-2]


def cache_kv(past, layer=0):
    """Return (keys, values) for one layer, across transformers versions."""
    try:
        lay = past.layers[layer]          # transformers 5.x
        return lay.keys, lay.values
    except AttributeError:
        return past[layer][0], past[layer][1]   # transformers 4.x


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# ----------------------------------------------------------------------
# 1. The model is just a next-token scorer
# ----------------------------------------------------------------------
section("1. The model is a next-token scorer. That is all it does.")
model = build_model()
n_params = sum(p.numel() for p in model.parameters())
print(f"model: {n_params:,} parameters, {len(model.model.layers)} layers, "
      f"vocab {VOCAB}")

prompt = [5, 9, 17, 23, 31, 42, 7, 11]
with torch.no_grad():
    out = model(input_ids=torch.tensor([prompt]), use_cache=False)

print(f"\nprompt ({len(prompt)} tokens): {prompt}")
print(f"logits shape: {tuple(out.logits.shape)}  ->  [batch, seq, vocab]")
print("  one row of scores per position; only the LAST row predicts the next token")

last = out.logits[0, -1]
print(f"\nlast-position scores (first 8 of {VOCAB}): {[round(x, 3) for x in last[:8].tolist()]}")
print(f"argmax -> token {int(last.argmax())}   <-- greedy choice")


# ----------------------------------------------------------------------
# 2. One request, end to end: prefill in chunks, then decode
# ----------------------------------------------------------------------
section("2. One request, end to end: prefill then decode")
prompt = [5, 9, 17, 23, 31, 42, 7, 11, 3, 19, 27, 33]   # 12 tokens
OUTPUT_TOKENS = 6
CHUNK = 4

print(f"prompt: {len(prompt)} tokens, want {OUTPUT_TOKENS} output tokens, "
      f"prefill chunk = {CHUNK}\n")

past = None
out = None
for start in range(0, len(prompt), CHUNK):
    chunk = prompt[start:start + CHUNK]
    with torch.no_grad():
        out = model(input_ids=torch.tensor([chunk]),
                    past_key_values=past, use_cache=True)
    past = out.past_key_values
    print(f"  PREFILL chunk {str(chunk):<20} -> cache now holds {cache_len(past):>2} tokens")

tok = int(out.logits[0, -1].argmax())
generated = [tok]
print(f"  first token comes from the LAST prefill chunk's scores -> {tok}")

for step in range(OUTPUT_TOKENS - 1):
    with torch.no_grad():
        out = model(input_ids=torch.tensor([[tok]]),
                    past_key_values=past, use_cache=True)
    past = out.past_key_values
    prev, tok = tok, int(out.logits[0, -1].argmax())
    generated.append(tok)
    print(f"  DECODE  fed {prev:>3} -> token {tok:>3}   "
          f"(cache now {cache_len(past):>2} tokens)")

print(f"\n  output: {generated}")
print("  note: each decode step feeds ONE token, not the whole prompt again.")


# ----------------------------------------------------------------------
# 3. What the KV cache actually is
# ----------------------------------------------------------------------
section("3. What the KV cache actually is")
k, v = cache_kv(past, 0)
print(f"cache has {len(past)} layers (one per transformer layer)")
print(f"layer 0 key   shape: {tuple(k.shape)}  -> [batch, kv_heads, seq, head_dim]")
print(f"layer 0 value shape: {tuple(v.shape)}")
print(f"total tokens cached: {cache_len(past)}")
print("\nThis is the memory that lets decode skip re-reading the prompt.")
print("It grows by exactly 1 token per decode step, per request.")


# ----------------------------------------------------------------------
# 4. Batching: 3 requests in one forward vs 3 separate forwards
# ----------------------------------------------------------------------
section("4. Batching: 3 requests in one forward vs 3 separate forwards")
prompts = [
    [5, 9, 17, 23, 31, 42, 7, 11],
    [3, 19, 27, 33, 41, 2, 14, 28],
    [8, 16, 24, 32, 40, 1, 13, 25],
]
N = 4


def generate_single(p, n):
    with torch.no_grad():
        o = model(input_ids=torch.tensor([p]), use_cache=True)
    ps = o.past_key_values
    t = int(o.logits[0, -1].argmax())
    toks = [t]
    for _ in range(n - 1):
        with torch.no_grad():
            o = model(input_ids=torch.tensor([[t]]), past_key_values=ps, use_cache=True)
        ps = o.past_key_values
        t = int(o.logits[0, -1].argmax())
        toks.append(t)
    return toks


def generate_batched(ps, n):
    with torch.no_grad():
        o = model(input_ids=torch.tensor(ps), use_cache=True)
    cache = o.past_key_values
    t = o.logits[:, -1].argmax(-1).tolist()
    all_toks = [[x] for x in t]
    for _ in range(n - 1):
        with torch.no_grad():
            o = model(input_ids=torch.tensor(t).unsqueeze(1),
                      past_key_values=cache, use_cache=True)
        cache = o.past_key_values
        t = o.logits[:, -1].argmax(-1).tolist()
        for i, x in enumerate(t):
            all_toks[i].append(x)
    return all_toks


single = [generate_single(p, N) for p in prompts]
batched = generate_batched(prompts, N)

print(f"{'request':<10}{'one-at-a-time':<26}{'batched':<26}{'match'}")
for i in range(len(prompts)):
    ok = "YES" if single[i] == batched[i] else "NO  <-- DIVERGED"
    print(f"{i:<10}{str(single[i]):<26}{str(batched[i]):<26}{ok}")

print("\nOn a GPU the batched version is much faster: the 1.5B weights are read")
print("once per forward, so 8 requests share one weight read instead of eight.")


# ----------------------------------------------------------------------
# 5. Does chunking the prefill change the answer?
# ----------------------------------------------------------------------
section("5. Does chunking the prefill change the answer?")
p = [5, 9, 17, 23, 31, 42, 7, 11, 3, 19, 27, 33]

with torch.no_grad():
    one_shot = model(input_ids=torch.tensor([p]), use_cache=False).logits[0, -1]

past = None
for start in range(0, len(p), 4):
    with torch.no_grad():
        o = model(input_ids=torch.tensor([p[start:start + 4]]),
                  past_key_values=past, use_cache=True)
    past = o.past_key_values
chunked = o.logits[0, -1]

diff = (one_shot - chunked).abs().max().item()
print(f"max |logit difference| between one-shot and chunked prefill: {diff:.3e}")
print(f"argmax one-shot: {int(one_shot.argmax())}    argmax chunked: {int(chunked.argmax())}")
print("\nThe numbers are NOT bit-identical -- floating point adds in a different")
print("order. Here the argmax happened to agree. On a near-tie it would not.")
print("That is the correctness risk you must measure on the real model.")


# ----------------------------------------------------------------------
# 6. What changes at 1.5B scale
# ----------------------------------------------------------------------
section("6. What changes at 1.5B scale")
print("""\
  this demo            the real target
  ------------------   ------------------------------------------
  2 layers             28 layers
  64 hidden            1536 hidden
  128 vocab            151,936 vocab
  ~0.1M params         ~1.54B params (~3.1 GB in FP16)
  CPU, milliseconds    T4 GPU, ~10-15 ms per forward

  Same mechanics. Same prefill -> cache -> decode loop.
  Same greedy argmax. Only the numbers get bigger.""")
