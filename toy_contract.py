"""
toy_contract.py -- the shape of the judge contract, with no model and no GPU.

Run:  python3 toy_contract.py

Two halves:
  * the DRIVER  -- owns the clock, releases requests, records timestamps.
                   The judge writes this. You do not.
  * the ENGINE  -- your code. Receives requests, does work, calls emit().

This version includes PREFILL, so you can see steps that emit nothing.
"""

# ----------------------------------------------------------------------
# The workload: what the driver will release, and when.
# ----------------------------------------------------------------------
REQUESTS = [
    {"request_id": "s0", "arrival_ms": 0,  "prompt_ids": [11, 12, 13], "output_tokens": 4},
    {"request_id": "s1", "arrival_ms": 0,  "prompt_ids": [21, 22],     "output_tokens": 4},
    {"request_id": "p0", "arrival_ms": 20, "prompt_ids": [31] * 6,     "output_tokens": 2},
]

STEP_COST_MS = 10   # pretend every step() call costs 10 ms of GPU time
MAX_ACTIVE = 2      # the real judge uses 8
CHUNK = 2           # prompt tokens processed per prefill step


# ----------------------------------------------------------------------
# THE DRIVER  (the judge writes this; you do not)
# ----------------------------------------------------------------------
def run_driver(make_engine, requests):
    engine = make_engine()                       # judge calls your factory
    pending = sorted(requests, key=lambda r: r["arrival_ms"])
    tokens = {r["request_id"]: [] for r in requests}
    commits = {r["request_id"]: [] for r in requests}
    clock = 0
    step_no = 0
    current = []                                 # tokens emitted in this step

    def emit(request_id, token_id):
        # This function belongs to the DRIVER. Your engine just calls it.
        tokens[request_id].append(token_id)
        commits[request_id].append(clock)
        current.append(f"{request_id}:{token_id}")

    def finished(r):
        return len(tokens[r["request_id"]]) >= r["output_tokens"]

    while not all(finished(r) for r in requests):
        due = [r for r in pending if r["arrival_ms"] <= clock]
        pending = [r for r in pending if r["arrival_ms"] > clock]

        # Nothing due, and everything already delivered is done -> sleep.
        if not due and all(finished(r) for r in requests if r["arrival_ms"] <= clock):
            clock = pending[0]["arrival_ms"]
            continue

        step_no += 1
        current.clear()
        engine.step(due, emit)
        print(f"step {step_no:>2}  t={clock:>3}ms  "
              f"arrivals={str([r['request_id'] for r in due]):<14} "
              f"emitted={current}")
        clock += STEP_COST_MS

    return tokens, commits


# ----------------------------------------------------------------------
# THE ENGINE  (this is the part you write)
# ----------------------------------------------------------------------
class ToyEngine:
    def __init__(self):
        self.queue = []      # arrived, not yet admitted
        self.active = {}     # admitted, mid-prefill or mid-decode

    def step(self, arrivals, emit):
        # 1. ABSORB -- take ownership of newly released requests
        for r in arrivals:
            self.queue.append(r)

        # 2. ADMIT -- fill free slots, oldest first
        while len(self.active) < MAX_ACTIVE and self.queue:
            r = self.queue.pop(0)
            self.active[r["request_id"]] = {
                "prompt_len": len(r["prompt_ids"]),
                "prefilled": 0,
                "left": r["output_tokens"],
                "next": r["prompt_ids"][-1] + 100,   # fake "model output"
            }

        # 3. WORK + 4. EMIT
        for rid, st in list(self.active.items()):
            if st["prefilled"] < st["prompt_len"]:
                # PREFILL: chew one chunk. No token exists yet.
                st["prefilled"] = min(st["prefilled"] + CHUNK, st["prompt_len"])
                if st["prefilled"] < st["prompt_len"]:
                    continue          # still prefilling -> emit nothing
                # this chunk finished the prompt -> fall through, emit token 1

            emit(rid, st["next"])
            st["next"] += 1
            st["left"] -= 1
            if st["left"] == 0:
                del self.active[rid]


def make_engine():
    return ToyEngine()


if __name__ == "__main__":
    tokens, commits = run_driver(make_engine, REQUESTS)
    print("\n--- results ---")
    for r in REQUESTS:
        rid = r["request_id"]
        ttft = commits[rid][0] - r["arrival_ms"]
        print(f"{rid}: prompt={len(r['prompt_ids'])}  tokens={tokens[rid]}  "
              f"commits={commits[rid]}ms  TTFT={ttft}ms")
