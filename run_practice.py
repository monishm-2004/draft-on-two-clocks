"""Practice experiment runner for Drafts on Two Clocks.

Runs the public Burst and Streaming Pressure workloads on the target model for
the ``baseline``, ``optimized``, and ``ablation`` variants, three trials each,
and writes ``results/practice.json`` in the schema required by the participant
brief.

On a Colab T4 (after ``benchmark/setup_t4.py`` and ``prepare_inputs.py``)::

    python run_practice.py --inputs public-inputs.json --out results/practice.json

Local smoke test on the tiny model (CPU, no download)::

    python run_practice.py --tiny --inputs public-inputs.json --out /tmp/practice.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import transformers

from engine import make_engine
from harness import SimpleContext
from oracle import run_oracle_all

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
VARIANTS = ("baseline", "optimized", "ablation")
WORKLOADS = ("burst", "pressure")

WARMUP_REQUESTS = [
    {"request_id": "warmup0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
    {"request_id": "warmup1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
]


# ---------------------------------------------------------------------------
# Real-clock driver
# ---------------------------------------------------------------------------
def _engine_request(request, arrival_ms):
    """Return the four-field request dict the engine contract expects."""
    return {
        "request_id": request["request_id"],
        "arrival_ms": arrival_ms,
        "prompt_ids": request["prompt_ids"],
        "output_tokens": request["output_tokens"],
    }


def run_replay(engine, requests, mode: str = "burst"):
    """Drive ``engine`` on a real monotonic clock.

    Returns ``(tokens, commits, scheduled)`` keyed by request ID.  ``commits``
    and ``scheduled`` are elapsed milliseconds from the start of the replay.
    """
    tokens = {r["request_id"]: [] for r in requests}
    commits = {r["request_id"]: [] for r in requests}
    scheduled: dict[str, float] = {}
    start = time.perf_counter()

    def now_ms() -> float:
        return (time.perf_counter() - start) * 1000.0

    def finished(request) -> bool:
        return len(tokens[request["request_id"]]) >= request["output_tokens"]

    if mode == "burst":
        ordered = sorted(
            enumerate(requests), key=lambda pair: (pair[1]["arrival_ms"], pair[0])
        )
        pending = [(float(r["arrival_ms"]), r) for _, r in ordered]
        for r in requests:
            scheduled[r["request_id"]] = float(r["arrival_ms"])
        delivered = []

        def emit(request_id, token_id):
            tokens[request_id].append(int(token_id))
            commits[request_id].append(now_ms())

        while not all(finished(r) for r in requests):
            now = now_ms()
            due = [r for t, r in pending if t <= now]
            pending = [(t, r) for t, r in pending if t > now]
            delivered.extend(due)
            if not due and not any(not finished(r) for r in delivered):
                if not pending:
                    break
                wait_ms = pending[0][0] - now
                if wait_ms > 0:
                    time.sleep(wait_ms / 1000.0)
                continue
            engine.step(
                [_engine_request(r, scheduled[r["request_id"]]) for r in due], emit
            )
        return tokens, commits, scheduled

    # Streaming Pressure: steady streams arrive at zero; the delayed requests
    # are held back until the first steady stream commits its fourth token.
    steady = [r for r in requests if r.get("steady")]
    delayed = [r for r in requests if not r.get("steady")]
    steady_ids = {r["request_id"] for r in steady}
    pending = [(0.0, r) for r in steady]
    for r in steady:
        scheduled[r["request_id"]] = 0.0
    delivered = []
    trigger_time = None

    def emit(request_id, token_id):
        nonlocal trigger_time
        t = now_ms()
        tokens[request_id].append(int(token_id))
        commits[request_id].append(t)
        if trigger_time is None and request_id in steady_ids and len(tokens[request_id]) == 4:
            trigger_time = t
            for r in delayed:
                absolute = trigger_time + float(r["arrival_ms"])
                scheduled[r["request_id"]] = absolute
                pending.append((absolute, r))
            pending.sort(key=lambda pair: pair[0])

    while not all(finished(r) for r in requests):
        now = now_ms()
        due = [r for t, r in pending if t <= now]
        pending = [(t, r) for t, r in pending if t > now]
        delivered.extend(due)
        if not due and not any(not finished(r) for r in delivered):
            if not pending:
                break
            wait_ms = pending[0][0] - now
            if wait_ms > 0:
                time.sleep(wait_ms / 1000.0)
            continue
        engine.step(
            [_engine_request(r, scheduled[r["request_id"]]) for r in due], emit
        )
    return tokens, commits, scheduled


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def nearest_rank_p95(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = math.ceil(0.95 * len(ordered)) - 1
    return ordered[index]


def compute_metrics(workload, requests, tokens, commits, scheduled, oracle):
    exact = sum(
        1 for r in requests if tokens[r["request_id"]] == oracle[r["request_id"]]
    )
    ttfts = [
        commits[r["request_id"]][0] - scheduled[r["request_id"]] for r in requests
    ]
    makespan = (
        max(commits[r["request_id"]][-1] for r in requests)
        - min(scheduled[r["request_id"]] for r in requests)
    )
    metrics = {
        "exact_fraction": exact / len(requests),
        "p95_ttft_ms": nearest_rank_p95(ttfts),
        "makespan_ms": makespan,
    }
    if workload == "pressure":
        steady = [r for r in requests if r.get("steady")]
        worst_gaps = []
        for r in steady:
            c = commits[r["request_id"]]
            gaps = [c[i + 1] - c[i] for i in range(len(c) - 1)]
            worst_gaps.append(max(gaps) if gaps else 0.0)
        metrics["p95_worst_gap_ms"] = nearest_rank_p95(worst_gaps)
    return metrics


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def build_tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    return Qwen2ForCausalLM(config).eval()


def load_target(model_name, revision, device, dtype):
    from transformers import AutoModelForCausalLM

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, dtype=dtype
        )
    except TypeError:  # older transformers uses torch_dtype
        model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, torch_dtype=dtype
        )
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--out", type=Path, default=Path("results/practice.json"))
    parser.add_argument("--model", default=TARGET)
    parser.add_argument("--revision", default=TARGET_REVISION)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()

    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))

    if args.tiny:
        model = build_tiny_model()
        device = "cpu"
        for workload in WORKLOADS:
            for request in inputs[workload]:
                request["prompt_ids"] = [
                    int(token) % 128 for token in request["prompt_ids"]
                ]
        gpu_name = "cpu"
    else:
        device = args.device
        dtype = getattr(torch, args.dtype)
        model = load_target(args.model, args.revision, device, dtype)
        gpu_name = (
            torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
        )

    eos_id = model.config.eos_token_id
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0]
    context = SimpleContext(
        target=model, device=device, eos_id=int(eos_id or 0), max_active=8
    )

    results = {
        "environment": {
            "gpu": gpu_name,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": args.revision,
        },
        "workloads": {},
    }
    summary = {"environment": results["environment"], "workloads": {}}

    for workload in WORKLOADS:
        requests = inputs[workload]
        print(f"[{workload}] computing oracle ...", flush=True)
        oracle = run_oracle_all(model, requests, device=device)
        results["workloads"][workload] = {}
        summary["workloads"][workload] = {}

        for variant in VARIANTS:
            print(f"[{workload}/{variant}] warmup ...", flush=True)
            warmup_engine = make_engine(context, variant)
            run_replay(
                warmup_engine,
                [dict(r) for r in WARMUP_REQUESTS],
                mode="burst",
            )

            trials = []
            variant_metrics = []
            for trial_index in range(args.trials):
                if device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                engine = make_engine(context, variant)
                tokens, commits, scheduled = run_replay(
                    engine, requests, mode=workload
                )
                peak = (
                    torch.cuda.max_memory_allocated() / 2**20
                    if device.startswith("cuda")
                    else 0.0
                )

                trial_record = {"peak_allocated_mib": peak}
                for request in requests:
                    rid = request["request_id"]
                    trial_record[rid] = {
                        "token_ids": tokens[rid],
                        "scheduled_arrival_ms": scheduled[rid],
                        "commit_ms": commits[rid],
                    }
                trials.append(trial_record)

                metrics = compute_metrics(
                    workload, requests, tokens, commits, scheduled, oracle
                )
                variant_metrics.append(metrics)
                gap = (
                    f"p95_gap={metrics['p95_worst_gap_ms']:.1f}ms "
                    if workload == "pressure"
                    else ""
                )
                print(
                    f"[{workload}/{variant}] trial {trial_index + 1}: "
                    f"exact={metrics['exact_fraction']:.3f} "
                    f"p95_ttft={metrics['p95_ttft_ms']:.1f}ms "
                    f"makespan={metrics['makespan_ms']:.1f}ms "
                    f"{gap}peak={peak:.1f}MiB",
                    flush=True,
                )

            results["workloads"][workload][variant] = {"trials": trials}
            summary["workloads"][workload][variant] = variant_metrics

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    summary_path = args.out.with_name(args.out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
