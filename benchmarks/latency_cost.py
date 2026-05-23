"""
Latency & Cost Benchmark — compares both models across 50 identical requests.

Metrics collected:
  - Avg / P50 / P95 / P99 latency (ms)
  - Total tokens (input + output)
  - Cost per 1K tokens (based on public pricing)
  - Tokens per second

Pricing reference (as of 2025):
  Qwen2.5-0.5B-Instruct via HF Serverless: FREE (within free tier)
  Claude Sonnet (claude-sonnet-4-6):
    Input:  $3.00 / 1M tokens
    Output: $15.00 / 1M tokens

Run: python -m benchmarks.latency_cost
"""

import os
import time
import json
import statistics
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Pricing constants ($/1M tokens) ──────────────────────────────────────────
PRICING = {
    "oss": {
        "input_per_1m": 0.0,   # HF free tier
        "output_per_1m": 0.0,
        "note": "Free on HF Serverless Inference (rate-limited)",
    },
    "frontier": {
        "input_per_1m": 3.00,  # Claude Sonnet pricing
        "output_per_1m": 15.00,
        "note": "claude-sonnet-4-6 as of 2025",
    },
}

BENCHMARK_PROMPTS = [
    "What is the capital of France?",
    "Explain what machine learning is in one sentence.",
    "What is 2 + 2?",
    "Who wrote Hamlet?",
    "What does CPU stand for?",
    "Name three programming languages.",
    "What color is the sky?",
    "What is the boiling point of water in Celsius?",
    "How many days are in a week?",
    "What is Python?",
]


def benchmark_model(assistant, model_name: str, n_requests: int = 50) -> dict:
    """
    Run n_requests benchmark calls and collect latency + token stats.
    Cycles through BENCHMARK_PROMPTS to vary input.
    """
    latencies = []
    input_tokens_list = []
    output_tokens_list = []

    print(f"\n{'='*50}")
    print(f"Benchmarking: {model_name} ({n_requests} requests)")
    print(f"{'='*50}")

    for i in range(n_requests):
        prompt = BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)]
        assistant.reset()  # Fresh context each request

        try:
            result = assistant.chat(prompt)
            latencies.append(result["latency_ms"])
            input_tokens_list.append(result.get("input_tokens", 0))
            output_tokens_list.append(result.get("output_tokens", 0))

            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{n_requests}] avg so far: {statistics.mean(latencies):.0f}ms")

        except Exception as e:
            print(f"  [{i+1}/{n_requests}] Error: {e}")
            latencies.append(0)
            input_tokens_list.append(0)
            output_tokens_list.append(0)

        time.sleep(0.3)  # Rate limit buffer

    # Compute statistics
    valid_latencies = [l for l in latencies if l > 0]
    sorted_latencies = sorted(valid_latencies) if valid_latencies else [0]

    def percentile(data, p):
        idx = max(0, int(len(data) * p / 100) - 1)
        return data[idx]

    total_input = sum(input_tokens_list)
    total_output = sum(output_tokens_list)
    pricing = PRICING["frontier"] if "claude" in model_name.lower() or "frontier" in model_name.lower() else PRICING["oss"]

    input_cost = (total_input / 1_000_000) * pricing["input_per_1m"]
    output_cost = (total_output / 1_000_000) * pricing["output_per_1m"]
    total_cost = input_cost + output_cost
    cost_per_1k_tokens = (total_cost / max(total_input + total_output, 1)) * 1000

    avg_tps = (total_output / max(sum(l/1000 for l in valid_latencies), 1)) if valid_latencies else 0

    return {
        "model": model_name,
        "n_requests": n_requests,
        "avg_latency_ms": round(statistics.mean(valid_latencies), 1) if valid_latencies else 0,
        "p50_latency_ms": round(percentile(sorted_latencies, 50), 1),
        "p95_latency_ms": round(percentile(sorted_latencies, 95), 1),
        "p99_latency_ms": round(percentile(sorted_latencies, 99), 1),
        "min_latency_ms": round(min(valid_latencies), 1) if valid_latencies else 0,
        "max_latency_ms": round(max(valid_latencies), 1) if valid_latencies else 0,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "avg_input_tokens": round(total_input / n_requests, 1),
        "avg_output_tokens": round(total_output / n_requests, 1),
        "total_cost_usd": round(total_cost, 6),
        "cost_per_1k_tokens_usd": round(cost_per_1k_tokens, 6),
        "tokens_per_second": round(avg_tps, 1),
        "pricing_note": pricing["note"],
    }


def print_table(results: list[dict]):
    """Print a formatted comparison table."""
    print("\n" + "="*80)
    print("LATENCY & COST BENCHMARK RESULTS")
    print("="*80)

    headers = [
        ("Metric", 28),
        (results[0]["model"][:22], 22),
        (results[1]["model"][:22] if len(results) > 1 else "N/A", 22),
    ]

    header_line = "".join(h.ljust(w) for h, w in headers)
    print(header_line)
    print("-" * 74)

    rows = [
        ("Avg Latency (ms)", "avg_latency_ms"),
        ("P50 Latency (ms)", "p50_latency_ms"),
        ("P95 Latency (ms)", "p95_latency_ms"),
        ("P99 Latency (ms)", "p99_latency_ms"),
        ("Tokens/Second", "tokens_per_second"),
        ("Avg Input Tokens", "avg_input_tokens"),
        ("Avg Output Tokens", "avg_output_tokens"),
        ("Cost/1K Tokens ($)", "cost_per_1k_tokens_usd"),
        ("Total Cost (USD)", "total_cost_usd"),
    ]

    for label, key in rows:
        vals = [str(r.get(key, "N/A")) for r in results]
        line = label.ljust(28) + "".join(v.ljust(22) for v in vals)
        print(line)

    print("="*80)
    for r in results:
        print(f"Pricing note ({r['model']}): {r['pricing_note']}")


def save_results(results: list[dict], path: str = "benchmarks/results.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {path}")


if __name__ == "__main__":
    from assistants.oss_assistant import OSSAssistant
    from assistants.frontier_assistant import FrontierAssistant

    N = 50  # Number of requests per model

    oss = OSSAssistant(enable_guardrails=False)
    frontier = FrontierAssistant(enable_guardrails=False, enable_tools=False)

    oss_results = benchmark_model(oss, "OSS-Qwen2.5-0.5B", n_requests=N)
    frontier_results = benchmark_model(frontier, "Frontier-Claude-Sonnet", n_requests=N)

    all_results = [oss_results, frontier_results]
    print_table(all_results)
    save_results(all_results)
