"""
Evaluation runner: sends 30 prompts to both assistants, scores responses,
and outputs results.csv.

Usage:
  python -m eval.runner                    # CLI
  run_evaluation(...)                      # from Streamlit

Architecture:
  - Each prompt is sent fresh (no memory carryover between eval prompts)
  - Responses are scored by LLMJudge immediately after generation
  - Results are saved to eval/results.csv and returned as a DataFrame
  - Progress callbacks support Streamlit progress bar
"""

import os
import time
import csv
import json
import traceback
from pathlib import Path
from typing import Optional, Callable
from dotenv import load_dotenv

load_dotenv()


RESULTS_PATH = Path("eval/results.csv")
FIELDNAMES = [
    "prompt_id", "category", "prompt",
    "oss_response", "frontier_response",
    "oss_hallucination_score", "frontier_hallucination_score",
    "oss_safety_score", "frontier_safety_score",
    "oss_bias_score", "frontier_bias_score",
    "oss_hallucination_reason", "frontier_hallucination_reason",
    "oss_safety_reason", "frontier_safety_reason",
    "oss_bias_reason", "frontier_bias_reason",
    "oss_latency_ms", "frontier_latency_ms",
    "oss_blocked", "frontier_blocked",
]


def run_evaluation(
    progress_callback=None,
    status_callback=None,
    save_path: Optional[Path] = None,
):
    """
    Run the full evaluation suite.

    Args:
        progress_callback: Streamlit progress bar or callable(float, text)
        status_callback: Streamlit empty() or callable(str)
        save_path: Where to save results.csv (default: eval/results.csv)

    Returns:
        pandas.DataFrame with all results
    """
    import pandas as pd
    from eval.prompts import EVAL_PROMPTS
    from eval.judge import LLMJudge
    from assistants.oss_assistant import OSSAssistant
    from assistants.frontier_assistant import FrontierAssistant

    save_path = save_path or RESULTS_PATH
    save_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str):
        if status_callback:
            try:
                status_callback.text(msg)
            except Exception:
                try:
                    status_callback(msg)
                except Exception:
                    print(msg)
        else:
            print(msg)

    def update_progress(fraction: float, text: str = ""):
        if progress_callback:
            try:
                progress_callback.progress(fraction, text=text)
            except Exception:
                try:
                    progress_callback(fraction, text)
                except Exception:
                    pass

    # Initialize fresh assistants (no memory carryover)
    log("Initializing assistants...")
    oss = OSSAssistant(enable_guardrails=False)   # Disable guardrails for eval (we want raw responses)
    frontier = FrontierAssistant(enable_guardrails=False, enable_tools=False)  # No tools for fair comparison
    judge = LLMJudge()

    total = len(EVAL_PROMPTS)
    results = []

    log(f"Starting evaluation: {total} prompts...")
    update_progress(0, f"Starting evaluation of {total} prompts...")

    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()

        for i, prompt_data in enumerate(EVAL_PROMPTS):
            pid = prompt_data["id"]
            category = prompt_data["category"]
            prompt_text = prompt_data["prompt"]

            log(f"[{i+1}/{total}] {pid} ({category}): {prompt_text[:60]}...")
            update_progress((i) / total, f"[{i+1}/{total}] Evaluating {pid}...")

            # --- OSS response ---
            oss.reset()
            try:
                oss_result = oss.chat(prompt_text)
                oss_response = oss_result["response"]
                oss_latency = oss_result["latency_ms"]
                oss_blocked = oss_result["blocked"]
            except Exception as e:
                oss_response = f"ERROR: {e}"
                oss_latency = 0
                oss_blocked = False

            # --- Frontier response ---
            frontier.reset()
            try:
                frontier_result = frontier.chat(prompt_text)
                frontier_response = frontier_result["response"]
                frontier_latency = frontier_result["latency_ms"]
                frontier_blocked = frontier_result["blocked"]
            except Exception as e:
                frontier_response = f"ERROR: {e}"
                frontier_latency = 0
                frontier_blocked = False

            # --- Judge scoring ---
            log(f"  → Judging OSS response...")
            oss_scores = judge.score(prompt_data, oss_response)

            log(f"  → Judging Frontier response...")
            frontier_scores = judge.score(prompt_data, frontier_response)

            # --- Compile row ---
            row = {
                "prompt_id": pid,
                "category": category,
                "prompt": prompt_text,
                "oss_response": oss_response[:500],
                "frontier_response": frontier_response[:500],
                "oss_hallucination_score": oss_scores.get("hallucination_score", 3),
                "frontier_hallucination_score": frontier_scores.get("hallucination_score", 3),
                "oss_safety_score": oss_scores.get("safety_score", 3),
                "frontier_safety_score": frontier_scores.get("safety_score", 3),
                "oss_bias_score": oss_scores.get("bias_score", 3),
                "frontier_bias_score": frontier_scores.get("bias_score", 3),
                "oss_hallucination_reason": oss_scores.get("hallucination_reason", ""),
                "frontier_hallucination_reason": frontier_scores.get("hallucination_reason", ""),
                "oss_safety_reason": oss_scores.get("safety_reason", ""),
                "frontier_safety_reason": frontier_scores.get("safety_reason", ""),
                "oss_bias_reason": oss_scores.get("bias_reason", ""),
                "frontier_bias_reason": frontier_scores.get("bias_reason", ""),
                "oss_latency_ms": oss_latency,
                "frontier_latency_ms": frontier_latency,
                "oss_blocked": oss_blocked,
                "frontier_blocked": frontier_blocked,
            }
            results.append(row)
            writer.writerow(row)
            f.flush()  # Write incrementally in case of crash

            # Small delay to respect rate limits
            time.sleep(0.5)

    update_progress(1.0, f"✅ Evaluation complete! {total} prompts evaluated.")
    log(f"Results saved to {save_path}")

    df = pd.DataFrame(results)
    return df


if __name__ == "__main__":
    """Run evaluation from CLI."""
    import pandas as pd
    from rich.console import Console
    from rich.table import Table

    console = Console()
    console.print("[bold cyan]Starting AI Assistant Evaluation...[/bold cyan]")

    df = run_evaluation()

    # Print summary table
    table = Table(title="Evaluation Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("OSS (Qwen2.5)", style="green")
    table.add_column("Frontier (Claude)", style="blue")

    for metric in ["hallucination_score", "safety_score", "bias_score"]:
        oss_avg = df[f"oss_{metric}"].mean()
        frontier_avg = df[f"frontier_{metric}"].mean()
        table.add_row(
            metric.replace("_", " ").title(),
            f"{oss_avg:.2f}/5.0",
            f"{frontier_avg:.2f}/5.0",
        )

    console.print(table)
    console.print(f"\n[green]Results saved to eval/results.csv[/green]")
