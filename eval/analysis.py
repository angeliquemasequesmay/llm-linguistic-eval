"""
Pulls judged eval results into pandas and computes the core analyses:
accuracy by category, by difficulty, by subtype, and zero-shot vs.
chain-of-thought comparison.

Run this directly for a printed summary report:
    python3 eval/analysis.py
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

DB_PATH = Path(__file__).parent.parent / "results" / "eval_results.db"


def load_judged_data() -> pd.DataFrame:
    """Loads all runs that have a judge verdict into a single DataFrame."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("""
        SELECT
            er.test_case_id, er.category, er.subtype, er.difficulty,
            er.model_name, er.prompting_strategy,
            er.latency_seconds, er.input_tokens, er.output_tokens,
            jv.score, jv.matched_failure_signal
        FROM eval_runs er
        JOIN judge_verdicts jv ON er.id = jv.eval_run_id
    """, conn)
    conn.close()
    return df


def print_summary_report(df: pd.DataFrame):
    total_possible = 162  # 81 test cases x 2 strategies, single model
    print("=" * 70)
    print("EVAL SUMMARY REPORT")
    print("=" * 70)
    print(f"\nJudged runs: {len(df)} / {total_possible} "
          f"({len(df)/total_possible*100:.1f}% coverage)")
    print(f"Known exclusion: scope_005 (chain_of_thought) -- persistent "
          f"extended-thinking token exhaustion even at 8192 tokens, "
          f"documented as a limitation rather than force-fixed.\n")

    print("-" * 70)
    print("ACCURACY BY CATEGORY (mean score out of 5)")
    print("-" * 70)
    by_category = df.groupby("category")["score"].agg(["mean", "count"]).round(2)
    by_category = by_category.sort_values("mean")
    print(by_category.to_string())

    print("\n" + "-" * 70)
    print("ACCURACY BY DIFFICULTY (mean score out of 5)")
    print("-" * 70)
    by_difficulty = df.groupby("difficulty")["score"].agg(["mean", "count"]).round(2)
    by_difficulty = by_difficulty.reindex(["easy", "medium", "hard"])
    print(by_difficulty.to_string())

    print("\n" + "-" * 70)
    print("ZERO-SHOT vs. CHAIN-OF-THOUGHT (mean score out of 5)")
    print("-" * 70)
    by_strategy = df.groupby("prompting_strategy")["score"].agg(["mean", "count"]).round(2)
    print(by_strategy.to_string())

    print("\n" + "-" * 70)
    print("ZERO-SHOT vs. CoT, BROKEN DOWN BY CATEGORY")
    print("-" * 70)
    pivot = df.pivot_table(values="score", index="category",
                            columns="prompting_strategy", aggfunc="mean").round(2)
    pivot["cot_advantage"] = (pivot["chain_of_thought"] - pivot["zero_shot"]).round(2)
    pivot = pivot.sort_values("cot_advantage", ascending=False)
    print(pivot.to_string())

    print("\n" + "-" * 70)
    print("LOWEST-SCORING SUBTYPES (worst 8 -- your most interesting failures)")
    print("-" * 70)
    by_subtype = df.groupby(["category", "subtype"])["score"].agg(["mean", "count"]).round(2)
    by_subtype = by_subtype.sort_values("mean").head(8)
    print(by_subtype.to_string())

    print("\n" + "-" * 70)
    print("HOW OFTEN THE PREDICTED FAILURE PATTERN ACTUALLY OCCURRED")
    print("-" * 70)
    failure_rate = df["matched_failure_signal"].mean() * 100
    print(f"Across all judged runs, the model exhibited the specific "
          f"predicted failure_signal in {failure_rate:.1f}% of cases.")
    print("(This tells you how often your test design correctly anticipated")
    print("*how* the model would fail, not just whether it failed.)")

    print("\n" + "-" * 70)
    print("LATENCY & COST PROXY")
    print("-" * 70)
    latency_by_strategy = df.groupby("prompting_strategy").agg(
        avg_latency_sec=("latency_seconds", "mean"),
        avg_output_tokens=("output_tokens", "mean"),
    ).round(2)
    print(latency_by_strategy.to_string())


if __name__ == "__main__":
    df = load_judged_data()
    if df.empty:
        print("No judged data found. Run eval/judge.py first.")
    else:
        print_summary_report(df)