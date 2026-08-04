"""Quick inspection tool: shows judge verdicts alongside the original
question and the model's answer, so you can sanity-check the judge's
scoring against your own read of whether it's fair."""
import sqlite3
import json

conn = sqlite3.connect("results/eval_results.db")
conn.row_factory = sqlite3.Row

rows = conn.execute("""
    SELECT er.test_case_id, er.model_name, er.prompting_strategy,
           er.parsed_response_json, jv.score, jv.matched_failure_signal, jv.judge_reasoning
    FROM eval_runs er
    JOIN judge_verdicts jv ON er.id = jv.eval_run_id
    ORDER BY er.id
""").fetchall()

print(f"Total judged runs: {len(rows)}\n")
for row in rows:
    parsed = json.loads(row["parsed_response_json"])
    print(f"=== {row['test_case_id']} | {row['model_name']} | {row['prompting_strategy']} ===")
    print(f"Score: {row['score']}/5 | Matched known failure pattern: {bool(row['matched_failure_signal'])}")
    print(f"Model's answer: {parsed['final_answer'][:150]}...")
    print(f"Judge's reasoning: {row['judge_reasoning'][:250]}...")
    print()

conn.close()
