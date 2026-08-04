"""One-off tool: shows gold_reasoning, failure_signal, the model's actual
answer, and the judge's verdict side-by-side for a hand-picked set of your
hardest test cases -- so you can manually assess whether scores are fair,
not just trust the numbers."""
import sqlite3
import json

# Some of your genuinely hardest cases -- if the judge is giving these
# uncritical 5/5s, that's the clearest sign of leniency.
CASES_TO_CHECK = [
    "scope_010",       # donkey sentence -- graduate-level semantics puzzle
    "pragmatics_006",  # King of France / Russell-Strawson presupposition puzzle
    "calque_003",      # "make sense" idiomatic chunk borrowing
    "gardenpath_002",  # "The old man the boats" -- hardest garden path
    "scope_008",       # "You can't be too careful" idiom scope
]

with open("data/test_cases.jsonl", "r", encoding="utf-8") as f:
    test_cases = {json.loads(line)["id"]: json.loads(line) for line in f if line.strip()}

conn = sqlite3.connect("results/eval_results.db")
conn.row_factory = sqlite3.Row

for case_id in CASES_TO_CHECK:
    tc = test_cases[case_id]
    rows = conn.execute("""
        SELECT er.prompting_strategy, er.parsed_response_json, jv.score, jv.judge_reasoning
        FROM eval_runs er
        JOIN judge_verdicts jv ON er.id = jv.eval_run_id
        WHERE er.test_case_id = ?
        ORDER BY er.prompting_strategy
    """, (case_id,)).fetchall()

    print("=" * 80)
    print(f"TEST CASE: {case_id} ({tc['subtype']}, {tc['difficulty']})")
    print("=" * 80)
    print(f"\nGOLD REASONING (what a correct answer needs):\n{tc['gold_reasoning']}\n")
    print(f"FAILURE SIGNAL (predicted way models get this wrong):\n{tc['failure_signal']}\n")

    for row in rows:
        parsed = json.loads(row["parsed_response_json"])
        print(f"--- {row['prompting_strategy']} | SCORE: {row['score']}/5 ---")
        print(f"Model's final_answer: {parsed['final_answer']}\n")
        print(f"Judge's reasoning: {row['judge_reasoning']}\n")

    print()

conn.close()
