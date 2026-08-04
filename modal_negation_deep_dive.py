"""Deep dive on the modal_negation subtype -- your clearest real weak spot
identified via spot-checking. Shows every case in this subtype, all
strategies, full scores and judge reasoning, to characterize exactly
what the model struggles with here."""
import sqlite3
import json

with open("data/test_cases.jsonl", "r", encoding="utf-8") as f:
    test_cases = {json.loads(line)["id"]: json.loads(line) for line in f if line.strip()}

modal_negation_ids = [tc["id"] for tc in test_cases.values() if tc["subtype"] == "modal_negation"]
print(f"modal_negation test cases: {modal_negation_ids}\n")

conn = sqlite3.connect("results/eval_results.db")
conn.row_factory = sqlite3.Row

print("=" * 80)
print("SCORE SUMMARY FOR modal_negation SUBTYPE")
print("=" * 80)
rows = conn.execute("""
    SELECT er.test_case_id, er.prompting_strategy, jv.score
    FROM eval_runs er
    JOIN judge_verdicts jv ON er.id = jv.eval_run_id
    WHERE er.subtype = 'modal_negation'
    ORDER BY er.test_case_id, er.prompting_strategy
""").fetchall()
for row in rows:
    difficulty = test_cases[row["test_case_id"]]["difficulty"]
    print(f"  {row['test_case_id']} ({difficulty}) | {row['prompting_strategy']}: {row['score']}/5")

print("\n" + "=" * 80)
print("FULL DETAIL FOR EACH CASE")
print("=" * 80)

for case_id in modal_negation_ids:
    tc = test_cases[case_id]
    print(f"\n{'#'*80}")
    print(f"# {case_id} ({tc['difficulty']}): {tc['prompt'][:100]}...")
    print(f"{'#'*80}")
    print(f"\nGOLD REASONING:\n{tc['gold_reasoning']}\n")

    detail_rows = conn.execute("""
        SELECT er.prompting_strategy, er.parsed_response_json, jv.score, jv.judge_reasoning
        FROM eval_runs er
        JOIN judge_verdicts jv ON er.id = jv.eval_run_id
        WHERE er.test_case_id = ?
        ORDER BY er.prompting_strategy
    """, (case_id,)).fetchall()

    for row in detail_rows:
        parsed = json.loads(row["parsed_response_json"])
        print(f"--- {row['prompting_strategy']} | SCORE: {row['score']}/5 ---")
        print(f"Answer: {parsed['final_answer'][:400]}...")
        print(f"Judge: {row['judge_reasoning'][:300]}...\n")

conn.close()
