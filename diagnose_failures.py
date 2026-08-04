"""One-off diagnostic: print raw responses for any run that failed to parse,
so we can see exactly what the model actually returned."""
import sqlite3

conn = sqlite3.connect("results/eval_results.db")
conn.row_factory = sqlite3.Row

rows = conn.execute("""
    SELECT test_case_id, prompting_strategy, raw_response
    FROM eval_runs
    WHERE parse_succeeded = 0
    ORDER BY test_case_id
""").fetchall()

print(f"Found {len(rows)} failed runs.\n")
for row in rows:
    print(f"=== {row['test_case_id']} | {row['prompting_strategy']} ===")
    print(row['raw_response'])
    print("\n" + "="*70 + "\n")

conn.close()
