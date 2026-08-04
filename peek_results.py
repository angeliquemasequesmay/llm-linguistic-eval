"""Quick script to inspect what's actually in the results DB.
Not part of the eval pipeline -- just a debugging/sanity-check tool."""
import sqlite3
import json

conn = sqlite3.connect("results/eval_results.db")
conn.row_factory = sqlite3.Row

rows = conn.execute("SELECT * FROM eval_runs ORDER BY id").fetchall()
print(f"Total rows in database: {len(rows)}\n")

for row in rows:
    print(f"=== {row['test_case_id']} | {row['model_name']} | {row['prompting_strategy']} ===")
    print(f"Latency: {row['latency_seconds']:.2f}s | Tokens: {row['input_tokens']} in / {row['output_tokens']} out")
    if row['parsed_response_json']:
        parsed = json.loads(row['parsed_response_json'])
        print(f"Identified phenomenon: {parsed['identified_ambiguity_or_phenomenon']}")
        print(f"Confidence: {parsed['confidence']}")
        print(f"Final answer: {parsed['final_answer'][:200]}...")
    print()

conn.close()
