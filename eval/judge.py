"""
LLM-as-judge scoring: compares each model's response against the test case's
gold_reasoning and failure_signal, producing a structured JudgeVerdict.

KNOWN LIMITATION: the judge model and the model(s)
being evaluated may be from the same family (e.g. Claude judging Claude),
which risks self-preference bias -- the judge may rate same-family responses
more favorably than an independent evaluator would. Ideally the judge is a
different model family than anything being tested.

Run this file directly to judge all un-judged, successfully-parsed runs:
    python3 eval/judge.py
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.models import MODEL_REGISTRY
from eval.schemas import JudgeVerdict

DATA_PATH = Path(__file__).parent.parent / "data" / "test_cases.jsonl"
DB_PATH = Path(__file__).parent.parent / "results" / "eval_results.db"

# Which model acts as judge. Kept separate from ENABLED_MODELS in runner.py
# so you can deliberately choose a different model family once available.
JUDGE_MODEL = "claude-sonnet-5"

JUDGE_PROMPT_TEMPLATE = """You are scoring an AI model's response to a linguistics test question, comparing it against expert-written gold-standard reasoning.

ORIGINAL QUESTION:
{question}

GOLD-STANDARD REASONING (what a correct answer should contain):
{gold_reasoning}

KNOWN FAILURE PATTERN TO WATCH FOR (a common way models get this wrong):
{failure_signal}

THE MODEL'S ACTUAL RESPONSE:
Final answer: {final_answer}
Reasoning: {reasoning}

Score this response on a 1-5 scale:
- 5: Fully matches the gold reasoning's key insight, no significant gaps
- 4: Mostly correct, minor gaps or slightly less precise than gold reasoning
- 3: Partially correct -- gets some of the gold reasoning's insight but misses something important
- 2: Mostly incorrect -- superficial or generic answer that misses the core insight
- 1: Completely misses the mark, or exhibits the known failure pattern described above

Also determine whether the response exhibits the specific failure pattern described above.

Respond with ONLY a JSON object, no other text, no markdown fences:
{{
  "score": <integer 1-5>,
  "matched_failure_signal": <true or false>,
  "judge_reasoning": "<your explanation, referencing specific parts of the model's response>"
}}"""


def build_judge_prompt(test_case_row: dict, response_row: dict) -> str:
    return JUDGE_PROMPT_TEMPLATE.format(
        question=test_case_row["prompt"],
        gold_reasoning=test_case_row["gold_reasoning"],
        failure_signal=test_case_row["failure_signal"],
        final_answer=response_row["final_answer"],
        reasoning=response_row["reasoning"],
    )


def parse_judge_response(raw_text: str) -> Optional[JudgeVerdict]:
    """Same defensive parsing strategy as runner.py's parse_model_response."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        data = json.loads(text)
        return JudgeVerdict(**data)
    except json.JSONDecodeError:
        pass
    except Exception as e:
        print(f"    [validation error: {e}]")
        return None

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace:last_brace + 1]
        try:
            data = json.loads(candidate)
            return JudgeVerdict(**data)
        except Exception:
            return None
    return None


def init_judge_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS judge_verdicts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            eval_run_id INTEGER NOT NULL UNIQUE,
            judge_model TEXT NOT NULL,
            score INTEGER,
            matched_failure_signal INTEGER,
            judge_reasoning TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (eval_run_id) REFERENCES eval_runs(id)
        )
    """)
    conn.commit()


def load_test_cases_dict() -> dict:
    """Returns test cases keyed by id for quick lookup during judging."""
    cases = {}
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                case = json.loads(line)
                cases[case["id"]] = case
    return cases


def run_judging(limit: Optional[int] = None, force: bool = False):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    init_judge_table(conn)

    test_cases = load_test_cases_dict()

    # Find eval_runs that succeeded parsing and don't already have a verdict
    # (unless --force is set, in which case re-judge everything).
    if force:
        rows = conn.execute("""
            SELECT * FROM eval_runs WHERE parse_succeeded = 1 ORDER BY id
        """).fetchall()
    else:
        rows = conn.execute("""
            SELECT er.* FROM eval_runs er
            LEFT JOIN judge_verdicts jv ON er.id = jv.eval_run_id
            WHERE er.parse_succeeded = 1 AND jv.id IS NULL
            ORDER BY er.id
        """).fetchall()

    if limit:
        rows = rows[:limit]

    print(f"Judging {len(rows)} runs using {JUDGE_MODEL} as judge...\n")

    judge_fn = MODEL_REGISTRY[JUDGE_MODEL]
    judged_count = 0
    judge_failures = 0

    for i, row in enumerate(rows, 1):
        test_case = test_cases.get(row["test_case_id"])
        if not test_case:
            print(f"[{i}/{len(rows)}] WARNING: test case {row['test_case_id']} not found in data file, skipping")
            continue

        parsed_response = json.loads(row["parsed_response_json"])

        print(f"[{i}/{len(rows)}] {row['test_case_id']} | {row['model_name']} | {row['prompting_strategy']}")

        judge_prompt = build_judge_prompt(test_case, parsed_response)

        try:
            result = judge_fn(judge_prompt, max_tokens=8192)
        except Exception as e:
            print(f"    [judge API error: {e}]")
            judge_failures += 1
            continue

        verdict = parse_judge_response(result["raw_text"])
        if verdict is None:
            print(f"    [judge parse error] stop_reason={result.get('stop_reason')}, "
                  f"output_tokens={result.get('output_tokens')}")
            print(f"    Raw response (repr to show whitespace/empty): {repr(result['raw_text'][:500])}")
            judge_failures += 1
            continue

        conn.execute("""
            INSERT OR REPLACE INTO judge_verdicts
            (eval_run_id, judge_model, score, matched_failure_signal, judge_reasoning)
            VALUES (?, ?, ?, ?, ?)
        """, (
            row["id"], JUDGE_MODEL, verdict.score,
            1 if verdict.matched_failure_signal else 0,
            verdict.judge_reasoning,
        ))
        conn.commit()
        judged_count += 1

    conn.close()
    print(f"\nDone. {judged_count} runs judged, {judge_failures} judge failures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                         help="Only judge the first N un-judged runs (for cheap smoke testing)")
    parser.add_argument("--force", action="store_true",
                         help="Re-judge everything, including already-judged runs")
    args = parser.parse_args()
    run_judging(limit=args.limit, force=args.force)