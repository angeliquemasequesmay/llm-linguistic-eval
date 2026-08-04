"""
The main eval loop: loads test cases, sends each one to each enabled model
under each prompting strategy, validates/parses the response, and stores
everything in SQLite.

Run this file directly to execute a full eval pass:
    python3 eval/runner.py

"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Optional, List

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.models import MODEL_REGISTRY
from eval.schemas import TestCase, ModelResponse

# --- Config ---------------------------------------------------------------

# Edit this list as you get more providers working. Keys must match
# MODEL_REGISTRY in models.py exactly.
ENABLED_MODELS = [
    "claude-sonnet-5",
    # "gpt-5.6-sol",       # uncomment once OpenAI billing is sorted
    # "gpt-5.6-terra",     # uncomment for a cheaper second comparison point
]

PROMPTING_STRATEGIES = ["zero_shot", "chain_of_thought"]

DATA_PATH = Path(__file__).parent.parent / "data" / "test_cases.jsonl"
DB_PATH = Path(__file__).parent.parent / "results" / "eval_results.db"

# --- Prompt construction ---------------------------------------------------

RESPONSE_SCHEMA_INSTRUCTIONS = """
Your ENTIRE response must be a single valid JSON object and nothing else --
no markdown headers, no bullet points, no text before or after the JSON,
no code fences. Do all of your thinking inside the "reasoning" field of the
JSON itself; do not think out loud in markdown before producing the JSON.

Respond with a JSON object matching exactly this schema:

{
  "identified_ambiguity_or_phenomenon": <true or false>,
  "interpretations": [<list of distinct readings/interpretations you considered, as strings>],
  "final_answer": "<your main answer, in your own words>",
  "confidence": "<low, medium, or high>",
  "reasoning": "<your step-by-step explanation for how you arrived at this answer, kept as concise as the complexity of the case genuinely requires>"
}
""".strip()


def build_prompt(test_case: TestCase, strategy: str) -> str:
    """Wraps a test case's prompt with schema instructions and, for
    chain_of_thought, an explicit instruction to reason step by step
    -- but still entirely within the JSON's reasoning field, not as
    separate markdown output."""
    cot_instruction = (
        "\n\nThink through this step by step, but write that step-by-step "
        "reasoning inside the JSON's 'reasoning' field -- do not produce any "
        "markdown or text outside the JSON object."
        if strategy == "chain_of_thought"
        else ""
    )
    return f"{test_case.prompt}{cot_instruction}\n\n{RESPONSE_SCHEMA_INSTRUCTIONS}"


def parse_model_response(raw_text: str) -> Optional[ModelResponse]:
    """Attempts to extract and validate JSON from a raw model response.
    Models sometimes wrap JSON in markdown fences or add a sentence of
    preamble before the JSON despite instructions not to -- handle both
    defensively before giving up."""
    text = raw_text.strip()

    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        data = json.loads(text)
        return ModelResponse(**data)
    except json.JSONDecodeError:
        pass
    except Exception as e:
        print(f"    [validation error: {e}]")
        return None

    # Fallback: model may have added preamble/trailing text around the JSON.
    # Extract the substring between the first '{' and the last '}' and retry.
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace:last_brace + 1]
        try:
            data = json.loads(candidate)
            return ModelResponse(**data)
        except Exception as e:
            print(f"    [parse error after brace extraction: {e}]")
            return None

    print(f"    [parse error: no valid JSON object found]")
    return None


# --- Storage ----------------------------------------------------------------

def init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS eval_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            test_case_id TEXT NOT NULL,
            category TEXT NOT NULL,
            subtype TEXT NOT NULL,
            difficulty TEXT NOT NULL,
            model_name TEXT NOT NULL,
            prompting_strategy TEXT NOT NULL,
            raw_response TEXT,
            parsed_response_json TEXT,
            parse_succeeded INTEGER,
            latency_seconds REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(test_case_id, model_name, prompting_strategy)
        )
    """)
    conn.commit()
    return conn


def save_run(conn, test_case: TestCase, model_name: str, strategy: str, result: dict, parsed: Optional[ModelResponse]):
    conn.execute("""
        INSERT OR REPLACE INTO eval_runs
        (test_case_id, category, subtype, difficulty, model_name, prompting_strategy,
         raw_response, parsed_response_json, parse_succeeded,
         latency_seconds, input_tokens, output_tokens)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        test_case.id, test_case.category, test_case.subtype, test_case.difficulty,
        model_name, strategy,
        result["raw_text"],
        parsed.model_dump_json() if parsed else None,
        1 if parsed else 0,
        result["latency_seconds"], result["input_tokens"], result["output_tokens"],
    ))
    conn.commit()


def already_completed(conn, test_case_id: str, model_name: str, strategy: str) -> bool:
    """Checks if this exact combination already has a stored run with a
    successfully parsed response. Runs that failed to parse are NOT counted
    as completed, so they'll be retried automatically -- only genuine
    successes are skipped."""
    row = conn.execute("""
        SELECT parse_succeeded FROM eval_runs
        WHERE test_case_id = ? AND model_name = ? AND prompting_strategy = ?
    """, (test_case_id, model_name, strategy)).fetchone()
    return row is not None and row[0] == 1


def count_completed_runs(conn) -> int:
    """How many successfully-parsed runs already exist in the database."""
    row = conn.execute("SELECT COUNT(*) FROM eval_runs WHERE parse_succeeded = 1").fetchone()
    return row[0] if row else 0


def prompt_resume_or_redo(existing_count: int) -> bool:
    """Interactively asks the user whether to skip already-completed runs
    (resume) or wipe them and redo everything from scratch. Returns True
    if the user wants to force a full redo, False to resume/skip."""
    print(f"Found {existing_count} previously completed runs in the database.\n")
    while True:
        choice = input(
            "Do you want to (s)kip already-completed runs and only run what's "
            "missing, or (r)edo everything from scratch? [s/r]: "
        ).strip().lower()
        if choice in ("s", "skip"):
            return False
        elif choice in ("r", "redo"):
            confirm = input(
                "This will re-run and overwrite ALL existing results, including "
                "successful ones, and will cost real API usage. Are you sure? [y/N]: "
            ).strip().lower()
            if confirm in ("y", "yes"):
                return True
            else:
                print("Cancelled redo -- defaulting to skip/resume instead.\n")
                return False
        else:
            print("Please type 's' for skip or 'r' for redo.\n")


# --- Main loop ---------------------------------------------------------------

def load_test_cases(limit: Optional[int] = None) -> List[TestCase]:
    cases = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(TestCase(**json.loads(line)))
    if limit:
        cases = cases[:limit]
    return cases


def run_eval(limit: Optional[int] = None, force: bool = False, interactive: bool = True):
    test_cases = load_test_cases(limit=limit)
    conn = init_db()

    total_runs = len(test_cases) * len(ENABLED_MODELS) * len(PROMPTING_STRATEGIES)

    # If there's existing data and the caller hasn't already decided via
    # --force or --skip, ask interactively rather than silently guessing.
    if interactive and not force:
        existing_count = count_completed_runs(conn)
        if existing_count > 0:
            force = prompt_resume_or_redo(existing_count)
            print()

    print(f"Target: {len(test_cases)} test cases x {len(ENABLED_MODELS)} models x "
          f"{len(PROMPTING_STRATEGIES)} strategies = {total_runs} total combinations\n")

    run_count = 0
    skipped_count = 0
    parse_failures = 0

    for test_case in test_cases:
        for model_name in ENABLED_MODELS:
            call_fn = MODEL_REGISTRY[model_name]
            for strategy in PROMPTING_STRATEGIES:
                run_count += 1

                if not force and already_completed(conn, test_case.id, model_name, strategy):
                    skipped_count += 1
                    print(f"[{run_count}/{total_runs}] {test_case.id} | {model_name} | {strategy} -- already done, skipping")
                    continue

                prompt = build_prompt(test_case, strategy)
                print(f"[{run_count}/{total_runs}] {test_case.id} | {model_name} | {strategy}")

                # Harder test cases (calques, donkey sentences, presupposition
                # puzzles) produce longer reasoning than easier ones -- give
                # both strategies generous headroom to avoid truncated JSON.
                # A small number of cases (e.g. calque_001, codeswitch_013)
                # push even 3072 tokens, so we go higher still here.
                max_tokens = 4096 if strategy == "chain_of_thought" else 3072

                try:
                    result = call_fn(prompt, max_tokens=max_tokens)
                except Exception as e:
                    print(f"    [API error: {e}]")
                    continue

                parsed = parse_model_response(result["raw_text"])
                if parsed is None:
                    parse_failures += 1

                save_run(conn, test_case, model_name, strategy, result, parsed)

    conn.close()
    print(f"\nDone. {run_count - skipped_count} new runs completed, "
          f"{skipped_count} skipped (already done), {parse_failures} parse failures.")
    print(f"Results saved to {DB_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                         help="Only run the first N test cases (for cheap smoke testing)")
    parser.add_argument("--force", action="store_true",
                         help="Skip the interactive prompt and redo everything from scratch")
    parser.add_argument("--skip", action="store_true",
                         help="Skip the interactive prompt and resume (skip already-completed runs)")
    args = parser.parse_args()

    if args.force:
        run_eval(limit=args.limit, force=True, interactive=False)
    elif args.skip:
        run_eval(limit=args.limit, force=False, interactive=False)
    else:
        run_eval(limit=args.limit)