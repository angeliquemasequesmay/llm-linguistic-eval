# LLM Linguistic Reasoning Eval Suite

**An evaluation suite testing how well large language models handle hard, underrepresented linguistic phenomena — and a case study in catching and investigating my own eval's biases.**

Built to answer a question most public LLM benchmarks don't ask: not "does the model know facts," but "does it actually *parse* language the way a linguist would" — resolving genuine syntactic ambiguity, reasoning correctly about quantifier scope, catching pragmatic implicature, and understanding *why*, not just *that*, bilingual speakers code-switch.

---

## Why this project

Most public LLM benchmarks (MMLU, GSM8K, HellaSwag) test broad knowledge or general reasoning. Very few test genuine structural language understanding — syntactic parsing, scope logic, pragmatic inference — and almost none test code-switching outside a handful of major language pairs (Spanish-English, Mandarin-English). As someone studying both Linguistics and CS, I built this to combine both: 81 hand-designed test cases spanning 4 categories, a resume-safe evaluation pipeline, LLM-as-judge scoring, and an interactive dashboard — plus a documented investigation into whether my own judge was scoring fairly.

## At a glance

| | |
|---|---|
| **Test cases** | 81, hand-designed across 4 categories, 14 subtypes |
| **Coverage** | 161/162 runs judged (99.4%) |
| **Model tested** | Claude Sonnet 5, zero-shot + chain-of-thought |
| **Scoring** | LLM-as-judge, 1-5 scale against expert-written gold reasoning |
| **Stack** | Python, Pydantic, SQLite, pandas, Streamlit, Anthropic API |
| **Headline finding** | Model is flawless on compositional modal-negation logic, but fails specifically on modal *idioms* where literal and idiomatic meaning invert (2-3/5 vs. 5/5) |

## Categories tested

| Category | Test cases | What it probes |
|---|---|---|
| **Code-switching** (English-Vietnamese) | 24 | *Why* bilingual speakers switch languages — kinship terms, register-driven borrowing, loan-translation blending — not just that they do |
| **Syntactic ambiguity** | 17 | Garden-path reparsing, PP-attachment, coordination scope, strict/sloppy ellipsis |
| **Scope ambiguity** | 22 | Quantifier scope, negation scope, modal+negation interaction, donkey anaphora, de dicto/de re |
| **Pragmatic inference** | 18 | Scalar/conversational implicature, presupposition, indirect speech acts, irony |

Each test case ships with a `gold_reasoning` field (the specific insight a correct answer needs) and a `failure_signal` field (a predicted way models get it wrong) — not just a right answer, but a theory of the mistake.

## Key findings

### 1. A suspicious ceiling effect — and the investigation into whether it was real

Initial scores clustered tightly across all categories (4.84–4.97 / 5), with the model matching its own predicted failure pattern in only 0.6% of cases. Given that the judge model (Claude) was scoring the same model family's own responses, this looked like textbook **self-preference bias**.

I manually spot-checked 5 of the hardest test cases — a donkey-sentence anaphora puzzle, the Russell/Strawson presupposition debate, an idiomatic-chunk-borrowing case, the hardest garden-path sentence, and a modal-negation idiom — reading the model's actual answers against the gold reasoning myself rather than trusting the aggregate score.

**Verdict:** on 4 of 5, the answers were substantively excellent (e.g. correctly naming the donkey-sentence problem and citing Geach/DRT/Heim's File Change Semantics — graduate-semantics-level content, not a shallow pass). The judge's written justifications were specific and well-grounded, not rubber-stamped. On the 5th case, the same judge gave a 2/5 and 3/5 with precise, structurally-aware criticism. **The high average largely reflects genuinely strong model performance, not judge leniency** — a conclusion earned through manual verification, not assumed.

### 2. The real, precisely-localized weak spot: idiomatic modal-negation constructions

| Test case | Type | CoT score | Zero-shot score |
|---|---|---|---|
| "You must not leave." | Compositional | 5/5 | 5/5 |
| "You don't have to come." | Compositional | 5/5 | 5/5 |
| "You can't be too careful." | Idiomatic (literal/idiomatic near-inversion) | 2/5 | 3/5 |

The model handles compositional modal-negation scope **perfectly** — it correctly derives both logical readings and spontaneously draws the "must not" vs. "don't have to" contrast unprompted, on both cases, without being asked to. The failure is narrow and specific: when an idiom's conventional meaning is close to an *inversion* of its literal compositional parse, the model conflates the two instead of recognizing them as near-opposites. This is a sharp, falsifiable claim, not a vague "sometimes struggles with negation."

### 3. Zero-shot vs. chain-of-thought

Differences were small (0.04–0.06 points, one category slightly negative) — likely masked by the ceiling effect in Finding 1. With most scores already near 5/5, there's little room left on the scale for a prompting-strategy effect to show up. A real limitation of the current scoring range, not evidence CoT doesn't help.

## Dashboard

An interactive Streamlit dashboard for exploring the results:

- **Headline finding surfaced directly** — not buried in a filtered view
- **Zoom toggle** on all charts — scores cluster near the top of the 1-5 scale, so a naive 0-5 axis hides real differences; toggling reveals the same pattern that motivated Finding 1 above
- Filterable by category, subtype, difficulty, and prompting strategy
- Full run explorer: question → gold reasoning → model's actual answer → judge's verdict, side by side, for every one of the 161 judged runs

```bash
streamlit run dashboard/app.py
```

## Methodology

**Test design:** 81 test cases, each with `gold_reasoning` and `failure_signal` fields, difficulty-tiered easy/medium/hard, designed and then stress-tested for ground-truth soundness before running.

**Models tested:** Claude Sonnet 5, zero-shot and chain-of-thought prompting (162 total runs).

**Scoring:** LLM-as-judge (Claude Sonnet 5) scores each response 1-5 against `gold_reasoning`, and separately flags whether the response matched the predicted `failure_signal`.

**Judge limitation, stated upfront:** the judge and evaluated model are the same family, risking self-preference bias. This wasn't ignored — see Finding 1 for the manual investigation into whether it affected results.

**Coverage:** 161/162 runs judged (99.4%). One run (`scope_005`, chain-of-thought) was excluded after three escalating retry attempts (2048 → 4096 → 8192 max tokens) consistently exhausted the entire token budget on internal extended-thinking reasoning before producing any visible output — a genuine model behavior worth documenting, not a pipeline bug, and not worth chasing further at 99.4% coverage.

## Engineering notes (what this project actually demonstrates)

- **Structured output validation**: every model response enforced against a Pydantic schema rather than regex-parsed, with defensive fallback parsing (markdown-fence stripping, brace extraction) for real-world model non-compliance
- **Resume-safe pipelines**: both the eval runner and the judge scorer skip already-completed work and only retry genuine failures — no wasted API spend on interrupted runs
- **Real debugging, not toy examples**: diagnosed and fixed silent JSON truncation from token-budget mismatches between prompting strategies, and diagnosed a genuinely obscure extended-thinking token-exhaustion failure mode by inspecting `stop_reason` and raw API responses directly
- **Bias investigation, not just bias avoidance**: rather than assuming judge bias existed (or assuming it didn't), I designed a manual spot-check protocol and let the evidence determine the conclusion
- **Honest negative-space reporting**: the README documents exclusions, limitations, and an investigation that *didn't* confirm my initial hypothesis — because that's what a real eval report looks like

## Limitations

- Single model family tested (Claude Sonnet 5); a second model from a different provider (GPT) was planned but not yet run pending API billing setup
- Judge and evaluated model are the same family — investigated in Finding 1, not fully eliminated
- `failure_signal` predictions, while useful for test design, didn't always match how the model actually failed in practice
- 1 of 162 runs excluded due to persistent extended-thinking token exhaustion
- English-Vietnamese code-switching sentences were authored without native-speaker verification of naturalness (flagged for follow-up)

## What I'd do with more time

- Add GPT (and ideally an open-weight model) for genuine cross-model-family comparison and a judge model independent of anything being evaluated
- Expand the modal-idiom-inversion finding into its own targeted mini-benchmark to test how general the weakness is across more idioms
- Get native Vietnamese speaker verification on the code-switching test sentences
- Build a planned Phase 2 extension: repurpose the code-switching cases into a translation-preservation eval, scoring whether translation tools preserve social/relational nuance (e.g. Vietnamese kinship terms) rather than flattening it

## Project structure

```
llm-linguistic-eval/
├── data/test_cases.jsonl       # 81 hand-designed test cases
├── eval/
│   ├── schemas.py               # Pydantic schemas for structured I/O
│   ├── models.py                # Model API wrappers
│   ├── runner.py                # Main eval loop (resume-safe)
│   ├── judge.py                 # LLM-as-judge scoring (resume-safe)
│   └── analysis.py              # Pandas-based summary report
├── dashboard/app.py             # Streamlit interactive explorer
├── results/eval_results.db      # SQLite results store
└── *.py (root)                  # One-off debugging/inspection scripts,
                                   not part of the pipeline itself
```

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env              # add your API keys
python3 eval/runner.py            # run the eval
python3 eval/judge.py             # score the results
python3 eval/analysis.py          # print summary report
streamlit run dashboard/app.py    # interactive dashboard
```

---

*Built by Angelique Masequesmay — Linguistics & Computer Science, UCLA.*
