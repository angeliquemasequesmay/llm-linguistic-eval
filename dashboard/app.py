"""
Streamlit dashboard for exploring the LLM linguistic reasoning eval results.

Run with:
    streamlit run dashboard/app.py
"""

import sqlite3
import sys
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt

sys.path.insert(0, str(Path(__file__).parent.parent))

DB_PATH = Path(__file__).parent.parent / "results" / "eval_results.db"
DATA_PATH = Path(__file__).parent.parent / "data" / "test_cases.jsonl"


@st.cache_data
def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("""
        SELECT
            er.id, er.test_case_id, er.category, er.subtype, er.difficulty,
            er.model_name, er.prompting_strategy, er.parsed_response_json,
            er.latency_seconds, er.output_tokens,
            jv.score, jv.matched_failure_signal, jv.judge_reasoning
        FROM eval_runs er
        LEFT JOIN judge_verdicts jv ON er.id = jv.eval_run_id
    """, conn)
    conn.close()
    return df


@st.cache_data
def load_test_cases():
    cases = {}
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                case = json.loads(line)
                cases[case["id"]] = case
    return cases


st.set_page_config(page_title="LLM Linguistic Reasoning Eval", layout="wide")
st.title("LLM Linguistic Reasoning Eval Suite")
st.caption("Testing linguistic reasoning across code-switching, syntactic ambiguity, "
           "scope ambiguity, and pragmatic inference")

df = load_data()
test_cases = load_test_cases()
judged_df = df[df["score"].notna()].copy()

# --- Top-level stats -------------------------------------------------------

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total test cases", len(test_cases))
col2.metric("Judged runs", f"{len(judged_df)} / {len(df)}")
col3.metric("Overall mean score", f"{judged_df['score'].mean():.2f} / 5")
col4.metric("Failure pattern match rate",
            f"{judged_df['matched_failure_signal'].mean()*100:.1f}%",
            help="How often the model's response matched the specific "
                 "failure pattern predicted for that test case.")

st.caption(
    "1 run (`scope_005`, chain-of-thought) excluded from judged results: it "
    "consistently exhausted its entire token budget (up to 8192 tokens) on "
    "internal extended-thinking before producing visible output, across 3 "
    "retry attempts. Documented as a known limitation rather than force-fixed."
)

st.divider()

# --- Headline finding callout ---------------------------------------------

st.info(
    "**Key finding:** Compositional modal-negation scope reasoning is flawless "
    "(5/5 on both *\"must not\"* and *\"don't have to\"*), but idiomatic modal "
    "constructions where literal and idiomatic meaning diverge are a real weak "
    "spot -- *\"You can't be too careful\"* scored only 2/5 and 3/5. The model "
    "consistently conflates the literal 'ceiling' reading with the idiomatic "
    "'no ceiling' reading instead of recognizing them as near-opposites. "
    "Explore this yourself below: filter to **scope_ambiguity** category and "
    "**modal_negation** subtype, or jump straight to `scope_008` in the "
    "explorer at the bottom."
)

# --- Filters -----------------------------------------------------------

st.sidebar.header("Filters")
categories = st.sidebar.multiselect(
    "Category", options=sorted(judged_df["category"].unique()),
    default=sorted(judged_df["category"].unique())
)
subtypes = st.sidebar.multiselect(
    "Subtype", options=sorted(judged_df["subtype"].unique()),
    default=sorted(judged_df["subtype"].unique()),
    help="Narrow down to a specific phenomenon, e.g. 'modal_negation'"
)
difficulties = st.sidebar.multiselect(
    "Difficulty", options=["easy", "medium", "hard"],
    default=["easy", "medium", "hard"]
)
strategies = st.sidebar.multiselect(
    "Prompting strategy", options=sorted(judged_df["prompting_strategy"].unique()),
    default=sorted(judged_df["prompting_strategy"].unique())
)

filtered = judged_df[
    judged_df["category"].isin(categories) &
    judged_df["subtype"].isin(subtypes) &
    judged_df["difficulty"].isin(difficulties) &
    judged_df["prompting_strategy"].isin(strategies)
]

# --- Charts -----------------------------------------------------------

PINK = "#FFE6EE"
MINT = "#d2e7d6"

zoom_in = st.checkbox(
    "Zoom in on score differences",
    value=True,
    help="Scores in this eval cluster tightly near the top of the 1-5 scale. "
         "A full 0-5 axis hides real differences between categories/subtypes -- "
         "zooming in makes subtle-but-real patterns visible."
)
score_min = filtered["score"].min()
y_domain = [max(0, score_min - 0.3), 5] if zoom_in else [0, 5]

st.subheader("Accuracy by Category")
by_cat = filtered.groupby("category")["score"].agg(["mean", "count"]).reset_index()
by_cat.columns = ["category", "score", "n"]
by_cat = by_cat.sort_values("score")
cat_chart = alt.Chart(by_cat).mark_bar(color=MINT, stroke="#9db8a2", strokeWidth=1).encode(
    x=alt.X("score:Q", title="Mean score (out of 5)", scale=alt.Scale(domain=y_domain)),
    y=alt.Y("category:N", sort="-x", title=None),
    tooltip=["category", alt.Tooltip("score:Q", format=".2f"), alt.Tooltip("n:Q", title="sample size")]
).properties(height=200)
st.altair_chart(cat_chart, use_container_width=True)

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Accuracy by Difficulty")
    by_diff = filtered.groupby("difficulty")["score"].agg(["mean", "count"]).reindex(["easy", "medium", "hard"]).reset_index()
    by_diff.columns = ["difficulty", "score", "n"]
    diff_chart = alt.Chart(by_diff).mark_bar(color=PINK, stroke="#e8a9bc", strokeWidth=1).encode(
        x=alt.X("difficulty:N", sort=["easy", "medium", "hard"], title=None),
        y=alt.Y("score:Q", title="Mean score (out of 5)", scale=alt.Scale(domain=y_domain)),
        tooltip=["difficulty", alt.Tooltip("score:Q", format=".2f"), alt.Tooltip("n:Q", title="sample size")]
    ).properties(height=280)
    st.altair_chart(diff_chart, use_container_width=True)

with col_b:
    st.subheader("Zero-shot vs. Chain-of-Thought")
    by_strategy = filtered.groupby("prompting_strategy")["score"].agg(["mean", "count"]).reset_index()
    by_strategy.columns = ["prompting_strategy", "score", "n"]
    strategy_chart = alt.Chart(by_strategy).mark_bar(stroke="#888", strokeWidth=1).encode(
        x=alt.X("prompting_strategy:N", title=None),
        y=alt.Y("score:Q", title="Mean score (out of 5)", scale=alt.Scale(domain=y_domain)),
        color=alt.Color("prompting_strategy:N",
                         scale=alt.Scale(domain=["zero_shot", "chain_of_thought"],
                                          range=[PINK, MINT]),
                         legend=None),
        tooltip=["prompting_strategy", alt.Tooltip("score:Q", format=".2f"), alt.Tooltip("n:Q", title="sample size")]
    ).properties(height=280)
    st.altair_chart(strategy_chart, use_container_width=True)

if zoom_in:
    st.caption(f"Y-axis zoomed to {y_domain[0]:.1f}-5.0 to reveal differences. "
               f"Toggle off above to see true scale relative to the full 1-5 range.")

st.subheader("Lowest-Scoring Subtypes (your most interesting failures)")
by_subtype = filtered.groupby(["category", "subtype"])["score"].agg(["mean", "count"])
by_subtype = by_subtype.sort_values("mean").head(10)
st.dataframe(by_subtype, width='stretch')

st.divider()

# --- Detail explorer -----------------------------------------------------

st.subheader("Explore Individual Runs")
st.caption("Click into any run to see the full question, gold reasoning, "
           "the model's actual answer, and the judge's verdict.")

selected_case_id = st.selectbox(
    "Test case", options=sorted(filtered["test_case_id"].unique())
)

case_runs = filtered[filtered["test_case_id"] == selected_case_id]
tc = test_cases[selected_case_id]

st.markdown(f"**Category:** {tc['category']} / {tc['subtype']} ({tc['difficulty']})")
st.markdown(f"**Question:** {tc['prompt']}")

with st.expander("Gold reasoning (expected answer)"):
    st.write(tc["gold_reasoning"])
with st.expander("Predicted failure pattern"):
    st.write(tc["failure_signal"])

for _, row in case_runs.iterrows():
    st.markdown(f"### {row['prompting_strategy']} — Score: {row['score']}/5")
    parsed = json.loads(row["parsed_response_json"])
    st.markdown(f"**Model's answer:** {parsed['final_answer']}")
    with st.expander("Full reasoning"):
        st.write(parsed["reasoning"])
    with st.expander("Judge's verdict"):
        st.write(row["judge_reasoning"])
        st.caption(f"Matched predicted failure pattern: {bool(row['matched_failure_signal'])}")