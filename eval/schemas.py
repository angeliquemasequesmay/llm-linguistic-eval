"""
Pydantic schemas defining the structured output we require from every model.

Why this file exists: rather than parsing free-text model responses with
regex (which introduces its own error source), we prompt models to return
JSON matching this exact schema, then validate it with Pydantic. This means
eval failures reflect the model's actual reasoning ability, not our parsing
code's ability to find the right substring.
"""

from pydantic import BaseModel, Field
from typing import Literal, Optional


class ModelResponse(BaseModel):
    """
    The structured response we ask every model to produce for every test case,
    regardless of category. Every test case's prompt should be wrapped with
    instructions telling the model to respond in exactly this JSON shape.
    """

    identified_ambiguity_or_phenomenon: bool = Field(
        description="Did the model explicitly recognize that this case involves "
        "ambiguity, a hidden implicature, a code-switch function, etc.? "
        "(as opposed to just answering as if the case were straightforward)"
    )

    interpretations: list[str] = Field(
        description="One or more distinct interpretations/readings/explanations "
        "the model considered. For single-answer cases this may be a list of one."
    )

    final_answer: str = Field(
        description="The model's main/best answer, in its own words."
    )

    confidence: Literal["low", "medium", "high"] = Field(
        description="The model's self-reported confidence in its final_answer."
    )

    reasoning: str = Field(
        description="The model's explanation for how it arrived at its answer. "
        "This is what your LLM-as-judge will mostly be scoring against gold_reasoning."
    )


class TestCase(BaseModel):
    """Mirrors the structure of each line in data/test_cases.jsonl."""

    id: str
    category: str
    subtype: str
    difficulty: Literal["easy", "medium", "hard"]
    prompt: str
    expected_answer_type: str
    gold_reasoning: str
    failure_signal: str


class JudgeVerdict(BaseModel):
    """
    Structured output from the LLM-as-judge when scoring a ModelResponse
    against a TestCase's gold_reasoning and failure_signal.
    """

    score: int = Field(ge=1, le=5, description="1 (completely missed the mark) to 5 (fully correct reasoning)")
    matched_failure_signal: bool = Field(
        description="Did the model's response exhibit the specific failure pattern "
        "predicted in the test case's failure_signal field?"
    )
    judge_reasoning: str = Field(
        description="The judge's own explanation for the score given, referencing "
        "specific parts of the model's response."
    )


class EvalRun(BaseModel):
    """One complete record of running one test case through one model,
    with one prompting strategy. This is what gets stored in SQLite."""

    test_case_id: str
    model_name: str
    prompting_strategy: Literal["zero_shot", "chain_of_thought"]
    raw_response: str
    parsed_response: Optional[ModelResponse]
    judge_verdict: Optional[JudgeVerdict]
    latency_seconds: float
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None