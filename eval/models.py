"""
Thin wrapper functions for calling different model APIs.

Each function takes a prompt string and returns (raw_text, latency_seconds,
input_tokens, output_tokens). Keeping these wrappers thin and uniform means
runner.py doesn't need to know which provider it's talking to.
"""

import os
import time
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


def call_claude(prompt: str, model: str = "claude-sonnet-5", max_tokens: int = 1024) -> dict:
    """Call Anthropic's API. Returns raw text + timing + token usage."""
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    start = time.time()
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    latency = time.time() - start

    raw_text = "".join(
        block.text for block in response.content if block.type == "text"
    )

    return {
        "raw_text": raw_text,
        "latency_seconds": latency,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "model_name": model,
        "stop_reason": response.stop_reason,
    }


def call_gpt(prompt: str, model: str = "gpt-5.6-sol", max_tokens: int = 1024) -> dict:
    """Call OpenAI's API. Returns raw text + timing + token usage."""
    import openai

    client = openai.OpenAI(api_key=OPENAI_API_KEY)

    start = time.time()
    response = client.chat.completions.create(
        model=model,
        max_completion_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    latency = time.time() - start

    raw_text = response.choices[0].message.content

    return {
        "raw_text": raw_text,
        "latency_seconds": latency,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "model_name": model,
    }


# Registry mapping a friendly model name -> the function that calls it.
# runner.py will loop over this dict's keys.
MODEL_REGISTRY = {
    "claude-sonnet-5": call_claude,
    "gpt-5.6-sol": call_gpt,
    "gpt-5.6-terra": lambda prompt, **kw: call_gpt(prompt, model="gpt-5.6-terra", **kw),
}


if __name__ == "__main__":
    # Quick manual smoke test: run this file directly to confirm your API
    # keys actually work before building anything on top of them.
    test_prompt = "In one sentence, what is a garden-path sentence?"

    print("Testing Claude...")
    try:
        result = call_claude(test_prompt)
        print(f"  OK ({result['latency_seconds']:.2f}s): {result['raw_text'][:100]}...")
    except Exception as e:
        print(f"  FAILED: {e}")

    print("Testing GPT...")
    try:
        result = call_gpt(test_prompt)
        print(f"  OK ({result['latency_seconds']:.2f}s): {result['raw_text'][:100]}...")
    except Exception as e:
        print(f"  FAILED: {e}")