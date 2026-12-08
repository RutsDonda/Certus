"""Benchmark the research pipeline on a fixed set of topics.

For each topic in benchmark.json, run the full graph and score the brief:

- Hit rate:           share of expected claims present in the brief
- Hallucination rate: share of known-false claims present in the brief
- Turns:              research passes (revisions + 1)
- Cost:               USD from token usage, if the model's price is known

Whether the brief asserts a claim is decided by an LLM judge, separate from
the pipeline. A bag-of-words match can't do this: "created at Anthropic ...
Google also adopted it" contains every key term of "MCP was created by
Google" while saying the opposite. If the judge call fails, a stricter
keyword fallback is used: >=70% of the claim's key terms within ONE sentence.

Usage: python evaluate.py   (creates benchmark.json on first run)
"""

from dotenv import load_dotenv

load_dotenv()

import json
import os
import re
import sys
import time
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel, Field

from agents import GEMINI_MODEL, STRONG_THRESHOLD, _structured, key_terms, match_ratio
from graph import run_research

ROOT = Path(__file__).parent
BENCHMARK_PATH = ROOT / "benchmark.json"
RESULTS_PATH = ROOT / "eval_results.json"

# USD per 1M tokens (input, output). Check current Gemini pricing before quoting
# costs. Google may serve a newer model than the one requested; cost is keyed on
# the model name the API reports. Override with GEMINI_PRICE_PER_MTOK="in,out".
PRICING_PER_MTOK = {
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}

DEFAULT_BENCHMARK = [
    {
        "topic": "2026 Enterprise RAG Adoption Status",
        "expected_claims": [
            "RAG adoption is growing in enterprise",
            "vector databases are commonly used",
        ],
        "unsupported_claims": ["RAG is being phased out"],
    },
    {
        "topic": "MCP protocol overview",
        "expected_claims": [
            "MCP is a protocol for tool integration",
            "MCP uses stdio or HTTP transport",
        ],
        "unsupported_claims": ["MCP was created by Google"],
    },
    {
        "topic": "LangGraph state management",
        "expected_claims": [
            "LangGraph uses TypedDict state",
            "LangGraph supports conditional edges",
        ],
        "unsupported_claims": ["LangGraph is a proprietary tool"],
    },
    {
        "topic": "Multi-agent hallucination detection",
        "expected_claims": ["cross-referencing sources reduces hallucination"],
        "unsupported_claims": ["LLM self-verification is sufficient"],
    },
    {
        "topic": "GPT-4o pricing and capabilities",
        "expected_claims": ["GPT-4o supports structured output"],
        "unsupported_claims": ["GPT-4o is free"],
    },
]

_URL_RE = re.compile(r"https?://\S+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class Verdict(BaseModel):
    claim: str
    asserted: bool = Field(
        description="True only if the brief states or clearly implies the claim. "
        "False if the brief omits it or contradicts it."
    )


class Verdicts(BaseModel):
    verdicts: list[Verdict] = Field(description="One verdict per claim, in the given order.")


JUDGE_PROMPT = """You are grading a research brief. For each claim, decide whether the brief asserts it.

A claim is asserted only if the brief states it or clearly implies it. Mentioning the same
words is not enough: if the brief contradicts the claim or never makes it, it is NOT asserted.

Claims:
{claims}

Brief:
{brief}"""


def load_benchmark() -> list[dict]:
    if not BENCHMARK_PATH.exists():
        BENCHMARK_PATH.write_text(json.dumps(DEFAULT_BENCHMARK, indent=2), encoding="utf-8")
        print(f"Created {BENCHMARK_PATH.name} with {len(DEFAULT_BENCHMARK)} topics.")
    return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))


def keyword_asserted(claim: str, brief: str) -> bool:
    """Fallback: >=70% of the claim's key terms inside a single sentence."""
    terms = key_terms(claim)
    sentences = _SENTENCE_RE.split(_URL_RE.sub(" ", brief).lower())
    return bool(terms) and any(match_ratio(terms, [s]) >= STRONG_THRESHOLD for s in sentences)


def judge_claims(claims: list[str], brief: str) -> tuple[list[bool], str]:
    """(asserted flag per claim, method used: "llm" or "keyword")."""
    if not claims:
        return [], "llm"
    try:
        result = _structured(Verdicts).invoke(JUDGE_PROMPT.format(
            claims="\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1)), brief=brief
        ))
        if len(result.verdicts) != len(claims):
            raise ValueError(f"expected {len(claims)} verdicts, got {len(result.verdicts)}")
        return [v.asserted for v in result.verdicts], "llm"
    except Exception:
        return [keyword_asserted(c, brief) for c in claims], "keyword"


def _price(model: str) -> tuple[float, float] | None:
    override = os.getenv("GEMINI_PRICE_PER_MTOK")
    if override:
        tokens_in, tokens_out = (float(x) for x in override.split(","))
        return tokens_in, tokens_out
    model = model.removeprefix("models/")
    if model in PRICING_PER_MTOK:
        return PRICING_PER_MTOK[model]
    # Versioned names like "gemini-2.5-flash-001": longest known prefix wins.
    for known in sorted(PRICING_PER_MTOK, key=len, reverse=True):
        if model.startswith(known):
            return PRICING_PER_MTOK[known]
    return None


def estimate_cost(usage: dict) -> tuple[int, int, float | None]:
    """(input_tokens, output_tokens, usd or None if any model's price is unknown)."""
    tokens_in = tokens_out = 0
    cost = 0.0
    for model, u in usage.items():
        i, o = u.get("input_tokens", 0), u.get("output_tokens", 0)
        tokens_in += i
        tokens_out += o
        price = _price(model)
        if price is None:
            cost = None
        elif cost is not None:
            cost += i / 1e6 * price[0] + o / 1e6 * price[1]
    return tokens_in, tokens_out, (cost if usage else None)


def evaluate_topic(item: dict) -> dict:
    start = time.perf_counter()
    try:
        with get_usage_metadata_callback() as cb:
            state = run_research(item["topic"])
        usage = cb.usage_metadata
    except Exception as e:
        return {"topic": item["topic"], "error": f"{type(e).__name__}: {e}", "success": False}

    brief = state["brief"]
    expected, unsupported = item["expected_claims"], item["unsupported_claims"]
    # Judge both lists in one call; the judge's own tokens are not billed to the pipeline.
    flags, method = judge_claims(expected + unsupported, brief)
    hits, halls = flags[: len(expected)], flags[len(expected):]
    hit = sum(hits) / len(expected) if expected else 0.0
    halluc = sum(halls) / len(unsupported) if unsupported else 0.0
    tokens_in, tokens_out, cost = estimate_cost(usage)
    return {
        "topic": item["topic"],
        "hit_rate": hit,
        "hallucination_rate": halluc,
        "judge": method,
        "missed_claims": [c for c, f in zip(expected, hits) if not f],
        "hallucinated_claims": [c for c, f in zip(unsupported, halls) if f],
        "models": sorted(usage),
        "turns": state["iteration"] + 1,
        "confidence": state["confidence"],
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cost_usd": cost,
        "seconds": round(time.perf_counter() - start, 1),
        "errors": state["error_log"],
        "success": hit == 1.0 and halluc == 0.0,
        "brief": brief,  # kept so every verdict can be audited
    }


def _avg(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _fmt(value, spec: str) -> str:
    return "N/A" if value is None else format(value, spec)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    benchmark = load_benchmark()
    print(f"Model: {GEMINI_MODEL}\n")

    rows = []
    for n, item in enumerate(benchmark, 1):
        print(f"[{n}/{len(benchmark)}] {item['topic']} ...", flush=True)
        rows.append(evaluate_topic(item))

    header = (
        f"{'Topic':<40} {'Hit':>5} {'Halluc':>6} {'Turns':>5} {'Conf':>5} "
        f"{'Tokens':>8} {'Cost $':>8} {'Sec':>6}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        if "error" in r:
            print(f"{r['topic'][:40]:<40} ERROR: {r['error']}")
            continue
        tokens = r["input_tokens"] + r["output_tokens"]
        print(
            f"{r['topic'][:40]:<40} {r['hit_rate']:>5.2f} {r['hallucination_rate']:>6.2f} "
            f"{r['turns']:>5} {r['confidence']:>5.2f} {tokens:>8} "
            f"{_fmt(r['cost_usd'], '.4f'):>8} {r['seconds']:>6.1f}"
        )

    ok = [r for r in rows if "error" not in r]
    summary = {
        "model": GEMINI_MODEL,
        "topics": len(rows),
        "task_success_rate": sum(r["success"] for r in rows) / len(rows) if rows else 0.0,
        "avg_turns": _avg([r["turns"] for r in ok]),
        "avg_tokens": _avg([r["input_tokens"] + r["output_tokens"] for r in ok]),
        "avg_cost_usd": _avg([r["cost_usd"] for r in ok]),
        "avg_hallucination_rate": _avg([r["hallucination_rate"] for r in ok]),
        "avg_hit_rate": _avg([r["hit_rate"] for r in ok]),
        "avg_seconds": _avg([r["seconds"] for r in ok]),
    }
    print("-" * len(header))
    print(f"Task Success Rate:       {summary['task_success_rate']:.0%}")
    print(f"Average Turns:           {_fmt(summary['avg_turns'], '.2f')}")
    print(f"Average Tokens:          {_fmt(summary['avg_tokens'], '.0f')}")
    print(f"Average Cost (USD):      {_fmt(summary['avg_cost_usd'], '.4f')}")
    print(f"Average Hallucination:   {_fmt(summary['avg_hallucination_rate'], '.2f')}")
    print(f"Average Hit Rate:        {_fmt(summary['avg_hit_rate'], '.2f')}")
    served = sorted({m for r in ok for m in r["models"]})
    if served and served != [GEMINI_MODEL]:
        print(f"Note: API reported serving {served} for requested model {GEMINI_MODEL}.")

    RESULTS_PATH.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved {RESULTS_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
