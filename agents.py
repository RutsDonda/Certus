"""LangGraph agent nodes. Each node takes ResearchState and returns a partial update."""

from dotenv import load_dotenv

load_dotenv()

import os

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from state import ResearchState

PLANNER_MODEL = os.getenv("PLANNER_MODEL", "gemini-2.5-flash")


class QueryPlan(BaseModel):
    """Search queries covering complementary facets of a research topic."""

    queries: list[str] = Field(
        min_length=3,
        max_length=5,
        description="3-5 distinct, specific web search queries.",
    )


PLANNER_SYSTEM_PROMPT = """You are a research planner. Decompose the user's topic into 3-5 web search queries.

The queries must be complementary, each covering a different facet:
- definition / background
- current state and recent developments
- key players, organizations, or products
- challenges, risks, or criticisms
- outlook and future direction

Rules:
- Each query is a concise search-engine query (not a question to a person), 4-12 words.
- No two queries may overlap substantially.
- Include specific terms, names, or years where they sharpen results."""


def _fallback_queries(topic: str) -> list[str]:
    return [
        f"{topic} overview",
        f"{topic} latest developments",
        f"{topic} challenges and criticisms",
    ]


def planner_node(state: ResearchState) -> dict:
    """Turn state['topic'] into 3-5 search queries."""
    topic = state["topic"].strip()

    user_prompt = f"Topic: {topic}"
    if state.get("need_revision") and state.get("evidence_report"):
        # On a revision pass, steer away from facets that already have strong evidence.
        weak = [
            q for q, r in state["evidence_report"].items()
            if r.get("evidence_strength") != "strong"
        ]
        user_prompt += (
            f"\n\nPrevious queries: {state.get('queries', [])}"
            f"\nQueries with weak evidence: {weak}"
            "\nWrite NEW queries that fill these gaps; do not repeat previous queries."
        )

    try:
        llm = ChatGoogleGenerativeAI(model=PLANNER_MODEL, temperature=0)
        plan = llm.with_structured_output(QueryPlan).invoke(
            [("system", PLANNER_SYSTEM_PROMPT), ("user", user_prompt)]
        )
        queries = list(dict.fromkeys(q.strip() for q in plan.queries if q.strip()))
        return {"queries": queries}
    except Exception as e:
        return {
            "queries": _fallback_queries(topic),
            "error_log": [f"planner: {type(e).__name__}: {e}"],
        }


if __name__ == "__main__":
    import sys

    topic = " ".join(sys.argv[1:]) or "solid-state batteries for electric vehicles"
    result = planner_node({"topic": topic})  # type: ignore[typeddict-item]
    for q in result["queries"]:
        print("-", q)
    for err in result.get("error_log", []):
        print("ERROR:", err)
