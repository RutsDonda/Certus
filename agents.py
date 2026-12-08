"""LangGraph agent nodes for the research pipeline.

Each node takes the shared ``ResearchState`` and returns a partial update:

    planner -> researcher -> critic -> (planner again | writer)

LLM calls go through LangChain's ``ChatGoogleGenerativeAI`` (not the raw Gemini
SDK) so every call shows up as a span in LangSmith.
"""

from dotenv import load_dotenv

load_dotenv()

import asyncio
import json
import os
import re
import string
import sys
import warnings
from collections import Counter
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

from state import ResearchState

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_QUERIES = 5
MAX_REVISIONS = 2
SEARCH_RESULTS_PER_QUERY = 5
SERVER_PATH = Path(__file__).parent / "mcp_server.py"
REQUIRED_RESULT_KEYS = ("title", "url", "content")

# Critic thresholds on match_ratio (fraction of a claim's key terms found in sources).
STRONG_THRESHOLD = 0.7
WEAK_THRESHOLD = 0.3
# Fraction of non-strong claims above which the critic asks for another research pass.
REVISION_THRESHOLD = 0.4
LOW_CONFIDENCE = 0.5
INSUFFICIENT_EVIDENCE_WARNING = "⚠️ Insufficient evidence on this topic."

# Some Gemini models fix their sampling params and warn on every call; the
# temperature is still passed so models that honor it get it.
warnings.filterwarnings("ignore", message=r".*uses fixed sampling defaults.*")


def _llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=temperature)


def _structured(schema: type[BaseModel], temperature: float = 0.0):
    """LLM bound to a Pydantic schema, retried once on malformed output."""
    return _llm(temperature).with_structured_output(schema).with_retry(stop_after_attempt=2)


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


class QueryList(BaseModel):
    """Web search queries for a research topic."""

    queries: list[str] = Field(
        description=(
            "3-5 web search queries. Each query must target a different facet of the "
            "topic: definition/background, current state, key players, challenges, "
            "future outlook."
        )
    )


PLANNER_PROMPT = (
    "You are a research planner. Decompose this topic into 3-5 complementary search "
    "queries that together cover: (1) definitions and background, (2) current state and "
    "recent developments, (3) key players and vendors, (4) challenges and criticisms, "
    "(5) future outlook. Topic: {topic}. Return 3-5 queries, no more than 5."
)

REVISION_PROMPT = (
    "\n\nThis is a revision pass. Queries already searched: {previous}\n"
    "These returned weak or unverifiable evidence: {weak}\n"
    "Write NEW queries that fill these gaps. Do not repeat queries already searched."
)


def planner_node(state: ResearchState) -> dict:
    """Decompose the topic into 3-5 complementary web search queries.

    Input:  ``topic``; on a revision pass also ``search_results`` and
            ``evidence_report``, so the planner can target weak facets.
    Output: ``{"queries": [...]}`` (at most 5).
    Role:   First node in the graph. Query quality bounds everything downstream:
            bad queries -> bad sources -> bad brief.

    On failure the topic itself becomes the only query, so the pipeline can
    still produce something, and the error is logged.
    """
    topic = state["topic"].strip()
    prompt = PLANNER_PROMPT.format(topic=topic)

    if state.get("need_revision") and state.get("evidence_report"):
        weak = [
            q for q, r in state["evidence_report"].items()
            if r.get("evidence_strength") != "strong"
        ]
        prompt += REVISION_PROMPT.format(
            previous=list(state.get("search_results", {})), weak=weak
        )

    try:
        result = _structured(QueryList).invoke(prompt)
        queries = list(dict.fromkeys(q.strip() for q in result.queries if q.strip()))
        if not queries:
            raise ValueError("model returned no queries")
        return {"queries": queries[:MAX_QUERIES]}
    except Exception as e:
        return {"queries": [topic], "error_log": [f"planner failed: {e}"]}


# ---------------------------------------------------------------------------
# Researcher (MCP client)
# ---------------------------------------------------------------------------


@traceable(run_type="tool", name="mcp.search_web")
async def _call_search(session: ClientSession, query: str):
    res = await session.call_tool(
        "search_web", {"query": query, "max_results": SEARCH_RESULTS_PER_QUERY}
    )
    return json.loads(res.content[0].text)


async def _run_searches(queries: list[str]) -> tuple[dict, list[str]]:
    """Run every query through ONE MCP stdio session.

    A session per query would respawn the server process each time; one
    session for the whole batch is opened and closed by the context managers.
    Returns ``(results_by_query, errors)``.
    """
    # sys.executable so the server runs in the same venv as this process
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
        cwd=str(SERVER_PATH.parent),
    )
    results, errors = {}, []
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            for q in queries:
                try:
                    parsed = await _call_search(session, q)
                except Exception as e:
                    errors.append(f"researcher: {q!r}: {type(e).__name__}: {e}")
                    continue
                if isinstance(parsed, dict) and "error" in parsed:
                    errors.append(f"researcher: {q!r}: {parsed['error']}")
                    continue
                if not isinstance(parsed, list):
                    errors.append(f"researcher: {q!r}: unexpected format {type(parsed).__name__}")
                    continue

                valid = [
                    r for r in parsed
                    if isinstance(r, dict)
                    and all(isinstance(r.get(k), str) for k in REQUIRED_RESULT_KEYS)
                    and r["url"] and r["content"]
                ]
                if len(valid) < len(parsed):
                    errors.append(
                        f"researcher: {q!r}: dropped {len(parsed) - len(valid)} malformed results"
                    )
                if not valid:
                    errors.append(f"researcher: {q!r}: no valid results")
                    continue
                results[q] = valid
    return results, errors


def researcher_node(state: ResearchState) -> dict:
    """Search the web for each query via the MCP ``search_web`` tool.

    Input:  ``queries``, plus ``search_results`` from earlier passes.
    Output: ``search_results`` (earlier results merged with new ones),
            ``abort``, ``error_log``.

    Failure semantics: a failed query is logged and skipped. If >50% of
    queries fail, set abort=True so the graph can skip the writer and return
    an error brief. Queries already searched on an earlier pass are not
    searched again.
    """
    done = state.get("search_results") or {}
    queries = [q for q in state.get("queries", []) if q not in done]
    if not queries:
        if done:
            return {"error_log": ["researcher: no new queries to search"]}
        return {"abort": True, "error_log": ["researcher: no queries to search"]}

    try:
        results, errors = asyncio.run(_run_searches(queries))
    except Exception as e:
        # The server failed to start or the session crashed: every query failed.
        results, errors = {}, [f"researcher: MCP session failed: {type(e).__name__}: {e}"]

    failed = len(queries) - len(results)
    abort = failed > len(queries) / 2
    if abort:
        errors.append(f"researcher: {failed}/{len(queries)} queries failed, aborting")
    return {"search_results": {**done, **results}, "error_log": errors, "abort": abort}


# ---------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------


class ClaimList(BaseModel):
    """Atomic factual claims extracted from source text."""

    claims: list[str] = Field(
        description=(
            "3-5 atomic factual claims. Each is one standalone sentence asserting a "
            "single fact stated in the source text."
        )
    )


CLAIM_PROMPT = """Extract 3-5 atomic factual claims from the source text below.

Rules:
- Each claim is one standalone sentence asserting a single fact.
- Use only facts stated in the source text. Prefer the source's own wording.
- No opinions, speculation, or facts from outside the text.

Search query: {query}

Source text:
{content}"""

STOPWORDS = frozenset(
    "the a is of and to in for on with as by at from that this are was were be been "
    "has have had will would can could should".split()
)
_NUMBER_RE = re.compile(r"[\d.,%$€£]+")
_STRIP_CHARS = string.punctuation + "“”‘’«»…"
STRENGTH_RANK = {"unverified": 0, "weak": 1, "strong": 2}


def key_terms(text: str) -> list[str]:
    """Split text into distinct lowercase key terms.

    Drops stopwords, tokens shorter than 4 chars and pure numbers. Surrounding
    punctuation is stripped so "agents." matches "agents".
    """
    terms = []
    for raw in text.lower().split():
        tok = raw.strip(_STRIP_CHARS)
        if len(tok) < 4 or tok in STOPWORDS or _NUMBER_RE.fullmatch(tok):
            continue
        terms.append(tok)
    return list(dict.fromkeys(terms))


def match_ratio(terms: list[str], sources: list[str]) -> float:
    """Fraction of terms found (substring) in any of the lowercased sources."""
    if not terms:
        return 0.0
    matched = sum(1 for t in terms if any(t in s for s in sources))
    return matched / len(terms)


def classify(ratio: float) -> str:
    if ratio >= STRONG_THRESHOLD:
        return "strong"
    if ratio >= WEAK_THRESHOLD:
        return "weak"
    return "unverified"


def aggregate_strength(strengths: list[str]) -> str:
    """Majority strength; ties go to the weaker label (conservative)."""
    if not strengths:
        return "unverified"
    counts = Counter(strengths)
    return max(counts, key=lambda s: (counts[s], -STRENGTH_RANK[s]))


def verify_claim(claim: str, results: list[dict]) -> dict:
    """Check one claim against the raw source text. Deterministic: no LLM."""
    terms = key_terms(claim)
    contents = [r["content"].lower() for r in results]
    ratio = match_ratio(terms, contents)
    # Cite the individual sources that best support the claim.
    per_source = sorted(
        ((match_ratio(terms, [c]), r["url"]) for c, r in zip(contents, results)),
        reverse=True,
    )
    sources = list(dict.fromkeys(url for score, url in per_source if score >= WEAK_THRESHOLD))
    return {
        "text": claim,
        "strength": classify(ratio),
        "match_ratio": round(ratio, 2),
        "sources": sources[:2],
    }


def _extract_claims(query: str, content: str) -> list[str]:
    result = _structured(ClaimList).invoke(CLAIM_PROMPT.format(query=query, content=content))
    claims = list(dict.fromkeys(c.strip() for c in result.claims if c.strip()))
    return claims[:5]


def critic_node(state: ResearchState) -> dict:
    """Extract claims from search results and verify each against the sources.

    LLM self-verification is unreliable because the model will hallucinate
    agreement. We extract claims with an LLM (which is good at summarization)
    but verify against actual source text with string matching (which is
    deterministic and auditable).

    Steps:
      A. LLM extracts 3-5 atomic claims per query from that query's sources.
      B. Each claim's key terms are matched against the raw source text:
         >=0.7 matched -> "strong", >=0.3 -> "weak", else "unverified".
      C. ``evidence_report[query]`` holds the claims and their majority strength.
      D. ``confidence`` = strong claims / all claims.
      E. ``need_revision`` when >40% of claims are not strong and fewer than
         2 revisions have run (or when there are no claims at all).

    Queries already verified on an earlier pass reuse their cached report.
    A failed extraction marks that query "unverified" instead of crashing.
    """
    previous = state.get("evidence_report") or {}
    report, errors = {}, []

    for query, results in (state.get("search_results") or {}).items():
        cached = previous.get(query)
        if cached and "error" not in cached:
            report[query] = cached
            continue
        try:
            claims = _extract_claims(query, "\n\n".join(r["content"] for r in results))
        except Exception as e:
            errors.append(f"critic: claim extraction failed for {query!r}: {e}")
            report[query] = {"claims": [], "evidence_strength": "unverified", "error": str(e)}
            continue
        verified = [verify_claim(c, results) for c in claims]
        report[query] = {
            "claims": verified,
            "evidence_strength": aggregate_strength([c["strength"] for c in verified]),
        }

    strengths = [c["strength"] for r in report.values() for c in r["claims"]]
    total = len(strengths)
    strong = strengths.count("strong")
    confidence = strong / total if total else 0.0
    if total == 0:
        need_revision = True
    else:
        need_revision = (
            (total - strong) / total > REVISION_THRESHOLD
            and state.get("iteration", 0) < MAX_REVISIONS
        )

    out = {"evidence_report": report, "confidence": confidence, "need_revision": need_revision}
    if errors:
        out["error_log"] = errors
    return out


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

WRITER_PROMPT = """You are a research writer. Write a markdown brief on the topic: {topic}.

Use ONLY the claims and sources provided below. For each claim, cite the source URL inline as [Source: url], one URL per bracket. Group claims by query theme. If confidence is below 0.5, start the brief with: '{warning}' Do not invent facts. Only include claims marked 'strong' or 'weak'. Skip 'unverified' claims entirely.

Format:
- A level-1 title (# ...), then one ## section per theme with bullet points.
- Mark weakly supported claims with "(weak evidence)".
- End with a ## Confidence section that states the score and what it means.

Confidence: {confidence:.2f}

Claims (JSON):
{claims}

Sources by query (JSON):
{sources}"""

_URL_RE = re.compile(r"https?://[^\s,()\[\]<>]+")


def find_unknown_citations(brief: str, known_urls: set[str]) -> list[str]:
    """URLs in the brief that never appeared in the search results.

    Scans every URL, not just ``[Source: url]`` blocks, since the model also
    writes combined citations and bare links.
    """
    cited = dict.fromkeys(u.rstrip(".;:") for u in _URL_RE.findall(brief))
    return [u for u in cited if u not in known_urls]


def _fallback_brief(state: ResearchState) -> str:
    """Template brief with no synthesis: topic, queries tried, raw sources."""
    lines = []
    if state.get("confidence", 0.0) < LOW_CONFIDENCE:
        lines += [INSUFFICIENT_EVIDENCE_WARNING, ""]
    lines += [
        f"# Research brief: {state['topic']}",
        "",
        "_No verified claims could be synthesized; listing raw sources instead._",
        "",
        "## Queries attempted",
    ]
    lines += [f"- {q}" for q in state.get("queries", [])] or ["- (none)"]
    lines += ["", "## Sources"]
    sources = [r for rs in (state.get("search_results") or {}).values() for r in rs]
    unique = {r["url"]: r for r in sources}.values()
    lines += [f"- [{r['title'] or r['url']}]({r['url']})" for r in unique] or ["- (none)"]
    return "\n".join(lines)


def writer_node(state: ResearchState) -> dict:
    """Write the final markdown brief with inline citations.

    Input:  ``topic``, ``evidence_report``, ``search_results``, ``confidence``.
    Output: ``{"brief": str}``.

    Only "strong" and "weak" claims reach the LLM, each with the source URLs
    the critic matched it to. Two rules are enforced in code rather than
    trusted to the prompt: the low-confidence warning is prepended if the
    model left it out, and any cited URL not in the search results is logged.

    If no claim survived verification, or the LLM call fails, a template brief
    listing the queries and raw source URLs is returned instead.
    """
    confidence = state.get("confidence", 0.0)
    claims = {}
    for query, r in (state.get("evidence_report") or {}).items():
        usable = [
            {"text": c["text"], "strength": c["strength"], "sources": c["sources"]}
            for c in r.get("claims", [])
            if c["strength"] in ("strong", "weak")
        ]
        if usable:
            claims[query] = usable
    if not claims:
        return {"brief": _fallback_brief(state)}

    search_results = state.get("search_results") or {}
    sources = {
        q: [{"title": r["title"], "url": r["url"]} for r in search_results.get(q, [])]
        for q in claims
    }
    prompt = WRITER_PROMPT.format(
        topic=state["topic"],
        warning=INSUFFICIENT_EVIDENCE_WARNING,
        confidence=confidence,
        claims=json.dumps(claims, indent=2, ensure_ascii=False),
        sources=json.dumps(sources, indent=2, ensure_ascii=False),
    )

    try:
        brief = _llm(temperature=0.3).invoke(prompt).text.strip()
        if not brief:
            raise ValueError("empty response")
    except Exception as e:
        return {"brief": _fallback_brief(state), "error_log": [f"writer failed: {e}"]}

    if confidence < LOW_CONFIDENCE and not brief.startswith(INSUFFICIENT_EVIDENCE_WARNING):
        brief = f"{INSUFFICIENT_EVIDENCE_WARNING}\n\n{brief}"

    known_urls = {r["url"] for rs in search_results.values() for r in rs}
    unknown = find_unknown_citations(brief, known_urls)
    out = {"brief": brief}
    if unknown:
        out["error_log"] = [f"writer: cited URL not in search results: {u}" for u in unknown]
    return out


if __name__ == "__main__":
    # Windows consoles default to cp1252, which can't print many characters in web content.
    sys.stdout.reconfigure(encoding="utf-8")

    state = {"topic": "2026 Enterprise RAG Adoption Status", "error_log": [], "iteration": 0}
    state.update(planner_node(state))
    print("Queries:", state["queries"])
    state.update(researcher_node(state))
    print("Searched:", list(state["search_results"].keys()))
    state.update(critic_node(state))
    print("Confidence:", state["confidence"])
    state.update(writer_node(state))
    print("\n--- BRIEF ---\n")
    print(state["brief"][:1000])
