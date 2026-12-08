"""Researcher failure semantics and writer guardrails, with MCP and LLM stubbed."""

from types import SimpleNamespace

import agents
from agents import INSUFFICIENT_EVIDENCE_WARNING, find_unknown_citations, researcher_node, writer_node

RESULT = [{"title": "T", "url": "http://a", "content": "text"}]


def stub_searches(monkeypatch, succeed: set[str]):
    async def fake(queries):
        return {q: RESULT for q in queries if q in succeed}, [f"{q} failed" for q in queries if q not in succeed]

    monkeypatch.setattr(agents, "_run_searches", fake)


def test_researcher_aborts_when_majority_fails(monkeypatch):
    stub_searches(monkeypatch, succeed={"a"})
    out = researcher_node({"queries": ["a", "b", "c"]})
    assert out["abort"] is True
    assert list(out["search_results"]) == ["a"]


def test_researcher_exactly_half_failing_does_not_abort(monkeypatch):
    stub_searches(monkeypatch, succeed={"a", "b"})
    out = researcher_node({"queries": ["a", "b", "c", "d"]})
    assert out["abort"] is False


def test_researcher_skips_already_searched_and_merges(monkeypatch):
    searched = []

    async def fake(queries):
        searched.extend(queries)
        return {q: RESULT for q in queries}, []

    monkeypatch.setattr(agents, "_run_searches", fake)
    out = researcher_node({"queries": ["old", "new"], "search_results": {"old": RESULT}})
    assert searched == ["new"]
    assert set(out["search_results"]) == {"old", "new"}


def test_researcher_session_crash_aborts(monkeypatch):
    async def crash(queries):
        raise OSError("server failed to start")

    monkeypatch.setattr(agents, "_run_searches", crash)
    out = researcher_node({"queries": ["a"]})
    assert out["abort"] is True
    assert "server failed to start" in out["error_log"][0]


def test_find_unknown_citations():
    brief = "- fact [Source: http://a]\n- other [Source: http://made-up]"
    assert find_unknown_citations(brief, {"http://a"}) == ["http://made-up"]


def test_find_unknown_citations_in_combined_brackets_and_bare_links():
    brief = "- fact [Source: http://a, Source: http://fake]. Also [http://bare]."
    assert find_unknown_citations(brief, {"http://a"}) == ["http://fake", "http://bare"]


def _state(strength: str, confidence: float) -> dict:
    return {
        "topic": "t",
        "queries": ["q"],
        "search_results": {"q": RESULT},
        "evidence_report": {"q": {"claims": [
            {"text": "c", "strength": strength, "match_ratio": 1.0, "sources": ["http://a"]}
        ], "evidence_strength": strength}},
        "confidence": confidence,
    }


def stub_llm(monkeypatch, text: str):
    fake = SimpleNamespace(invoke=lambda prompt: SimpleNamespace(text=text))
    monkeypatch.setattr(agents, "_llm", lambda temperature=0.0: fake)


def test_writer_enforces_low_confidence_warning(monkeypatch):
    stub_llm(monkeypatch, "# Brief\n- c [Source: http://a]")
    out = writer_node(_state("weak", 0.2))
    assert out["brief"].startswith(INSUFFICIENT_EVIDENCE_WARNING)
    assert "error_log" not in out


def test_writer_logs_hallucinated_citation(monkeypatch):
    stub_llm(monkeypatch, "# Brief\n- c [Source: http://invented]")
    out = writer_node(_state("strong", 0.9))
    assert out["error_log"] == ["writer: cited URL not in search results: http://invented"]


def test_writer_falls_back_without_usable_claims(monkeypatch):
    def no_llm(temperature=0.0):
        raise AssertionError("LLM should not be called")

    monkeypatch.setattr(agents, "_llm", no_llm)
    out = writer_node(_state("unverified", 0.0))
    assert out["brief"].startswith(INSUFFICIENT_EVIDENCE_WARNING)
    assert "http://a" in out["brief"]
