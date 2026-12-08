"""Deterministic verification logic. No network, no LLM."""

import agents
from agents import aggregate_strength, classify, critic_node, key_terms, verify_claim

SOURCES = [
    {"title": "A", "url": "http://a", "content": "LangGraph is a framework for building stateful agents."},
    {"title": "B", "url": "http://b", "content": "It models workflows with a StateGraph and conditional edges."},
]


def test_key_terms_filters_stopwords_short_tokens_and_numbers():
    assert key_terms("The LangGraph framework, released in 2024, is for agents.") == [
        "langgraph", "framework", "released", "agents",
    ]


def test_key_terms_dedupes_case_insensitively():
    assert key_terms("Agents agents AGENTS") == ["agents"]


def test_classify_thresholds():
    assert classify(0.7) == "strong"
    assert classify(0.69) == "weak"
    assert classify(0.3) == "weak"
    assert classify(0.29) == "unverified"


def test_aggregate_majority_and_conservative_tie():
    assert aggregate_strength(["strong", "strong", "weak"]) == "strong"
    assert aggregate_strength(["strong", "weak"]) == "weak"
    assert aggregate_strength([]) == "unverified"


def test_supported_claim_is_strong_and_cites_best_source():
    result = verify_claim("LangGraph is a framework for building stateful agents.", SOURCES)
    assert result["strength"] == "strong"
    assert result["sources"][0] == "http://a"


def test_terms_can_match_across_sources():
    result = verify_claim("LangGraph supports conditional edges.", SOURCES)
    # "supports" appears nowhere; langgraph/conditional/edges do.
    assert result["match_ratio"] == 0.75
    assert result["strength"] == "strong"


def test_invented_claim_is_unverified():
    result = verify_claim("Microsoft acquired the company for billions.", SOURCES)
    assert result["strength"] == "unverified"
    assert result["sources"] == []


def test_critic_node_scores_confidence_and_requests_revision(monkeypatch):
    monkeypatch.setattr(agents, "_extract_claims", lambda q, c: [
        "LangGraph is a framework for building stateful agents.",
        "Microsoft acquired the company for billions.",
    ])
    out = critic_node({"search_results": {"q": SOURCES}, "iteration": 0})
    assert out["confidence"] == 0.5
    assert out["need_revision"] is True
    assert out["evidence_report"]["q"]["evidence_strength"] == "unverified"


def test_critic_respects_revision_cap(monkeypatch):
    monkeypatch.setattr(agents, "_extract_claims", lambda q, c: ["Microsoft acquired it."])
    out = critic_node({"search_results": {"q": SOURCES}, "iteration": 2})
    assert out["need_revision"] is False


def test_critic_reuses_cached_report(monkeypatch):
    def fail(q, c):
        raise AssertionError("should not re-extract a cached query")

    monkeypatch.setattr(agents, "_extract_claims", fail)
    cached = {"claims": [{"text": "x", "strength": "strong", "match_ratio": 1.0, "sources": []}],
              "evidence_strength": "strong"}
    out = critic_node({"search_results": {"q": SOURCES}, "evidence_report": {"q": cached}, "iteration": 1})
    assert out["evidence_report"]["q"] is cached
    assert out["confidence"] == 1.0


def test_extraction_failure_marks_query_unverified(monkeypatch):
    def boom(q, c):
        raise RuntimeError("quota exceeded")

    monkeypatch.setattr(agents, "_extract_claims", boom)
    out = critic_node({"search_results": {"q": SOURCES}, "iteration": 0})
    assert out["evidence_report"]["q"]["evidence_strength"] == "unverified"
    assert out["confidence"] == 0.0
    assert out["need_revision"] is True
    assert "quota exceeded" in out["error_log"][0]
