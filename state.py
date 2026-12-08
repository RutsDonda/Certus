"""Shared state contract between all LangGraph nodes.

Every node in the research graph reads from and writes partial updates to
``ResearchState``. Fields are overwritten on update, except ``error_log``,
which is reduced with ``operator.add`` so errors accumulate across nodes.
"""

import operator
from typing import Annotated, TypedDict


class ResearchState(TypedDict):
    topic: str
    queries: list[str]
    # query -> [{title, url, content}, ...]
    search_results: dict[str, list[dict]]
    # query -> {claims: list[dict], evidence_strength: str}
    evidence_report: dict
    # 0.0 to 1.0
    confidence: float
    brief: str
    iteration: int
    error_log: Annotated[list[str], operator.add]
    need_revision: bool
    abort: bool
