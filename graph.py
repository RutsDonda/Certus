"""LangGraph orchestration: wires the four agent nodes into a state machine.

    START -> planner -> researcher -> critic --(revise)--> increment_iteration -> planner
                                            \\--(done)---> writer -> END
"""

from dotenv import load_dotenv

load_dotenv()

import sys
from collections.abc import Iterator

from langgraph.graph import END, START, StateGraph

from agents import MAX_REVISIONS, critic_node, planner_node, researcher_node, writer_node
from state import ResearchState

# 2 revision cycles x 4 nodes + final planner/researcher/critic/writer = 12 steps.
RECURSION_LIMIT = 15


def increment_iteration(state: ResearchState) -> dict:
    """Bump the revision counter.

    Iteration increment is a separate node because the critic's job is to
    decide whether revision is needed, not to do bookkeeping. Keeping them
    separate makes each node's responsibility clear and testable.
    """
    return {"iteration": state["iteration"] + 1}


def route_after_critic(state: ResearchState) -> str:
    """Choose the next node after the critic.

    The iteration < 2 cap prevents runaway cost: each revision is a full
    plan/search/verify cycle, and after 2 revisions returns diminish.
    On abort we still go to the writer, which falls back to an error brief.
    """
    if state.get("abort"):
        return "writer"
    if state.get("need_revision") and state.get("iteration", 0) < MAX_REVISIONS:
        return "increment_iteration"
    return "writer"


def build_graph(
    planner=planner_node,
    researcher=researcher_node,
    critic=critic_node,
    writer=writer_node,
):
    """Compile the research graph. Nodes are injectable so tests can stub them."""
    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner)
    graph.add_node("researcher", researcher)
    graph.add_node("critic", critic)
    graph.add_node("increment_iteration", increment_iteration)
    graph.add_node("writer", writer)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {"increment_iteration": "increment_iteration", "writer": "writer"},
    )
    graph.add_edge("increment_iteration", "planner")
    graph.add_edge("writer", END)
    return graph.compile()


research_graph = build_graph()


def initial_state(topic: str) -> ResearchState:
    return {
        "topic": topic,
        "queries": [],
        "search_results": {},
        "evidence_report": {},
        "confidence": 0.0,
        "brief": "",
        "iteration": 0,
        "error_log": [],
        "need_revision": False,
        "abort": False,
    }


def run_research(topic: str) -> dict:
    """Run the full pipeline on a topic and return the final state.

    recursion_limit=15 allows 2 full revision cycles
    (planner -> researcher -> critic -> increment, x2) plus the final pass,
    without risk of infinite loops if edges misbehave.
    """
    return research_graph.invoke(
        initial_state(topic), config={"recursion_limit": RECURSION_LIMIT}
    )


def stream_research(topic: str) -> Iterator[tuple[str, dict]]:
    """Like run_research, but yields ``(node_name, state_so_far)`` after each node.

    Used by the UI to show live progress.
    """
    state = initial_state(topic)
    for chunk in research_graph.stream(
        state, config={"recursion_limit": RECURSION_LIMIT}, stream_mode="updates"
    ):
        for node, update in chunk.items():
            update = update or {}
            # error_log uses an operator.add reducer in the graph; mirror it here.
            state = {
                **state,
                **update,
                "error_log": state["error_log"] + update.get("error_log", []),
            }
            yield node, state


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    topic = " ".join(sys.argv[1:]) or "2026 Enterprise RAG Adoption Status"
    result = run_research(topic)
    print("Iterations:", result["iteration"])
    print("Confidence:", result["confidence"])
    print("Errors:", result["error_log"])
    print("\n--- BRIEF ---\n")
    print(result["brief"])
