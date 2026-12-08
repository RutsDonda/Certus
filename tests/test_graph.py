"""Graph routing and loop termination, with all agent nodes stubbed."""

from graph import RECURSION_LIMIT, build_graph, increment_iteration, initial_state, route_after_critic


def test_route_after_critic():
    assert route_after_critic({"abort": True, "need_revision": True, "iteration": 0}) == "writer"
    assert route_after_critic({"need_revision": True, "iteration": 0}) == "increment_iteration"
    assert route_after_critic({"need_revision": True, "iteration": 2}) == "writer"
    assert route_after_critic({"need_revision": False, "iteration": 0}) == "writer"


def test_increment_iteration():
    assert increment_iteration({"iteration": 1}) == {"iteration": 2}


def run_stubbed(critic):
    calls = []

    def node(name, update):
        def fn(state):
            calls.append(name)
            return update(state) if callable(update) else update
        return fn

    graph = build_graph(
        planner=node("planner", {"queries": ["q"]}),
        researcher=node("researcher", {"search_results": {"q": []}}),
        critic=node("critic", critic),
        writer=node("writer", {"brief": "done"}),
    )
    final = graph.invoke(initial_state("t"), config={"recursion_limit": RECURSION_LIMIT})
    return final, calls


def test_always_weak_evidence_stops_after_two_revisions():
    # Critic that never stops asking for revision: the cap must end the loop.
    final, calls = run_stubbed({"need_revision": True, "confidence": 0.1, "error_log": ["weak"]})
    assert final["iteration"] == 2
    assert calls.count("planner") == 3
    assert calls[-1] == "writer"
    assert final["error_log"] == ["weak"] * 3  # operator.add reducer accumulates


def test_strong_evidence_goes_straight_to_writer():
    final, calls = run_stubbed({"need_revision": False, "confidence": 0.9})
    assert calls == ["planner", "researcher", "critic", "writer"]
    assert final["brief"] == "done"
