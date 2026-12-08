"""Streamlit UI for the research pipeline. Run: streamlit run app.py"""

from dotenv import load_dotenv

load_dotenv()

import os

import streamlit as st

from graph import stream_research

ENV_KEYS = [
    "GOOGLE_API_KEY",
    "TAVILY_API_KEY",
    "LANGSMITH_API_KEY",
    "LANGSMITH_TRACING",
    "LANGSMITH_PROJECT",
]
STRENGTH_ICON = {"strong": "🟢", "weak": "🟡", "unverified": "🔴"}


def describe_step(node: str, state: dict) -> str:
    """One progress line for a node that just finished."""
    if node == "planner":
        return f"Planned {len(state['queries'])} queries"
    if node == "researcher":
        return f"Searched web: results for {len(state['search_results'])} queries"
    if node == "critic":
        return f"Validated claims: confidence {state['confidence']:.2f}"
    if node == "increment_iteration":
        return f"Evidence too weak, starting revision {state['iteration']}"
    if node == "writer":
        return "Wrote brief"
    return node


st.set_page_config(page_title="VeriBrief", page_icon="🔎", layout="wide")

with st.sidebar:
    st.header("VeriBrief")
    project = os.getenv("LANGSMITH_PROJECT", "research-agent")
    st.info(f"Traces available in LangSmith (project: {project})")
    st.subheader("Environment")
    for key in ENV_KEYS:
        st.write(("✅ " if os.getenv(key) else "❌ ") + f"`{key}`")

st.title("Multi-Agent Research Brief Generator")
st.caption("Planner → Researcher (MCP + Tavily) → Critic (source-verified claims) → Writer")

topic = st.text_input("Topic", value="2026 Enterprise RAG Adoption Status")

if st.button("Generate Brief", type="primary", disabled=not topic.strip()):
    final = None
    with st.status("Researching...", expanded=True) as status:
        status.write("Planning queries...")
        try:
            for node, state in stream_research(topic.strip()):
                status.write(f"✓ {describe_step(node, state)}")
                final = state
            status.update(label="Done", state="complete", expanded=False)
        except Exception as e:
            status.update(label="Failed", state="error")
            st.error(f"Research failed: {type(e).__name__}: {e}")
    st.session_state["result"] = final

result = st.session_state.get("result")
if result:
    c1, c2, c3 = st.columns(3)
    c1.metric("Confidence", f"{result['confidence']:.2f}")
    c2.metric("Iterations", result["iteration"])
    c3.metric("Sources", sum(len(r) for r in result["search_results"].values()))

    brief_tab, evidence_tab = st.tabs(["Brief", "Evidence"])
    with brief_tab:
        st.markdown(result["brief"])
        st.download_button("Download .md", result["brief"], file_name="brief.md")
    with evidence_tab:
        for query, report in result["evidence_report"].items():
            icon = STRENGTH_ICON.get(report["evidence_strength"], "")
            with st.expander(f"{icon} {query}"):
                if report.get("error"):
                    st.warning(report["error"])
                for claim in report["claims"]:
                    st.markdown(
                        f"{STRENGTH_ICON[claim['strength']]} **{claim['strength']}** "
                        f"({claim['match_ratio']:.0%} of key terms in sources): {claim['text']}"
                    )
                    for url in claim["sources"]:
                        st.caption(url)

    if result["error_log"]:
        with st.expander(f"Errors ({len(result['error_log'])})"):
            for err in result["error_log"]:
                st.code(err, language=None)
