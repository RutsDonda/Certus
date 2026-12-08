# VeriBrief

**A multi-agent research system that writes cited briefs and checks its own claims against the sources.**

LangGraph orchestrates four agents. Web search goes through an MCP server (Tavily), the LLM is Gemini, and every LLM and tool call is traced in LangSmith. The key design choice is that **claims are verified by deterministic string matching against the source text, not by asking the LLM whether it agrees with itself.**

## What it solves

LLM research summaries are fluent, but you can't tell which sentences are backed by a source and which are invented. VeriBrief turns a topic into a markdown brief where:

- every claim was extracted from retrieved sources and scored `strong`, `weak` or `unverified` by how much of it actually appears in that source text,
- unverified claims never reach the final brief,
- each claim carries an inline citation, and any cited URL that wasn't in the search results is flagged,
- the brief carries a confidence score and opens with an explicit warning when evidence is thin.

## Architecture

```mermaid
graph TD
    START([start]) --> planner
    planner --> researcher
    researcher --> critic
    critic -. "need_revision and iteration < 2" .-> increment_iteration
    critic -. "done or abort" .-> writer
    increment_iteration --> planner
    writer --> END([end])
    researcher <-->|MCP stdio| mcp[mcp_server.py: search_web → Tavily]
```

| Node | Role | LLM? |
|---|---|---|
| **planner** | Splits the topic into 3-5 complementary queries (background, current state, key players, challenges, outlook). On a revision pass it targets the facets that came back weak. | Gemini, structured output |
| **researcher** | Runs every query through **one** MCP session to the `search_web` tool, checks the result schema, and merges results across passes. | No |
| **critic** | Extracts 3-5 atomic claims per query (LLM), then **verifies each claim against the raw source text with keyword matching** (no LLM). Computes confidence and decides whether to revise. | Extraction only |
| **increment_iteration** | Bookkeeping only: `iteration += 1`. | No |
| **writer** | Writes the brief from strong/weak claims only, with inline citations. Code enforces the low-confidence warning and the citation check. | Gemini |

All nodes share one typed contract, `ResearchState` ([state.py](state.py)). `error_log` uses an `operator.add` reducer, so errors from every node accumulate instead of overwriting each other.

### Failure recovery

| Failure | Behavior |
|---|---|
| A search fails or returns malformed results | Logged, skipped, and the other queries continue |
| **>50% of queries fail** (or the MCP server won't start) | `abort=True`; the graph skips revision and goes to the writer, which returns a template brief listing the queries tried and the raw sources |
| Claim extraction fails for a query | That query is marked `unverified`; the node does not crash |
| Planner or writer LLM call fails | Falls back (the topic becomes the only query, or a template brief is used) and the error is logged |
| Structured output is malformed | Retried once (`.with_retry`) |
| Evidence stays weak forever | Revision loop is capped at **2**; `recursion_limit=15` is a backstop |
| MCP tool exception | The server returns `{"error": ...}` instead of raising, because an exception would kill the stdio session |

### Why iteration increment is a separate node

The critic answers one question: *is the evidence good enough?* Incrementing a counter is bookkeeping. Keeping the two apart means `route_after_critic` is a pure function of state, each node can be unit-tested alone, and the loop cap lives in one obvious place.

## How to run

```bash
python -m venv venv && venv\Scripts\activate      # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                                # then fill in the keys
```

| Variable | Required | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | yes | Gemini |
| `TAVILY_API_KEY` | yes | Web search behind the MCP server |
| `GEMINI_MODEL` | no | Defaults to `gemini-2.5-flash` |
| `LANGSMITH_API_KEY`, `LANGSMITH_TRACING=true`, `LANGSMITH_PROJECT` | no | Tracing |

Verify in this order. Each step depends on the previous one.

```bash
pytest                       # 24 offline tests: verification logic, routing, failure semantics (no keys needed)
python test_mcp.py           # MCP server + Tavily return real results
python agents.py             # the four nodes run in sequence
python graph.py "your topic" # full graph with the revision loop
python evaluate.py           # benchmark: writes benchmark.json, then eval_results.json
streamlit run app.py         # UI with live progress and an evidence explorer
uvicorn api:app --reload     # REST API: POST /research, GET /health
```

```bash
curl -X POST localhost:8000/research -H "Content-Type: application/json" \
     -d '{"topic": "MCP protocol overview"}'
```

## Evaluation

`evaluate.py` runs the whole graph on each topic in `benchmark.json`. Each entry lists claims a good brief should contain and false claims it must not contain.

| Metric | Definition | How to read it |
|---|---|---|
| **Task Success Rate** | Share of topics with hit rate = 1.0 **and** hallucination rate = 0.0 | The headline number: did the brief get everything right and nothing wrong? |
| **Hit Rate** | Expected claims present ÷ expected claims | Coverage. Low means the planner's queries or the search missed a facet. |
| **Hallucination Rate** | Known-false claims present ÷ known-false claims | Should be 0. Anything above 0 means a false claim got past the critic. |
| **Average Turns** | Research passes (revisions + 1) | 1.0 means the first pass was good enough. Higher means the revision loop is doing work, at extra cost. |
| **Average Tokens / Cost** | Tokens from LangChain usage callbacks; USD when the model's price is known | Cost per brief. Set `GEMINI_PRICE_PER_MTOK="in,out"` for models not in the table. |

Whether a brief *asserts* a claim is decided by a separate **LLM judge**. Keyword overlap gave false positives: a brief saying MCP was "created at Anthropic", with Google mentioned in another sentence, matched "MCP was created by Google". If the judge call fails, a stricter per-sentence keyword match is used, and each result records which method was used. Each brief is saved in `eval_results.json`, so every verdict can be audited.

> Run `python evaluate.py` and copy your numbers here. Results vary between runs because search results and model output aren't deterministic.

## Engineering trade-offs

**Why MCP instead of calling Tavily directly.** The search tool is a separate process behind a standard protocol. The agents don't know Tavily exists, so swapping the search provider or adding tools (a PDF reader, an internal wiki) means no agent code changes. The server is tested on its own (`test_mcp.py`), and the same server can be used by other MCP clients such as Claude Desktop or IDEs. The cost is process-spawn latency, which is why the researcher opens **one** session per batch rather than one per query.

**Why the critic cross-references sources instead of asking the LLM.** If you ask a model "is this claim supported?", it tends to say yes, because it can hallucinate agreement just as easily as it hallucinates facts. So the LLM does what it's good at (pulling atomic claims out of text), and verification is plain string matching against the retrieved content. That's deterministic, reproducible, free, and auditable: every claim stores its `match_ratio` and the source URLs that matched it.

**Why the loop cap is 2.** Each revision is a full plan → search → verify cycle, roughly another set of searches and LLM calls. Past two revisions, extra queries mostly return the same sources, so returns diminish. The cap bounds worst-case cost and latency. Results are cached across passes: queries already searched aren't searched again, and verified queries aren't re-extracted.

## Known limitations

- **Coverage bias from Tavily.** The system only knows what the search engine returns. SEO-heavy and recent content is over-represented, and paywalled sources are missing.
- **String matching has false negatives on paraphrase.** A claim that is correct but reworded ("revenue rose" vs "sales increased") can score `weak`. The extractor is told to keep the source's wording, which reduces but doesn't remove this.
- **String matching is lenient on relations.** Terms are matched independently, so a claim that recombines real terms in a false way can still score `strong`. Because claims are extracted from the sources, confidence tends to run high (often 1.0). It's a grounding signal, not proof of truth.
- **Text-only sources.** No PDFs, tables, images or video transcripts.
- **Model aliasing.** Google may serve a different model than the one requested. The evaluator reports the model name the API actually returned.

## Deployment

`api.py` is a stateless FastAPI app that's ready for Render, Railway or Fly.io: start command `uvicorn api:app --host 0.0.0.0 --port $PORT`, with the keys set as environment variables. The endpoint is a plain `def`, so FastAPI runs it in a worker thread and the MCP client's `asyncio.run()` doesn't collide with uvicorn's event loop. The Streamlit sidebar shows the LangSmith project, where each run appears as a nested trace (graph → node → LLM / `mcp.search_web` spans).

## Project layout

```
state.py          ResearchState: the contract shared by all nodes
mcp_server.py     MCP server exposing search_web (Tavily) over stdio
agents.py         planner, researcher (MCP client), critic, writer
graph.py          LangGraph wiring, routing, run_research / stream_research
evaluate.py       benchmark runner and LLM-judged scoring
app.py            Streamlit UI
api.py            FastAPI service
test_mcp.py       live smoke test for the MCP server
tests/            offline unit tests (pytest)
```
