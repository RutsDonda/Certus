"""HTTP API for the research pipeline.

Run: uvicorn api:app --reload --host 0.0.0.0 --port 8000
"""

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from graph import run_research

app = FastAPI(title="VeriBrief Research API", version="1.0.0")


class ResearchRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)


class ResearchResponse(BaseModel):
    brief: str
    confidence: float
    iterations: int
    error_log: list[str]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# Plain `def`, not `async def`: FastAPI runs it in a worker thread, so the
# asyncio.run() inside researcher_node gets its own event loop instead of
# colliding with uvicorn's.
@app.post("/research", response_model=ResearchResponse)
def research(req: ResearchRequest) -> ResearchResponse:
    try:
        state = run_research(req.topic.strip())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"research failed: {type(e).__name__}: {e}")
    return ResearchResponse(
        brief=state["brief"],
        confidence=state["confidence"],
        iterations=state["iteration"],
        error_log=state["error_log"],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
