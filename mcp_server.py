"""MCP server exposing research tools (Tavily web search) over stdio."""

from dotenv import load_dotenv

load_dotenv()

import json
import os

from mcp.server.fastmcp import FastMCP
from tavily import TavilyClient

MAX_CONTENT_CHARS = 2000

mcp = FastMCP("research-tools")


@mcp.tool()
def search_web(query: str, max_results: int = 5) -> str:
    """Search the web with Tavily. Returns a JSON list of {title, url, content}."""
    try:
        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        response = client.search(query, max_results=max_results)
        results = [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": (r.get("content") or "")[:MAX_CONTENT_CHARS],
            }
            for r in response.get("results", [])
        ]
        return json.dumps(results)
    except Exception as e:
        # Never raise: an exception in a tool crashes the stdio session.
        return json.dumps({"error": str(e)})


if __name__ == "__main__":
    mcp.run(transport="stdio")
