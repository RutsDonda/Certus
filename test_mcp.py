"""Smoke test: spawn mcp_server.py over stdio and call search_web."""

from dotenv import load_dotenv

load_dotenv()

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_PATH = Path(__file__).parent / "mcp_server.py"
REQUIRED_KEYS = {"title", "url", "content"}

# Windows consoles default to cp1252, which can't print many characters in web content.
sys.stdout.reconfigure(encoding="utf-8")


async def main() -> int:
    # sys.executable so the subprocess uses the same venv as this script
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
        cwd=str(SERVER_PATH.parent),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "search_web", {"query": "LangGraph tutorial", "max_results": 3}
            )
            payload = json.loads(result.content[0].text)
            print(json.dumps(payload, indent=2, ensure_ascii=False))

    try:
        assert isinstance(payload, list), f"expected list, got: {payload}"
        assert payload, "no results returned"
        for item in payload:
            assert isinstance(item, dict), f"expected dict, got: {item!r}"
            missing = REQUIRED_KEYS - item.keys()
            assert not missing, f"result missing keys {missing}: {item}"
    except AssertionError as e:
        print(f"FAILED: {e}")
        return 1

    print(f"OK: {len(payload)} results with title/url/content.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
