"""Smoke-test the MCP server against the running backend, as a desktop app would.

Starts ``rpa-mcp`` over stdio, lists its tools and papers, then searches the first
ready paper and reads one page. Needs the backend running (default
http://127.0.0.1:8000; pass --api-url otherwise).

    uv run python scripts/smoke_mcp.py "What is the main result?"
"""

import argparse
import asyncio
import sys
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import CallToolResult, TextContent


def text_of(result: CallToolResult) -> str:
    return " ".join(block.text for block in result.content if isinstance(block, TextContent))


class SmokeError(Exception):
    pass


def structured(result: CallToolResult, name: str) -> Any:
    if result.isError or result.structuredContent is None:
        raise SmokeError(f"{name} failed: {text_of(result)}")
    return result.structuredContent


async def run(query: str, api_url: str, ask: bool) -> str | None:
    """Return None on success, or the reason the smoke test failed."""

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "research_paper_assistant.mcp_server.server", "--api-url", api_url],
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        try:
            await check(session, query, ask)
        except SmokeError as exc:
            # Reported after the session closes, so the error is not wrapped in a task group.
            return str(exc)
    return None


async def check(session: ClientSession, query: str, ask: bool) -> None:
    info = await session.initialize()
    print(f"Connected to {info.serverInfo.name}")
    tools = (await session.list_tools()).tools
    print("Tools:", ", ".join(tool.name for tool in tools))

    papers = structured(await session.call_tool("list_papers", {}), "list_papers")["result"]
    ready = [paper for paper in papers if paper["status"] == "ready"]
    print(f"Papers: {len(papers)} in the library, {len(ready)} ready")
    if not ready:
        raise SmokeError("Upload a paper and wait until it is ready.")
    paper = ready[0]
    print(f"Using: {paper['title']}")

    found = structured(
        await session.call_tool(
            "search_papers", {"query": query, "paper_ids": [paper["id"]], "k": 3}
        ),
        "search_papers",
    )
    for passage in found["passages"]:
        snippet = " ".join(passage["text"].split())[:160]
        print(f"  [{passage['citation']}] page {passage['page']}: {snippet}…")

    page_number = found["passages"][0]["page"] if found["passages"] else 1
    page = structured(
        await session.call_tool("get_page", {"paper_id": paper["id"], "page": page_number}),
        "get_page",
    )
    print(f"get_page {page_number}: {len(page['text'])} characters")

    if ask:
        answer = structured(
            await session.call_tool("ask_papers", {"question": query, "paper_ids": [paper["id"]]}),
            "ask_papers",
        )
        print("Answer:", answer["answer"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", nargs="?", default="What is the main contribution?")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--ask", action="store_true", help="also call ask_papers (slower)")
    args = parser.parse_args()
    problem = asyncio.run(run(args.query, args.api_url, args.ask))
    if problem:
        sys.exit(f"MCP smoke test failed: {problem}")
    print("MCP smoke test passed.")


if __name__ == "__main__":
    main()
