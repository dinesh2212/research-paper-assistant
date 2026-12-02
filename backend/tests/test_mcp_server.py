"""The MCP server, driven by a real MCP client session against a simulated backend."""

import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult, TextContent
from research_paper_assistant.mcp_server.client import LibraryClient
from research_paper_assistant.mcp_server.server import (
    BearerTokenMiddleware,
    build_server,
    main,
)

READY = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"
PENDING = "33333333-3333-4333-8333-333333333333"
PAPERS = [
    {"id": READY, "title": "Battery study", "status": "ready", "page_count": 12},
    {"id": OTHER, "title": "Water study", "status": "ready", "page_count": 8},
    {"id": PENDING, "title": "New upload", "status": "processing", "page_count": 0},
]


def source(source_id: int, paper_id: str, page: int) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "paper_id": paper_id,
        "paper_title": "Battery study" if paper_id == READY else "Water study",
        "page_number": page,
        "chunk_id": "44444444-4444-4444-8444-444444444444",
        "excerpt": f"Passage {source_id}",
        "score": 0.8,
        "section": "Results",
    }


class FakeBackend:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        body: Any = json.loads(request.content) if request.content else {}
        self.requests.append((request.method, request.url.path, body))
        path = request.url.path.removeprefix("/api/v1")
        if path == "/papers":
            return httpx.Response(200, json=PAPERS)
        if path == "/search":
            if PENDING in body["paper_ids"]:
                return httpx.Response(409, json={"detail": "Paper is processing"})
            sources = [source(i + 1, pid, 3) for i, pid in enumerate(body["paper_ids"])]
            return httpx.Response(200, json={"sources": sources[: body["limit"]]})
        if path == f"/papers/{READY}/pages/2":
            return httpx.Response(
                200,
                json={
                    "paper_id": READY,
                    "paper_title": "Battery study",
                    "page_number": 2,
                    "page_count": 12,
                    "text": "Full page two",
                },
            )
        if path.startswith(f"/papers/{READY}/pages/"):
            return httpx.Response(404, json={"detail": "Page 99 is outside 1-12"})
        if path == "/answers":
            return httpx.Response(
                200,
                json={
                    "answer": "Retention was 91%. [1]",
                    "insufficient_evidence": False,
                    "sources": [source(1, READY, 5)],
                },
            )
        return httpx.Response(500)


@asynccontextmanager
async def connected() -> AsyncIterator[tuple[ClientSession, FakeBackend]]:
    # A context manager, not a fixture: the MCP session's task group must start and
    # stop in the same task, which async fixtures do not guarantee.
    backend = FakeBackend()
    library = LibraryClient("http://backend.test", transport=httpx.MockTransport(backend.handle))
    try:
        async with create_connected_server_and_client_session(build_server(library)) as client:
            yield client, backend
    finally:
        await library.aclose()


def text_of(result: CallToolResult) -> str:
    return " ".join(block.text for block in result.content if isinstance(block, TextContent))


async def test_only_read_only_tools_are_exposed() -> None:
    async with connected() as (client, _):
        tools = (await client.list_tools()).tools
        assert sorted(tool.name for tool in tools) == [
            "ask_papers",
            "get_page",
            "list_papers",
            "search_papers",
        ]
        for tool in tools:
            assert tool.annotations is not None and tool.annotations.readOnlyHint is True
            assert tool.annotations.destructiveHint is False


async def test_list_and_search_default_to_ready_papers() -> None:
    async with connected() as (client, backend):
        listed = await client.call_tool("list_papers", {})
        assert not listed.isError
        assert listed.structuredContent is not None
        papers = listed.structuredContent["result"]
        assert [paper["status"] for paper in papers] == ["ready", "ready", "processing"]
        assert papers[0] == {"id": READY, "title": "Battery study", "status": "ready", "pages": 12}

        found = await client.call_tool("search_papers", {"query": "retention", "k": 2})
        assert not found.isError and found.structuredContent is not None
        assert backend.requests[-1] == (
            "POST",
            "/api/v1/search",
            {"question": "retention", "paper_ids": [READY, OTHER], "limit": 2},
        )
        passages = found.structuredContent["passages"]
        assert [(p["citation"], p["paper_title"], p["page"]) for p in passages] == [
            (1, "Battery study", 3),
            (2, "Water study", 3),
        ]


async def test_page_and_answer_tools() -> None:
    async with connected() as (client, _):
        page = await client.call_tool("get_page", {"paper_id": READY, "page": 2})
        assert page.structuredContent == {
            "paper_id": READY,
            "paper_title": "Battery study",
            "page": 2,
            "page_count": 12,
            "text": "Full page two",
        }
        answer = await client.call_tool(
            "ask_papers", {"question": "What retention?", "paper_ids": [READY]}
        )
        assert answer.structuredContent is not None
        assert answer.structuredContent["answer"] == "Retention was 91%. [1]"
        assert answer.structuredContent["sources"][0]["page"] == 5


async def test_errors_are_reported_to_the_assistant() -> None:
    async with connected() as (client, backend):
        calls: list[tuple[str, dict[str, Any], str]] = [
            ("get_page", {"paper_id": READY, "page": 99}, "outside 1-12"),
            ("get_page", {"paper_id": "P1", "page": 1}, "not a paper id"),
            ("search_papers", {"query": "x", "paper_ids": [PENDING]}, "Paper is processing"),
            ("search_papers", {"query": "x", "paper_ids": [READY] * 21}, "at most 20"),
        ]
        before = len(backend.requests)
        for name, arguments, message in calls:
            result = await client.call_tool(name, arguments)
            assert result.isError and message in text_of(result)
        # Invalid ids and oversized selections never reach the backend.
        assert len(backend.requests) - before == 2


async def test_unreachable_backend_says_how_to_fix_it() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    library = LibraryClient("http://127.0.0.1:9", transport=httpx.MockTransport(refuse))
    try:
        async with create_connected_server_and_client_session(build_server(library)) as client:
            result = await client.call_tool("list_papers", {})
    finally:
        await library.aclose()
    assert result.isError and "Start the Research Paper Assistant backend" in text_of(result)


async def test_bearer_token_guards_the_http_transport() -> None:
    async def ok(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    app = BearerTokenMiddleware(ok, "s3cret")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as http:
        assert (await http.post("/mcp")).status_code == 401
        wrong = await http.post("/mcp", headers={"Authorization": "Bearer nope"})
        assert wrong.status_code == 401 and wrong.headers["www-authenticate"] == "Bearer"
        right = await http.post("/mcp", headers={"Authorization": "Bearer s3cret"})
        assert right.status_code == 200


def test_serving_beyond_this_computer_requires_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCP_AUTH_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        main(["--http", "--host", "0.0.0.0"])


async def test_stdio_entry_point_starts_and_answers() -> None:
    """Start the real server process over stdio, as a desktop app would."""

    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "research_paper_assistant.mcp_server.server",
            "--api-url",
            "http://127.0.0.1:9",
        ],
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        info = await client.initialize()
        assert info.serverInfo.name == "research-paper-assistant"
        assert len((await client.list_tools()).tools) == 4
        result = await client.call_tool("list_papers", {})
    assert result.isError and "Cannot reach the paper library" in text_of(result)


async def test_explicit_empty_selection_does_not_search_the_whole_library() -> None:
    async with connected() as (client, backend):
        result = await client.call_tool("search_papers", {"query": "x", "paper_ids": []})
        assert result.isError and "at least one paper" in text_of(result)
        assert backend.requests == []


async def test_equivalent_uuid_spellings_are_deduplicated() -> None:
    async with connected() as (client, backend):
        result = await client.call_tool(
            "search_papers",
            {
                "query": "x",
                "paper_ids": [READY, READY.replace("-", "")],
            },
        )
        assert not result.isError
        assert backend.requests[-1][2]["paper_ids"] == [READY]


@pytest.mark.parametrize("status,body", [(200, "not JSON"), (502, '["bad gateway"]')])
async def test_bad_backend_responses_are_reported_as_tool_errors(status: int, body: str) -> None:
    library = LibraryClient(
        "http://backend.test",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(status, text=body),
        ),
    )
    try:
        async with create_connected_server_and_client_session(build_server(library)) as client:
            result = await client.call_tool("list_papers", {})
            assert result.isError and "paper library" in text_of(result)
    finally:
        await library.aclose()
