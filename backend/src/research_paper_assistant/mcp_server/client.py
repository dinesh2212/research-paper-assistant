"""HTTP client for the running backend. The MCP server holds no state of its own."""

from typing import Any

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"
API_PREFIX = "/api/v1"


class LibraryError(RuntimeError):
    """The backend refused or failed a request; the message is safe to show to the user."""


class LibraryClient:
    """Read-only calls to the paper library API."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_URL,
        timeout_seconds: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + API_PREFIX,
            timeout=timeout_seconds,
            transport=transport,
            headers={"Accept": "application/json"},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = await self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise LibraryError("The paper library did not respond in time; try again.") from exc
        except httpx.HTTPError as exc:
            raise LibraryError(
                "Cannot reach the paper library. Start the Research Paper Assistant backend "
                f"({self._client.base_url}) and try again."
            ) from exc
        if response.is_success:
            try:
                return response.json()
            except ValueError as exc:
                raise LibraryError(
                    "The paper library returned invalid JSON; check the backend."
                ) from exc
        try:
            body = response.json()
            detail = body.get("detail") if isinstance(body, dict) else None
        except ValueError:
            detail = None
        if not isinstance(detail, str):
            detail = f"The paper library returned HTTP {response.status_code}."
        raise LibraryError(detail)

    async def list_papers(self) -> list[dict[str, Any]]:
        papers: list[dict[str, Any]] = await self._request("GET", "/papers")
        return papers

    async def ready_paper_ids(self) -> list[str]:
        return [
            str(paper["id"]) for paper in await self.list_papers() if paper["status"] == "ready"
        ]

    async def search(self, query: str, paper_ids: list[str], k: int) -> dict[str, Any]:
        body = {"question": query, "paper_ids": paper_ids, "limit": k}
        result: dict[str, Any] = await self._request("POST", "/search", json=body)
        return result

    async def page(self, paper_id: str, page_number: int) -> dict[str, Any]:
        result: dict[str, Any] = await self._request(
            "GET", f"/papers/{paper_id}/pages/{page_number}"
        )
        return result

    async def answer(self, question: str, paper_ids: list[str]) -> dict[str, Any]:
        body = {"question": question, "paper_ids": paper_ids, "limit": 8}
        result: dict[str, Any] = await self._request("POST", "/answers", json=body)
        return result
