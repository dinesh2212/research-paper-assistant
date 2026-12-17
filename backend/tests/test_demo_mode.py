"""Public demo: a read-only library, the web app's config and the demo loader (Upgrade H)."""

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from research_paper_assistant import demo_library
from research_paper_assistant.core.config import Settings
from research_paper_assistant.main import create_app
from research_paper_assistant.services.papers import PaperService

from tests.conftest import StubHealthChecker
from tests.test_papers_api import make_pdf, upload_pdf


def demo_settings(settings: Settings, **overrides: Any) -> Settings:
    return Settings(**{**settings.model_dump(), "demo_mode": True, **overrides})


@pytest.fixture
async def demo_client(
    settings: Settings, paper_service: PaperService
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        settings=demo_settings(settings, admin_token="admin-secret"),
        health_checker=StubHealthChecker(),
        paper_service=paper_service,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


async def test_visitors_cannot_change_the_demo_library(demo_client: httpx.AsyncClient) -> None:
    upload = await upload_pdf(demo_client)
    assert upload.status_code == 403
    assert "fixed paper library" in upload.json()["detail"]

    paper_id = "00000000-0000-0000-0000-000000000001"
    assert (await demo_client.delete(f"/api/v1/papers/{paper_id}")).status_code == 403
    assert (await demo_client.post(f"/api/v1/papers/{paper_id}/retry")).status_code == 403
    assert (await demo_client.get("/api/v1/metrics/requests")).status_code == 403


@pytest.mark.parametrize(
    "header", ["Bearer wrong", "admin-secret", "Basic admin-secret", "Bearer ", ""]
)
async def test_wrong_or_missing_admin_token_is_refused(
    demo_client: httpx.AsyncClient, header: str
) -> None:
    response = await demo_client.post(
        "/api/v1/papers",
        headers={"Authorization": header} if header else {},
        files={"file": ("p.pdf", make_pdf(), "application/pdf")},
    )
    assert response.status_code == 403


async def test_admin_token_can_load_and_remove_papers(demo_client: httpx.AsyncClient) -> None:
    admin = {"Authorization": "Bearer admin-secret"}
    upload = await demo_client.post(
        "/api/v1/papers",
        headers=admin,
        files={"file": ("p.pdf", make_pdf(), "application/pdf")},
    )
    assert upload.status_code == 201
    paper_id = upload.json()["id"]
    listed = await demo_client.get("/api/v1/papers")
    assert [paper["id"] for paper in listed.json()] == [paper_id]
    assert (await demo_client.get(f"/api/v1/papers/{paper_id}")).status_code == 200
    deleted = await demo_client.delete(f"/api/v1/papers/{paper_id}", headers=admin)
    assert deleted.status_code == 204


async def test_demo_without_an_admin_token_is_fully_read_only(
    settings: Settings, paper_service: PaperService
) -> None:
    app = create_app(
        settings=demo_settings(settings),
        health_checker=StubHealthChecker(),
        paper_service=paper_service,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/papers",
            headers={"Authorization": "Bearer "},
            files={"file": ("p.pdf", make_pdf(), "application/pdf")},
        )
    assert response.status_code == 403


async def test_local_mode_keeps_uploads_open(client: httpx.AsyncClient) -> None:
    assert (await upload_pdf(client)).status_code == 201
    assert (await client.get("/api/v1/metrics/requests")).status_code != 403


async def test_config_tells_the_web_app_what_to_show(
    client: httpx.AsyncClient, demo_client: httpx.AsyncClient
) -> None:
    local = (await client.get("/api/v1/config")).json()
    assert local == {
        "demo_mode": False,
        "library_editable": True,
        "model_provider": "ollama",
        "generation_model": "gemma4:12b",
        # These tests inject services, so the arXiv finder is not built.
        "arxiv_finder": False,
        "arxiv_max_per_load": 10,
    }
    demo = (await demo_client.get("/api/v1/config")).json()
    assert demo["demo_mode"] is True and demo["library_editable"] is False
    assert demo["arxiv_max_per_load"] == 5
    assert "admin" not in str(demo)


def test_admin_token_is_not_shown_in_settings_repr(settings: Settings) -> None:
    assert "admin-secret" not in repr(demo_settings(settings, admin_token="admin-secret"))


# Demo loader


def abs_page(licence: str) -> str:
    return f'<html><a href="{licence}">view license</a></html>'


class FakeWeb:
    """arXiv pages and PDFs plus the app's paper API."""

    def __init__(self, licences: dict[str, str], upload_status: int = 201) -> None:
        self.licences = licences
        self.upload_status = upload_status
        self.uploads: list[httpx.Request] = []
        self.downloaded: list[str] = []
        self.polls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.url.host == "arxiv.org" and path.startswith("/abs/"):
            assert "authorization" not in request.headers
            return httpx.Response(200, text=abs_page(self.licences[path[5:]]))
        if request.url.host == "arxiv.org" and path.startswith("/pdf/"):
            self.downloaded.append(path[5:])
            return httpx.Response(200, content=b"%PDF-1.7 fake")
        if path == "/api/v1/papers" and request.method == "POST":
            self.uploads.append(request)
            return httpx.Response(self.upload_status, json={"id": f"id-{len(self.uploads)}"})
        if path.startswith("/api/v1/papers/"):
            self.polls += 1
            return httpx.Response(200, json={"status": "ready" if self.polls > 1 else "queued"})
        return httpx.Response(404)


def run_loader(web: FakeWeb, ids: list[str]) -> list[demo_library.Outcome]:
    pauses: list[float] = []
    with httpx.Client(transport=httpx.MockTransport(web)) as client:
        outcomes = demo_library.load(client, "http://api:8000/", "tok", ids, pauses.append)
    assert pauses and all(seconds >= 3 for seconds in pauses)
    return outcomes


def test_loader_uploads_only_redistributable_papers() -> None:
    web = FakeWeb(
        {
            "2210.03629": "http://creativecommons.org/licenses/by/4.0/",
            "2403.14403": "http://creativecommons.org/publicdomain/zero/1.0/",
            "2312.10997": "http://arxiv.org/licenses/nonexclusive-distrib/1.0/",
            "2410.12837": "http://creativecommons.org/licenses/by-nc-nd/4.0/",
        }
    )
    outcomes = run_loader(web, ["2210.03629", "2403.14403", "2312.10997", "2410.12837"])

    assert [(o.arxiv_id, o.status) for o in outcomes] == [
        ("2210.03629", "loaded"),
        ("2403.14403", "loaded"),
        ("2312.10997", "skipped"),
        ("2410.12837", "skipped"),
    ]
    assert web.downloaded == ["2210.03629", "2403.14403"]
    assert all(r.headers["authorization"] == "Bearer tok" for r in web.uploads)
    assert str(web.uploads[0].url) == "http://api:8000/api/v1/papers"


def test_loader_reports_existing_papers_and_bad_ids() -> None:
    web = FakeWeb({"2210.03629": "https://creativecommons.org/licenses/by/4.0/"}, 409)
    outcomes = run_loader(web, ["not-an-id", "2210.03629"])
    assert [(o.arxiv_id, o.status) for o in outcomes] == [
        ("not-an-id", "failed"),
        ("2210.03629", "exists"),
    ]


def test_default_list_has_no_duplicates_and_valid_ids() -> None:
    assert len(set(demo_library.DEFAULT_PAPERS)) == len(demo_library.DEFAULT_PAPERS)
    assert all(demo_library.ARXIV_ID.match(i) for i in demo_library.DEFAULT_PAPERS)


def test_loader_needs_the_admin_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    assert demo_library.main([]) == 2


def test_retry_failed_requeues_only_failed_papers() -> None:
    retried: list[str] = []
    polls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v1/papers":
            return httpx.Response(
                200,
                json=[
                    {"id": "a", "title": "ReAct", "status": "failed"},
                    {"id": "b", "title": "Self-RAG", "status": "ready"},
                ],
            )
        if path.endswith("/retry"):
            assert request.headers["authorization"] == "Bearer tok"
            retried.append(path)
            return httpx.Response(202, json={})
        polls["n"] += 1
        return httpx.Response(200, json={"status": "ready"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        outcomes = demo_library.retry_failed(client, "http://api", "tok", lambda _: None)

    assert retried == ["/api/v1/papers/a/retry"]
    assert [(o.arxiv_id, o.status) for o in outcomes] == [("ReAct", "loaded")]


def test_indexing_failure_suggests_retry() -> None:
    web = FakeWeb({"2210.03629": "http://creativecommons.org/licenses/by/4.0/"})

    def failing(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.startswith("/api/v1/papers/"):
            return httpx.Response(200, json={"status": "failed"})
        return web(request)

    with httpx.Client(transport=httpx.MockTransport(failing)) as client:
        outcomes = demo_library.load(client, "http://api", "tok", ["2210.03629"], lambda _: None)
    assert outcomes[0].status == "failed" and "--retry-failed" in outcomes[0].detail
