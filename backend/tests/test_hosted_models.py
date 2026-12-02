"""Hosted (OpenAI-compatible) answers, embeddings, health and settings (Upgrade H)."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError
from research_paper_assistant.core.config import Settings
from research_paper_assistant.db import Database
from research_paper_assistant.main import build_embedder
from research_paper_assistant.schemas.retrieval import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievedSource,
)
from research_paper_assistant.services.answers import AnswerService, build_answer_chain
from research_paper_assistant.services.health import HealthService
from research_paper_assistant.services.indexing import (
    IndexingError,
    OllamaEmbedder,
    OpenAIEmbedder,
)
from research_paper_assistant.services.retrieval import RetrievalService

BASE = "https://llm.example.com/v1beta/openai/"


def hosted(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "model_provider": "openai",
        "openai_base_url": BASE,
        "openai_api_key": "test-key",
        "openai_generation_model": "hosted-chat",
        "openai_embedding_model": "hosted-embed",
        "embedding_dimensions": 3,
    }
    values.update(overrides)
    return Settings(**values)


def completion(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "hosted-chat",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 9, "total_tokens": 59},
        },
    )


@pytest.fixture
def evidence() -> RetrievalResponse:
    paper_id = uuid4()
    return RetrievalResponse(
        question="What changed?",
        paper_ids=[paper_id],
        candidate_count=1,
        sources=[
            RetrievedSource(
                source_id=1,
                paper_id=paper_id,
                paper_title="Battery study",
                page_number=3,
                chunk_id=uuid4(),
                excerpt="Capacity decreased by ten percent.",
                score=0.8,
            )
        ],
    )


# Settings


def test_hosted_mode_requires_address_and_both_models() -> None:
    with pytest.raises(ValidationError, match="OPENAI_BASE_URL, OPENAI_EMBEDDING_MODEL"):
        Settings(_env_file=None, model_provider="openai", openai_generation_model="m")


def test_local_mode_is_the_default_and_unchanged() -> None:
    settings = Settings(_env_file=None)
    assert not settings.hosted_models
    assert settings.generation_model == settings.ollama_generation_model
    assert settings.embedding_model == settings.ollama_embedding_model


def test_hosted_agent_reuses_the_hosted_api_settings() -> None:
    settings = hosted(
        agent_enabled=True, agent_provider="openai", openai_structured_output="json_mode"
    )
    assert settings.generation_model == "hosted-chat"
    assert settings.embedding_model == "hosted-embed"
    assert settings.agent_base_url == BASE
    assert settings.agent_model == "hosted-chat"
    assert settings.agent_api_key is not None
    assert settings.agent_api_key.get_secret_value() == "test-key"
    assert settings.agent_structured_output == "json_mode"


def test_explicit_agent_settings_win_over_the_hosted_defaults() -> None:
    settings = hosted(
        agent_enabled=True,
        agent_provider="openai",
        agent_model="other-model",
        agent_structured_output="json_schema",
        openai_structured_output="json_mode",
    )
    assert settings.agent_model == "other-model"
    assert settings.agent_structured_output == "json_schema"


def test_api_key_is_not_shown_in_settings_repr() -> None:
    assert "test-key" not in repr(hosted())


# Embeddings


async def test_openai_embedder_sends_key_and_orders_vectors_by_index() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [0.0, 1.0, 0.0]},
                    {"object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.0]},
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = build_embedder(hosted(openai_send_dimensions=True), client)
        assert isinstance(embedder, OpenAIEmbedder)
        vectors = await embedder.embed(["first", "second"])

    assert vectors == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert embedder.model == "hosted-embed"
    assert str(seen[0].url) == "https://llm.example.com/v1beta/openai/embeddings"
    assert seen[0].headers["authorization"] == "Bearer test-key"
    assert json.loads(seen[0].content) == {
        "model": "hosted-embed",
        "input": ["first", "second"],
        "dimensions": 3,
    }


async def test_openai_embedder_accepts_replies_without_indexes_in_input_order() -> None:
    # Gemini's OpenAI-compatible API (checked live on 2 Dec 2026) sends no "index".
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"object": "embedding", "embedding": [1.0, 0.0, 0.0]},
                    {"object": "embedding", "embedding": [0.0, 1.0, 0.0]},
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        vectors = await build_embedder(hosted(), client).embed(["first", "second"])
    assert vectors == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


async def test_openai_embedder_reads_gemini_replies_that_drop_index_zero() -> None:
    # Live reply shape from Gemini on 2 Dec 2026: index 0 missing, then 1, 2.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"object": "embedding", "index": 2, "embedding": [0.0, 0.0, 3.0]},
                    {"object": "embedding", "embedding": [1.0, 0.0, 0.0]},
                    {"object": "embedding", "index": 1, "embedding": [0.0, 2.0, 0.0]},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        vectors = await build_embedder(hosted(), client).embed(["a", "b", "c"])
    assert vectors == [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]


async def test_openai_embedder_omits_dimensions_unless_asked() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await build_embedder(hosted(), client).embed(["only"])
    assert "dimensions" not in bodies[0]


@pytest.mark.parametrize(
    "data",
    [
        [{"index": 0, "embedding": [1.0, 2.0]}],  # wrong dimension
        [{"index": 0, "embedding": [0.0, 0.0, 0.0]}],  # zero vector
        [{"index": 1, "embedding": [1.0, 2.0, 3.0]}],  # index out of range
        [
            {"index": 0, "embedding": [1.0, 2.0, 3.0]},
            {"embedding": [1.0, 2.0, 3.0]},
        ],  # index 0 twice (one given, one left out)
        [
            {"index": 0, "embedding": [1.0, 2.0, 3.0]},
            {"index": 0, "embedding": [1.0, 2.0, 3.0]},
        ],  # count mismatch and duplicate index
    ],
)
async def test_openai_embedder_rejects_bad_replies(data: list[dict[str, Any]]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": data})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(IndexingError):
            await build_embedder(hosted(), client).embed(["only"])


async def test_openai_embedder_reports_quota_errors_clearly() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Quota exceeded for metric"}})

    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = OpenAIEmbedder(client, BASE, "m", 3, max_retries=3, sleep=sleep)
        with pytest.raises(IndexingError, match=r"HTTP 429: Quota exceeded for metric\)"):
            await embedder.embed(["only"])
    assert waits == [2.0, 4.0, 8.0]


async def test_openai_embedder_waits_as_told_then_succeeds() -> None:
    replies = [
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.Response(
            429,
            json=[{"error": {"details": [{"retryDelay": "21s"}], "message": "slow down"}}],
        ),
        httpx.Response(503, text="busy"),
        httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]}),
    ]
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: replies.pop(0))) as client:
        embedder = OpenAIEmbedder(client, BASE, "m", 3, sleep=sleep)
        assert await embedder.embed(["only"]) == [[1.0, 2.0, 3.0]]
    assert waits == [7.0, 22.0, 8.0]


async def test_openai_embedder_does_not_retry_a_rejected_key() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, json={"error": {"message": "API key not valid"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(IndexingError, match="API key not valid"):
            await build_embedder(hosted(), client).embed(["only"])
    assert calls == [1]


async def test_local_mode_still_builds_the_ollama_embedder() -> None:
    async with httpx.AsyncClient() as client:
        assert isinstance(build_embedder(Settings(_env_file=None), client), OllamaEmbedder)


# Answers


def answer_service(settings: Settings, handler: Any, evidence: RetrievalResponse) -> AnswerService:
    retrieval = AsyncMock(spec=RetrievalService)
    retrieval.retrieve.return_value = evidence
    chain = build_answer_chain(settings, httpx.MockTransport(handler))
    return AnswerService(retrieval, chain, max_concurrency=settings.openai_max_concurrency)


async def test_hosted_answer_uses_json_schema_and_renders_citations(
    evidence: RetrievalResponse,
) -> None:
    bodies: list[dict[str, Any]] = []
    draft = {"insufficient_evidence": False, "statements": [{"text": "Fell.", "source_ids": [1]}]}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1beta/openai/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        bodies.append(json.loads(request.content))
        return completion(json.dumps(draft))

    service = answer_service(hosted(), handler, evidence)
    result = await service.answer(
        RetrievalRequest(question="What changed?", paper_ids=evidence.paper_ids)
    )

    assert result.answer == "Fell. [1]"
    assert result.usage is not None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (50, 9)
    body = bodies[0]
    assert body["model"] == "hosted-chat"
    assert body["temperature"] == 0
    assert body["response_format"]["type"] == "json_schema"
    assert evidence.sources[0].excerpt in body["messages"][-1]["content"]


async def test_hosted_answer_in_json_mode_puts_the_schema_in_the_prompt(
    evidence: RetrievalResponse,
) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return completion(json.dumps({"insufficient_evidence": True, "statements": []}))

    service = answer_service(hosted(openai_structured_output="json_mode"), handler, evidence)
    result = await service.answer(
        RetrievalRequest(question="What changed?", paper_ids=evidence.paper_ids)
    )

    assert result.insufficient_evidence
    assert bodies[0]["response_format"] == {"type": "json_object"}
    system = bodies[0]["messages"][0]["content"]
    assert '"insufficient_evidence"' in system and "{{" not in system


async def test_hosted_answers_can_run_at_the_same_time(evidence: RetrievalResponse) -> None:
    service = answer_service(hosted(openai_max_concurrency=3), lambda _: completion("{}"), evidence)
    assert service._generation_lock._value == 3
    local = AnswerService(AsyncMock(spec=RetrievalService), AsyncMock())
    assert local._generation_lock._value == 1


# Health


async def test_hosted_health_checks_the_model_api_without_generating(tmp_path: Path) -> None:
    requested: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request)
        if request.url.host == "llm.example.com":
            assert request.url.path == "/v1beta/openai/models"
            assert request.headers["authorization"] == "Bearer test-key"
            return httpx.Response(200, json={"data": []})
        if request.url.path == "/healthz":
            return httpx.Response(200, text="ok")
        return httpx.Response(200, json={"version": "1.0"})

    settings = hosted(database_url=f"sqlite+aiosqlite:///{tmp_path / 'h.db'}")
    database = Database(settings.database_url)
    await database.initialize()
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await HealthService(settings, database, client).check_readiness()
    finally:
        await database.close()

    assert result.status == "ok"
    assert set(result.services) == {"database", "qdrant", "models"}
    assert not any("11434" in str(request.url) for request in requested)


async def test_hosted_health_reports_a_rejected_key(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "llm.example.com":
            return httpx.Response(401)
        if request.url.path == "/healthz":
            return httpx.Response(200, text="ok")
        return httpx.Response(200, json={"version": "1.0"})

    settings = hosted(database_url=f"sqlite+aiosqlite:///{tmp_path / 'h.db'}")
    database = Database(settings.database_url)
    await database.initialize()
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await HealthService(settings, database, client).check_readiness()
    finally:
        await database.close()

    assert result.status == "degraded"
    assert result.services["models"].status == "error"
    assert "test-key" not in result.services["models"].detail


async def test_hosted_health_check_is_cached_between_page_loads(tmp_path: Path) -> None:
    calls = {"models": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "llm.example.com":
            calls["models"] += 1
            return httpx.Response(200, json={"data": []})
        if request.url.path == "/healthz":
            return httpx.Response(200, text="ok")
        return httpx.Response(200, json={"version": "1.0"})

    settings = hosted(database_url=f"sqlite+aiosqlite:///{tmp_path / 'h.db'}")
    database = Database(settings.database_url)
    await database.initialize()
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            health = HealthService(settings, database, client)
            for _ in range(3):
                assert (await health.check_readiness()).status == "ok"
    finally:
        await database.close()
    assert calls["models"] == 1
