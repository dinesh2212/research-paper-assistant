"""Dependency health checks."""

import asyncio
from collections.abc import Awaitable, Callable
from time import monotonic, perf_counter
from typing import Protocol

import httpx

from research_paper_assistant.core.config import Settings
from research_paper_assistant.db import Database
from research_paper_assistant.schemas.health import ComponentHealth, ReadinessResponse

HOSTED_CHECK_TTL = 60.0


class HealthChecker(Protocol):
    """Interface consumed by the health API."""

    async def check_readiness(self) -> ReadinessResponse:
        """Return aggregate dependency readiness."""


class HealthService:
    """Check all dependencies required to serve application requests."""

    def __init__(
        self,
        settings: Settings,
        database: Database,
        http_client: httpx.AsyncClient,
    ) -> None:
        self._settings = settings
        self._database = database
        self._http_client = http_client
        # The hosted check is cached so page loads don't each call the model API.
        self._hosted_cache: tuple[float, ComponentHealth] | None = None

    async def check_readiness(self) -> ReadinessResponse:
        """Check dependencies concurrently and aggregate their results."""

        hosted = self._settings.hosted_models
        database, qdrant, models = await asyncio.gather(
            self._timed_check(self._check_database),
            self._timed_check(self._check_qdrant),
            self._hosted_models_health() if hosted else self._timed_check(self._check_ollama),
        )
        services = {
            "database": database,
            "qdrant": qdrant,
            "models" if hosted else "ollama": models,
        }
        status = "ok" if all(item.status == "ok" for item in services.values()) else "degraded"
        return ReadinessResponse(status=status, services=services)

    async def _timed_check(
        self,
        check: Callable[[], Awaitable[str]],
    ) -> ComponentHealth:
        started_at = perf_counter()
        try:
            detail = await check()
        except Exception as exc:
            latency_ms = (perf_counter() - started_at) * 1_000
            return ComponentHealth(
                status="error",
                latency_ms=round(latency_ms, 2),
                detail=f"{type(exc).__name__}: {str(exc)[:200]}",
            )

        latency_ms = (perf_counter() - started_at) * 1_000
        return ComponentHealth(
            status="ok",
            latency_ms=round(latency_ms, 2),
            detail=detail,
        )

    async def _check_database(self) -> str:
        await self._database.ping()
        return "SQLite reachable"

    async def _check_qdrant(self) -> str:
        health_response = await self._http_client.get(
            f"{self._settings.qdrant_url.rstrip('/')}/healthz"
        )
        health_response.raise_for_status()

        version_response = await self._http_client.get(self._settings.qdrant_url)
        version_response.raise_for_status()
        version = version_response.json().get("version", "unknown")
        return f"Qdrant {version} reachable"

    async def _check_ollama(self) -> str:
        base_url = self._settings.ollama_url.rstrip("/")
        version_response, tags_response = await asyncio.gather(
            self._http_client.get(f"{base_url}/api/version"),
            self._http_client.get(f"{base_url}/api/tags"),
        )
        version_response.raise_for_status()
        tags_response.raise_for_status()

        version = version_response.json().get("version", "unknown")
        model_names = {
            item.get("name")
            for item in tags_response.json().get("models", [])
            if isinstance(item, dict)
        }
        required_models = {
            self._settings.ollama_generation_model,
            self._settings.ollama_embedding_model,
        }
        missing_models = sorted(required_models - model_names)
        if missing_models:
            missing = ", ".join(missing_models)
            raise RuntimeError(f"Missing required Ollama models: {missing}")

        return f"Ollama {version} reachable; required models available"

    async def _hosted_models_health(self) -> ComponentHealth:
        now = monotonic()
        if self._hosted_cache is not None and now - self._hosted_cache[0] < HOSTED_CHECK_TTL:
            return self._hosted_cache[1]
        result = await self._timed_check(self._check_hosted_models)
        self._hosted_cache = (now, result)
        return result

    async def _check_hosted_models(self) -> str:
        # Listing models checks the address and key without spending generation quota.
        key = self._settings.openai_api_key
        response = await self._http_client.get(
            f"{self._settings.openai_base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {key.get_secret_value()}"} if key else {},
        )
        response.raise_for_status()
        return "Model API reachable"
