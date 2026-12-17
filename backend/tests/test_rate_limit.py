"""Per-visitor and site-wide request limits for the public demo (Upgrade H)."""

from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from research_paper_assistant.agent.llm import AgentModelError
from research_paper_assistant.agent.service import AgentService
from research_paper_assistant.api.rate_limit import (
    DAY,
    HOUR,
    RateLimited,
    RateLimiter,
    client_address,
)
from research_paper_assistant.core.config import Settings
from research_paper_assistant.main import create_app
from research_paper_assistant.schemas.retrieval import RetrievalResponse
from research_paper_assistant.services.answers import AnswerService
from research_paper_assistant.services.papers import PaperService
from research_paper_assistant.services.retrieval import RetrievalService
from starlette.requests import Request

from tests.conftest import StubHealthChecker


class Clock:
    def __init__(self, now: float = 10 * DAY + 100) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_visitor_limit_rolls_over_one_hour() -> None:
    clock = Clock()
    limiter = RateLimiter(per_hour=3, per_day=100, clock=clock)
    for _ in range(3):
        limiter.spend("a", 1)
    with pytest.raises(RateLimited) as refused:
        limiter.spend("a", 1)
    assert refused.value.retry_after == HOUR
    limiter.spend("b", 1)  # other visitors are unaffected

    clock.now += HOUR - 1
    with pytest.raises(RateLimited):
        limiter.spend("a", 1)
    clock.now += 1
    limiter.spend("a", 1)


def test_refused_requests_are_not_counted() -> None:
    clock = Clock()
    limiter = RateLimiter(per_hour=10, per_day=100, clock=clock)
    limiter.spend("a", 8)
    with pytest.raises(RateLimited):
        limiter.spend("a", 5)
    limiter.spend("a", 2)  # the refused 5 did not use any allowance


def test_refund_gives_back_the_spend_once() -> None:
    limiter = RateLimiter(per_hour=10, per_day=12, clock=Clock())
    limiter.spend("a", 1)
    refund = limiter.spend("a", 9)
    refund()
    limiter.spend("a", 9)  # allowed again for the visitor and the site
    refund()  # a different request spent 9 after the first was refunded
    with pytest.raises(RateLimited):
        limiter.spend("a", 1)


def test_refund_across_midnight_keeps_the_new_day_spend() -> None:
    clock = Clock(11 * DAY - 50)
    limiter = RateLimiter(per_hour=2, per_day=3, clock=clock)
    refund = limiter.spend("a", 1)
    clock.now += 60
    limiter.spend("a", 1)
    refund()

    # The refund should release the old hourly spend and preserve today's unit.
    limiter.spend("a", 1)

    # Once only the old entry would be expired, both of today's units still count.
    clock.now += HOUR - 60
    with pytest.raises(RateLimited, match="per hour"):
        limiter.spend("a", 1)
    limiter.spend("b", 1)
    with pytest.raises(RateLimited, match="daily limit"):
        limiter.spend("c", 1)


def test_retry_after_waits_for_enough_old_requests_to_expire() -> None:
    clock = Clock()
    limiter = RateLimiter(per_hour=10, per_day=100, clock=clock)
    limiter.spend("a", 4)
    clock.now += 600
    limiter.spend("a", 6)
    clock.now += 600
    with pytest.raises(RateLimited) as small:
        limiter.spend("a", 3)
    assert small.value.retry_after == HOUR - 1200  # the first 4 units free enough
    with pytest.raises(RateLimited) as large:
        limiter.spend("a", 8)
    assert large.value.retry_after == HOUR - 600  # both spends must expire


def test_site_limit_resets_at_utc_midnight() -> None:
    clock = Clock(10 * DAY + DAY - 50)
    limiter = RateLimiter(per_hour=100, per_day=5, clock=clock)
    limiter.spend("a", 3)
    limiter.spend("b", 2)
    with pytest.raises(RateLimited, match="daily limit") as refused:
        limiter.spend("c", 1)
    assert refused.value.retry_after == 50
    clock.now += 50
    limiter.spend("c", 1)


def test_tracked_visitors_are_bounded() -> None:
    limiter = RateLimiter(per_hour=5, per_day=1000, clock=Clock(), max_visitors=3)
    for visitor in "abcd":
        limiter.spend(visitor, 1)
    assert list(limiter._visitors) == ["b", "c", "d"]


def request_with(peer: str, forwarded: str | None) -> Request:
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded is not None else []
    return Request({"type": "http", "headers": headers, "client": (peer, 1234)})


@pytest.mark.parametrize(
    ("hops", "forwarded", "expected"),
    [
        (0, "1.1.1.1", "127.0.0.1"),  # no proxies trusted: the header is ignored
        (2, "203.0.113.9, 127.0.0.1", "203.0.113.9"),  # Caddy, then Nginx
        (2, "6.6.6.6, 203.0.113.9, 127.0.0.1", "203.0.113.9"),  # spoofed entry ignored
        (1, "203.0.113.9", "203.0.113.9"),
        (2, None, "127.0.0.1"),
    ],
)
def test_client_address_trusts_only_known_proxies(
    hops: int, forwarded: str | None, expected: str
) -> None:
    assert client_address(request_with("127.0.0.1", forwarded), hops) == expected


# Through the API


@pytest.fixture
def limited_settings(settings: Settings) -> Settings:
    return Settings(
        **{
            **settings.model_dump(),
            "rate_limit_enabled": True,
            "rate_limit_per_hour": 2,
            "rate_limit_per_day": 100,
            "forwarded_hops": 1,
        }
    )


async def test_answers_get_429_with_retry_after(
    limited_settings: Settings, paper_service: PaperService
) -> None:
    answers = AsyncMock(spec=AnswerService)
    answers.answer.side_effect = RuntimeError("not reached in this test")
    retrieval = AsyncMock(spec=RetrievalService)
    retrieval.retrieve.return_value = RetrievalResponse(
        question="q", paper_ids=[], candidate_count=0, sources=[]
    )
    app = create_app(
        settings=limited_settings,
        health_checker=StubHealthChecker(),
        paper_service=paper_service,
        retrieval_service=retrieval,
        answer_service=answers,
    )
    body: dict[str, Any] = {
        "question": "What changed?",
        "paper_ids": ["00000000-0000-0000-0000-000000000001"],
    }
    visitor = {"X-Forwarded-For": "203.0.113.9"}
    other = {"X-Forwarded-For": "198.51.100.7"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.post("/api/v1/search", json=body, headers=visitor)).status_code == 200
        assert (await client.post("/api/v1/search", json=body, headers=visitor)).status_code == 200
        refused = await client.post("/api/v1/answers", json=body, headers=visitor)
        assert (await client.post("/api/v1/search", json=body, headers=other)).status_code == 200
        # Reading the library is never limited.
        assert (await client.get("/api/v1/papers", headers=visitor)).status_code == 200

    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) > 0
    assert "limit of 2 requests per hour" in refused.json()["detail"]
    answers.answer.assert_not_awaited()


async def test_limits_are_off_by_default(client: httpx.AsyncClient) -> None:
    transport = client._transport
    assert isinstance(transport, httpx.ASGITransport)
    app: Any = transport.app
    assert app.state.rate_limiter is None


async def test_agent_runs_that_fail_on_the_model_do_not_use_up_the_limit(
    limited_settings: Settings, paper_service: PaperService
) -> None:
    settings = Settings(
        **{
            **limited_settings.model_dump(),
            "agent_enabled": True,
            "rate_limit_per_hour": 10,
            "rate_limit_agent_cost": 10,
        }
    )
    agent = AsyncMock(spec=AgentService)
    agent.run.side_effect = AgentModelError("The agent model request failed: Error code: 429")
    app = create_app(
        settings=settings,
        health_checker=StubHealthChecker(),
        paper_service=paper_service,
        agent_service=agent,
    )
    body = {"question": "Compare", "paper_ids": ["00000000-0000-0000-0000-000000000001"]}
    visitor = {"X-Forwarded-For": "203.0.113.9"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        first = await client.post("/api/v1/agent/answers", json=body, headers=visitor)
        second = await client.post("/api/v1/agent/answers", json=body, headers=visitor)
    assert first.status_code == 503 and second.status_code == 503  # not 429
    assert agent.run.await_count == 2
