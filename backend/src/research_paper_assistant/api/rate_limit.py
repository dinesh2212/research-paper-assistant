"""Request limits for the public demo (Upgrade H).

Two limits share one unit, the "request unit": a single answer or search costs 1 and
an agent run costs RATE_LIMIT_AGENT_COST, because it makes many model calls.

* Per visitor: at most RATE_LIMIT_PER_HOUR units in any rolling hour.
* Whole site: at most RATE_LIMIT_PER_DAY units per UTC day, which keeps the demo
  inside the hosted model's free quota.

Counts live in memory: the demo runs one backend process, and a restart only resets
the counts. Behind proxies, set FORWARDED_HOPS to the number of proxies that append
to X-Forwarded-For (Caddy and the web app's Nginx make 2), so a visitor cannot pick
their own address by sending the header themselves.
"""

import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

from fastapi import HTTPException, Request

from research_paper_assistant.core.config import Settings

HOUR = 3600.0
DAY = 86400.0


class RateLimited(Exception):
    def __init__(self, message: str, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = max(1, math.ceil(retry_after))


@dataclass
class _Visitor:
    spent: deque[tuple[float, int]] = field(default_factory=deque)

    def used(self, now: float) -> int:
        while self.spent and self.spent[0][0] <= now - HOUR:
            self.spent.popleft()
        return sum(cost for _, cost in self.spent)


class RateLimiter:
    def __init__(
        self,
        per_hour: int,
        per_day: int,
        clock: Callable[[], float] = time.time,
        max_visitors: int = 10_000,
    ) -> None:
        self.per_hour = per_hour
        self.per_day = per_day
        self.clock = clock
        self.max_visitors = max_visitors
        self._visitors: OrderedDict[str, _Visitor] = OrderedDict()
        self._day = -1
        self._day_used = 0

    def spend(self, visitor: str, cost: int) -> None:
        """Record ``cost`` units for ``visitor`` or raise ``RateLimited`` without recording."""

        now = self.clock()
        day = int(now // DAY)
        if day != self._day:
            self._day, self._day_used = day, 0
        if self._day_used + cost > self.per_day:
            raise RateLimited(
                "The demo has reached its daily limit of questions. Please try again "
                "tomorrow (the limit resets at 00:00 UTC).",
                (day + 1) * DAY - now,
            )
        record = self._visitors.pop(visitor, None) or _Visitor()
        self._visitors[visitor] = record  # most recently used last
        used = record.used(now)
        if used + cost > self.per_hour:
            # The oldest spends drop out first; wait until enough of them have.
            freed, wait = 0, HOUR
            for spent_at, spent in record.spent:
                freed += spent
                wait = spent_at + HOUR - now
                if used - freed + cost <= self.per_hour:
                    break
            raise RateLimited(
                f"You have reached this demo's limit of {self.per_hour} requests per "
                "hour (an agent run counts as several). Please try again later.",
                wait,
            )
        record.spent.append((now, cost))
        self._day_used += cost
        while len(self._visitors) > self.max_visitors:
            self._visitors.popitem(last=False)

    def refund(self, visitor: str, cost: int) -> None:
        """Give back the visitor's latest spend of ``cost``, e.g. when the model failed."""

        record = self._visitors.get(visitor)
        if record is None:
            return
        for index in range(len(record.spent) - 1, -1, -1):
            if record.spent[index][1] == cost:
                del record.spent[index]
                self._day_used = max(0, self._day_used - cost)
                return


def client_address(request: Request, forwarded_hops: int) -> str:
    """The visitor's address: the entry ``forwarded_hops`` from the right of X-Forwarded-For."""

    peer = request.client.host if request.client else "unknown"
    if forwarded_hops <= 0:
        return peer
    chain = [part.strip() for part in request.headers.get("x-forwarded-for", "").split(",")]
    chain = [part for part in chain if part]
    if len(chain) < forwarded_hops:
        return chain[0] if chain else peer
    return chain[-forwarded_hops]


def build_rate_limiter(settings: Settings) -> RateLimiter | None:
    if not settings.rate_limit_enabled:
        return None
    return RateLimiter(settings.rate_limit_per_hour, settings.rate_limit_per_day)


def charge(request: Request, units: int) -> Callable[[], None]:
    """Spend ``units`` for the requesting visitor, or answer 429 with Retry-After.

    Returns a function that gives the units back, for requests that fail on our side.
    """

    limiter = cast(RateLimiter | None, getattr(request.app.state, "rate_limiter", None))
    if limiter is None:
        return lambda: None
    settings = cast(Settings, request.app.state.settings)
    visitor = client_address(request, settings.forwarded_hops)
    try:
        limiter.spend(visitor, units)
        return lambda: limiter.refund(visitor, units)
    except RateLimited as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc


def agent_units(request: Request, mode: str) -> int:
    """A run forced onto the single-pass path costs 1; one that may use the agent costs more."""

    settings = cast(Settings, request.app.state.settings)
    return 1 if mode == "single_pass" else settings.rate_limit_agent_cost


async def limited(request: Request) -> None:
    """Route dependency: one request unit."""

    charge(request, 1)
