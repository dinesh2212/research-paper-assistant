"""FastAPI request dependencies."""

import secrets
from typing import cast

from fastapi import HTTPException, Request

from research_paper_assistant.core.config import Settings
from research_paper_assistant.services.health import HealthChecker
from research_paper_assistant.services.papers import PaperService
from research_paper_assistant.services.retrieval import RetrievalService


async def get_health_checker(request: Request) -> HealthChecker:
    """Return the application health checker."""

    return cast(HealthChecker, request.app.state.health_checker)


async def get_paper_service(request: Request) -> PaperService:
    """Return the application paper service."""

    return cast(PaperService, request.app.state.paper_service)


async def get_retrieval_service(request: Request) -> RetrievalService:
    service = getattr(request.app.state, "retrieval_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Retrieval service is not initialized")
    return cast(RetrievalService, service)


DEMO_READ_ONLY = (
    "This public demo has a fixed paper library, so uploads, deletes and request "
    "history are turned off. Run the app on your own machine to use your own papers."
)


async def require_library_admin(request: Request) -> None:
    """In demo mode, allow library changes only with the admin token."""

    settings = cast(Settings, request.app.state.settings)
    if not settings.demo_mode:
        return
    token = settings.admin_token.get_secret_value() if settings.admin_token else ""
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    if (
        not token
        or scheme.lower() != "bearer"
        or not secrets.compare_digest(supplied.encode(), token.encode())
    ):
        raise HTTPException(status_code=403, detail=DEMO_READ_ONLY)
