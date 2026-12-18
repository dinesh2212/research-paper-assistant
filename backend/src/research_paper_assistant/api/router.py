"""Top-level API router."""

from fastapi import APIRouter

from research_paper_assistant.api.routes import (
    answers,
    app_config,
    arxiv,
    feedback,
    health,
    papers,
    search,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(app_config.router)
api_router.include_router(papers.router)
api_router.include_router(answers.router)
api_router.include_router(search.router)
api_router.include_router(feedback.router)
api_router.include_router(arxiv.router)
