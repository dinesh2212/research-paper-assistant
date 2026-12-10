"""Top-level API router."""

from fastapi import APIRouter

from research_paper_assistant.api.routes import answers, feedback, health, papers, search

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(papers.router)
api_router.include_router(answers.router)
api_router.include_router(search.router)
api_router.include_router(feedback.router)
