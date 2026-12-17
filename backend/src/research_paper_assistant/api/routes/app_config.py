"""What the web app should show: local or hosted models, and whether this is the demo."""

from typing import Literal, cast

from fastapi import APIRouter, Request
from pydantic import BaseModel

from research_paper_assistant.api.selection import max_selected
from research_paper_assistant.core.config import Settings

router = APIRouter(tags=["application"])


class AppConfig(BaseModel):
    demo_mode: bool
    library_editable: bool
    model_provider: Literal["ollama", "openai"]
    generation_model: str
    # Papers one question may use.
    max_selected_papers: int = 20
    # arXiv paper finder (change request 2): on, papers per load, open licences only.
    arxiv_finder: bool = False
    arxiv_max_per_load: int = 0


@router.get("/config", response_model=AppConfig)
async def app_config(request: Request) -> AppConfig:
    settings = cast(Settings, request.app.state.settings)
    return AppConfig(
        demo_mode=settings.demo_mode,
        library_editable=not settings.demo_mode,
        model_provider=settings.model_provider,
        generation_model=settings.generation_model,
        max_selected_papers=max_selected(settings),
        arxiv_finder=getattr(request.app.state, "arxiv_finder", None) is not None,
        arxiv_max_per_load=(
            settings.arxiv_demo_max_per_load if settings.demo_mode else settings.arxiv_max_per_load
        ),
    )
