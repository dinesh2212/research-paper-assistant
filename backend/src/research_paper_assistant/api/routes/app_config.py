"""What the web app should show: local or hosted models, and whether this is the demo."""

from typing import Literal, cast

from fastapi import APIRouter, Request
from pydantic import BaseModel

from research_paper_assistant.core.config import Settings

router = APIRouter(tags=["application"])


class AppConfig(BaseModel):
    demo_mode: bool
    library_editable: bool
    model_provider: Literal["ollama", "openai"]
    generation_model: str


@router.get("/config", response_model=AppConfig)
async def app_config(request: Request) -> AppConfig:
    settings = cast(Settings, request.app.state.settings)
    return AppConfig(
        demo_mode=settings.demo_mode,
        library_editable=not settings.demo_mode,
        model_provider=settings.model_provider,
        generation_model=settings.generation_model,
    )
