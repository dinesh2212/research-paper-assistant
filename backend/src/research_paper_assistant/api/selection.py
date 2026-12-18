"""How many papers one question may use: 20, or fewer on the public demo."""

from collections.abc import Sequence
from typing import cast
from uuid import UUID

from fastapi import HTTPException, Request

from research_paper_assistant.core.config import Settings

MAX_SELECTED = 20  # the request schemas' own limit


def max_selected(settings: Settings) -> int:
    return settings.demo_max_selected_papers if settings.demo_mode else MAX_SELECTED


def max_arxiv_load(settings: Settings) -> int:
    if settings.demo_mode:
        return min(settings.arxiv_demo_max_per_load, settings.arxiv_demo_max_added)
    return settings.arxiv_max_per_load


def check_selection(request: Request, paper_ids: Sequence[UUID]) -> None:
    """Refuse a question over too many papers. Call before charging request units."""

    limit = max_selected(cast(Settings, request.app.state.settings))
    if len(paper_ids) > limit:
        raise HTTPException(
            status_code=422,
            detail=f"Select at most {limit} {'paper' if limit == 1 else 'papers'} per question.",
        )
