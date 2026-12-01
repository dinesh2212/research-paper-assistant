"""Contracts for request metrics, cost and user feedback (Upgrade G)."""

from datetime import datetime
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CostSummary(BaseModel):
    """What a request cost, and what it would cost on a hosted model."""

    actual_usd: float = 0.0
    estimated_usd: float | None = None
    estimate_label: str | None = None


class AnswerUsage(BaseModel):
    """Timings and token counts for one single-pass answer."""

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    retrieval_seconds: float = 0.0
    generation_seconds: float = 0.0
    latency_seconds: float = 0.0


FeedbackTarget = Literal["answer", "statement", "cell"]


class FeedbackRequest(BaseModel):
    """Rate a whole answer, one statement (by position), or one comparison cell."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    request_id: str = Field(min_length=32, max_length=32, pattern=r"^[0-9a-f]{32}$")
    target: FeedbackTarget = "answer"
    statement_index: int | None = Field(default=None, ge=0, le=200)
    paper_id: UUID | None = None
    column: str | None = Field(default=None, min_length=1, max_length=200)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def target_fields(self) -> Self:
        if self.target == "statement" and self.statement_index is None:
            raise ValueError("statement feedback needs statement_index")
        if self.target == "cell" and (self.paper_id is None or self.column is None):
            raise ValueError("cell feedback needs paper_id and column")
        if self.target != "statement" and self.statement_index is not None:
            raise ValueError("statement_index is only for statement feedback")
        if self.target != "cell" and (self.paper_id is not None or self.column is not None):
            raise ValueError("paper_id and column are only for cell feedback")
        if self.comment == "":
            self.comment = None
        return self


class FeedbackResponse(BaseModel):
    id: UUID
    request_id: str
    target: FeedbackTarget
    target_key: str
    claim_text: str
    rating: Literal["up", "down"]
    comment: str | None
    sent_to_langfuse: bool
    created_at: datetime
    updated_at: datetime


class RequestSummary(BaseModel):
    """One stored request, without its answer text."""

    id: str
    created_at: datetime
    endpoint: str
    route: str | None
    run_id: str | None
    trace_id: str | None
    status: str
    question: str
    latency_seconds: float
    stage_seconds: dict[str, float]
    llm_calls: int
    input_tokens: int
    output_tokens: int
    judge_input_tokens: int
    judge_output_tokens: int
    tool_calls: int
    judge_calls: int
    actual_cost_usd: float
    estimated_cost_usd: float | None
    feedback_up: int = 0
    feedback_down: int = 0


class RouteSummary(BaseModel):
    route: str
    requests: int
    errors: int
    latency_p50_seconds: float | None
    latency_p95_seconds: float | None
    mean_input_tokens: float | None
    mean_output_tokens: float | None
    total_actual_cost_usd: float
    total_estimated_cost_usd: float | None
    feedback_up: int
    feedback_down: int


class MetricsSummary(BaseModel):
    since: datetime
    estimate_label: str | None
    routes: list[RouteSummary]
