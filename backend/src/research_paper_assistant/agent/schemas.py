"""Contracts for the agent: API models, model outputs and tool inputs.

Model-output models (RouteDecision, Plan, PaperFindings, Synthesis) refer to papers
by short keys such as ``P1`` and to evidence by integer ids. Small local models
handle these far more reliably than UUIDs; the agent maps them back.
"""

import re
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from research_paper_assistant.schemas.observability import CostSummary
from research_paper_assistant.schemas.retrieval import RetrievalRequest

AgentMode = Literal["auto", "single_pass", "agent"]
Route = Literal["single_pass", "agent"]
TaskType = Literal["comparison", "literature_review", "multi_part"]
RunStatus = Literal[
    "completed", "partial", "insufficient_evidence", "awaiting_approval", "rejected"
]

DEFAULT_ASPECTS = ["method", "dataset", "metric", "result", "limitation"]


# --- API -------------------------------------------------------------------------


class AgentRequest(RetrievalRequest):
    """A question over selected papers; the router picks the path unless overridden."""

    mode: AgentMode = "auto"
    require_plan_approval: bool = False


class PlanDecision(BaseModel):
    """The user's answer to a paused plan. An edited plan replaces the proposed one."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    plan: "Plan | None" = None


class AgentSource(BaseModel):
    """One piece of evidence the agent gathered; source_id is scoped to this run."""

    source_id: int
    paper_id: UUID
    paper_title: str
    page_number: int
    chunk_id: UUID | None
    excerpt: str
    score: float | None
    section: str | None = None
    origin: Literal["search", "page"]


class TableCell(BaseModel):
    text: str | None
    source_ids: list[int]
    verified: bool


class ComparisonRow(BaseModel):
    paper_id: UUID
    paper_title: str
    cells: list[TableCell]


class ComparisonTable(BaseModel):
    columns: list[str]
    rows: list[ComparisonRow]


class AgentUsage(BaseModel):
    steps: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    invalid_tool_calls: int = 0
    fallback_searches: int = 0
    judge_calls: int = 0
    verify_rounds: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    latency_seconds: float = 0.0


class AgentResponse(BaseModel):
    """Final result. ``answer`` uses the same "statement [1] [2]" paragraphs as /answers."""

    run_id: UUID | None
    route: Route
    route_reason: str
    status: RunStatus
    question: str
    paper_ids: list[UUID]
    answer: str
    insufficient_evidence: bool
    sources: list[AgentSource]
    candidate_count: int = 0
    plan: "Plan | None" = None
    comparison: ComparisonTable | None = None
    unverified: list[str] = Field(default_factory=list)
    stop_reason: str | None = None
    # The verification round whose claims are shown (the one that verified the most).
    verified_round: int | None = None
    usage: AgentUsage = Field(default_factory=AgentUsage)
    # The id feedback refers to, the Langfuse trace, and what the request cost.
    request_id: str | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    cost: CostSummary | None = None


class AgentEvent(BaseModel):
    """One server-sent event: progress while running, then ``final`` or ``error``."""

    type: Literal[
        "route",
        "plan",
        "awaiting_approval",
        "tool_call",
        "tool_result",
        "findings",
        "synthesis",
        "verification",
        "final",
        "error",
    ]
    data: dict[str, Any]


class AgentRunStatus(BaseModel):
    run_id: UUID
    status: Literal["running", "awaiting_approval", "finished"]
    plan: "Plan | None" = None
    result: AgentResponse | None = None


# --- Model outputs ---------------------------------------------------------------


class _ModelOutput(BaseModel):
    # Tolerate extra keys from small models; validate what matters.
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class RouteDecision(_ModelOutput):
    route: Route
    reason: str = Field(default="", max_length=500)


class PlanStep(_ModelOutput):
    question: str = Field(min_length=1, max_length=500)
    papers: list[str] = Field(default_factory=list, max_length=20)
    aspect: str = Field(default="", max_length=100)


class Plan(_ModelOutput):
    task: TaskType
    aspects: list[str] = Field(default_factory=lambda: list(DEFAULT_ASPECTS), max_length=8)
    steps: list[PlanStep] = Field(default_factory=list, max_length=16)


class Finding(_ModelOutput):
    aspect: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=1500)
    evidence: list[int] = Field(default_factory=list, max_length=8)


class PaperFindings(_ModelOutput):
    findings: list[Finding] = Field(default_factory=list, max_length=12)


class Claim(_ModelOutput):
    text: str = Field(min_length=1, max_length=2000)
    evidence: list[int] = Field(default_factory=list, max_length=8)


class Synthesis(_ModelOutput):
    insufficient_evidence: bool
    statements: list[Claim] = Field(default_factory=list, max_length=12)


# --- Tool inputs -----------------------------------------------------------------


class SearchPapersInput(BaseModel):
    """Search the selected papers for passages relevant to a query."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=500)
    papers: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Paper keys such as P1; empty searches every selected paper.",
    )
    k: int = Field(default=5, ge=1, le=8, description="Passages to return per paper.")

    @field_validator("papers", mode="before")
    @classmethod
    def papers_from_text(cls, value: object) -> object:
        # Small models often send "P2", "[P2]" or "P1, P2" instead of a JSON list.
        if isinstance(value, str):
            return [part for part in re.split(r"[\s,\[\]\"']+", value) if part]
        return value


class GetPageInput(BaseModel):
    """Read the full text of one page of a selected paper."""

    model_config = ConfigDict(extra="forbid")

    paper: str = Field(min_length=1, max_length=10, description="Paper key such as P1.")

    @field_validator("paper", mode="before")
    @classmethod
    def paper_from_text(cls, value: object) -> object:
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        return value.strip("[]\"' ") if isinstance(value, str) else value

    page: int = Field(ge=1, le=10000, description="1-based page number.")


class ListPapersInput(BaseModel):
    """List the selected papers with their keys and titles."""

    model_config = ConfigDict(extra="forbid")


class GetMetadataInput(BaseModel):
    """Return the title, file name and page count of one selected paper."""

    model_config = ConfigDict(extra="forbid")

    paper: str = Field(min_length=1, max_length=10, description="Paper key such as P1.")

    @field_validator("paper", mode="before")
    @classmethod
    def paper_from_text(cls, value: object) -> object:
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        return value.strip("[]\"' ") if isinstance(value, str) else value


PlanDecision.model_rebuild()
AgentResponse.model_rebuild()
AgentRunStatus.model_rebuild()
