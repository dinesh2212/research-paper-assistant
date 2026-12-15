"""Answer contracts and the structured output requested from the local model."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from research_paper_assistant.schemas.observability import AnswerUsage, CostSummary
from research_paper_assistant.schemas.retrieval import RetrievalResponse


class CitedStatement(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    text: str = Field(min_length=1, max_length=4000)
    source_ids: list[int] = Field(min_length=1, max_length=8)


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    insufficient_evidence: bool
    statements: list[CitedStatement] = Field(max_length=12)


class AnswerResponse(RetrievalResponse):
    answer: str
    insufficient_evidence: bool
    usage: AnswerUsage = Field(default_factory=AnswerUsage)
    # Upgrade I support check: "checked" when every kept statement was judged supported,
    # "unavailable" when the check failed and the statements are shown unchecked.
    support_check: Literal["off", "checked", "unavailable"] = "off"
    unverified: list[str] = Field(default_factory=list)
    # Set by the API: the id feedback refers to, the Langfuse trace and its cost.
    request_id: str | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    cost: CostSummary | None = None
