"""Scripted stand-ins for the agent's model, retrieval and verifier (no servers needed)."""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock
from uuid import UUID, uuid4, uuid5

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel
from research_paper_assistant.agent.graph import AgentLimits
from research_paper_assistant.agent.llm import AgentModelError, Usage
from research_paper_assistant.agent.service import AgentService
from research_paper_assistant.agent.tools import PaperTools
from research_paper_assistant.agent.verify import VerificationError
from research_paper_assistant.schemas.answers import AnswerResponse
from research_paper_assistant.schemas.retrieval import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievedSource,
)
from research_paper_assistant.services.answers import AnswerService
from research_paper_assistant.services.papers import (
    PaperNotFoundError,
    PaperService,
    PaperStateError,
)
from research_paper_assistant.services.retrieval import RetrievalService

PAPER_A = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
PAPER_B = UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
CORPUS: dict[UUID, list[tuple[int, str]]] = {
    PAPER_A: [
        (2, "Model A uses a transformer encoder."),
        (5, "Model A reaches 91% accuracy on SQuAD."),
    ],
    PAPER_B: [
        (3, "Model B uses a recurrent network."),
        (7, "Model B reaches 84% accuracy on SQuAD."),
    ],
}
TITLES = {PAPER_A: "Transformers for QA", PAPER_B: "Recurrent QA"}


class FakePapers:
    def __init__(self, statuses: dict[UUID, str] | None = None) -> None:
        self.statuses = statuses or {PAPER_A: "ready", PAPER_B: "ready"}

    async def get_paper(self, paper_id: UUID) -> Any:
        if paper_id not in self.statuses:
            raise PaperNotFoundError("Paper not found")
        return SimpleNamespace(
            id=str(paper_id),
            title=TITLES.get(paper_id, "Untitled"),
            original_filename=f"{paper_id}.pdf",
            page_count=10,
            status=self.statuses[paper_id],
        )

    def stored_path(self, paper: Any) -> Path:
        return Path("/nonexistent.pdf")


class FakeRetrieval:
    """Returns the corpus passages of the requested papers, in corpus order."""

    def __init__(self) -> None:
        self.requests: list[RetrievalRequest] = []

    async def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        self.requests.append(request)
        sources: list[RetrievedSource] = []
        for paper_id in request.paper_ids:
            for index, (page, text) in enumerate(CORPUS.get(paper_id, [])):
                sources.append(
                    RetrievedSource(
                        source_id=len(sources) + 1,
                        paper_id=paper_id,
                        paper_title=TITLES[paper_id],
                        page_number=page,
                        chunk_id=uuid5(paper_id, f"{page}:{index}"),
                        excerpt=text,
                        score=0.9 - 0.1 * index,
                    )
                )
        return RetrievalResponse(
            question=request.question,
            paper_ids=request.paper_ids,
            candidate_count=len(sources),
            sources=sources[: request.limit],
        )


class FakePageTools(PaperTools):
    async def _pages(self, ref: Any) -> dict[int, str]:
        return {page: f"Full page {page}: {text}" for page, text in CORPUS[UUID(ref.id)]}


def tool_call(name: str, args: dict[str, Any], call_id: str | None = None) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[{"name": name, "args": args, "id": call_id or f"call-{uuid4().hex[:6]}"}],
        usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
    )


def done() -> AIMessage:
    return AIMessage(
        "DONE", usage_metadata={"input_tokens": 100, "output_tokens": 2, "total_tokens": 102}
    )


def _human(messages: Sequence[BaseMessage]) -> str:
    return str(messages[1].content)


def evidence_in(text: str) -> list[dict[str, Any]]:
    payload = text.rsplit("Evidence: ", 1)[1]
    return cast(list[dict[str, Any]], json.loads(payload))


def default_plan(messages: Sequence[BaseMessage]) -> dict[str, Any]:
    return {
        "task": "comparison",
        "aspects": ["method", "result"],
        "steps": [
            {"question": "What method does each paper use?", "papers": ["P1", "P2"]},
            {"question": "What accuracy does each paper report?", "papers": ["p1", "P2", "P9"]},
        ],
    }


def extract_by_keyword(messages: Sequence[BaseMessage]) -> dict[str, Any]:
    findings = []
    for item in evidence_in(_human(messages)):
        aspect = "result" if "accuracy" in item["text"] else "method"
        findings.append(
            {"aspect": aspect, "text": item["text"] + " [9]", "evidence": [item["evidence"]]}
        )
    return {"findings": findings}


def synthesize_from_findings(messages: Sequence[BaseMessage]) -> dict[str, Any]:
    text = _human(messages)
    findings = json.loads(re.search(r"Findings by paper: (\{.*?\})\n\n", text, re.S).group(1))  # type: ignore[union-attr]
    statements = [
        {"text": f"{key} {item['aspect']}: {item['text']}", "evidence": item["evidence"]}
        for key, items in findings.items()
        for item in items
        if item["aspect"] == "result"
    ]
    return {"insufficient_evidence": not statements, "statements": statements}


Handler = Callable[[Sequence[BaseMessage]], Any]


@dataclass
class ScriptedModels:
    """Replies by output schema name: a list is consumed in order, a callable computes."""

    structured_replies: dict[str, list[Any] | Handler] = field(default_factory=dict)
    tool_replies: list[AIMessage | Exception] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)

    async def structured[M: BaseModel](
        self, schema: type[M], messages: Sequence[BaseMessage]
    ) -> tuple[M, Usage]:
        self.calls.append(schema.__name__)
        reply = self.structured_replies[schema.__name__]
        value = reply(messages) if callable(reply) else reply.pop(0)
        if isinstance(value, Exception):
            raise value
        return schema.model_validate(value), Usage(50, 10)

    async def with_tools(
        self, tools: Sequence[dict[str, Any]], messages: Sequence[BaseMessage]
    ) -> AIMessage:
        self.calls.append("tools")
        value = self.tool_replies.pop(0) if self.tool_replies else done()
        if isinstance(value, Exception):
            raise value
        return value


@dataclass
class FakeVerifier:
    rule: Callable[[str, int], str] = lambda text, call: "supported"
    calls: list[str] = field(default_factory=list)

    async def support(self, statement: str, excerpts: Sequence[str]) -> tuple[Any, str]:
        assert excerpts
        self.calls.append(statement)
        label = self.rule(statement, len(self.calls))
        if label == "error":
            raise VerificationError("judge returned unusable output")
        return label, f"judged {label}"


def standard_models(**overrides: Any) -> ScriptedModels:
    replies: dict[str, list[Any] | Handler] = {
        "RouteDecision": [{"route": "agent", "reason": "comparison"}],
        "Plan": default_plan,
        "PaperFindings": extract_by_keyword,
        "Synthesis": synthesize_from_findings,
    }
    replies.update(overrides.pop("structured", {}))
    return ScriptedModels(structured_replies=replies, **overrides)


def make_service(
    models: ScriptedModels,
    verifier: FakeVerifier | None = None,
    limits: AgentLimits | None = None,
    papers: FakePapers | None = None,
    answers: AnswerService | None = None,
) -> tuple[AgentService, FakeRetrieval]:
    retrieval = FakeRetrieval()
    fake_papers = papers or FakePapers()
    tools = FakePageTools(cast(PaperService, fake_papers), cast(RetrievalService, retrieval))
    service = AgentService(
        cast(PaperService, fake_papers),
        answers or cast(AnswerService, AsyncMock(spec=AnswerService)),
        models,
        tools,
        verifier or FakeVerifier(),
        InMemorySaver(),
        limits,
    )
    return service, retrieval


def single_pass_answer(paper_id: UUID = PAPER_A) -> AnswerResponse:
    return AnswerResponse(
        question="What accuracy?",
        paper_ids=[paper_id],
        candidate_count=1,
        sources=[
            RetrievedSource(
                source_id=1,
                paper_id=paper_id,
                paper_title=TITLES[paper_id],
                page_number=5,
                chunk_id=uuid4(),
                excerpt="Model A reaches 91% accuracy on SQuAD.",
                score=0.9,
            )
        ],
        answer="Model A reaches 91% accuracy. [1]",
        insufficient_evidence=False,
    )


__all__ = [
    "AgentModelError",
    "PaperStateError",
]
