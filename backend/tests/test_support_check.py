"""Upgrade I: quick answers keep only statements that their cited passages support."""

import json
from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from langchain_core.runnables import RunnableLambda
from research_paper_assistant.core.config import Settings
from research_paper_assistant.evaluation.judge import (
    Judge,
    JudgeConfig,
    JudgeError,
    JudgeUsage,
    SupportVerdict,
)
from research_paper_assistant.schemas.retrieval import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievedSource,
)
from research_paper_assistant.services.answers import NOTHING_VERIFIED, AnswerService
from research_paper_assistant.services.retrieval import RetrievalService
from research_paper_assistant.services.support import SupportChecker, judge_config_for_answers

EXCERPTS = {1: "Capacity decreased by ten percent.", 2: "The cells were cycled 500 times."}
DRAFT = {
    "insufficient_evidence": False,
    "statements": [
        {"text": "Capacity fell by ten percent.", "source_ids": [1]},
        {"text": "The cells lasted 2,000 cycles.", "source_ids": [2]},
    ],
}


def evidence() -> RetrievalResponse:
    paper_id = uuid4()
    return RetrievalResponse(
        question="What changed?",
        paper_ids=[paper_id],
        candidate_count=2,
        sources=[
            RetrievedSource(
                source_id=number,
                paper_id=paper_id,
                paper_title="Battery study",
                page_number=3,
                chunk_id=uuid4(),
                excerpt=text,
                score=0.8,
            )
            for number, text in EXCERPTS.items()
        ],
    )


class FakeChecker(SupportChecker):
    def __init__(self, labels: Sequence[str] | None = None, error: Exception | None = None):
        self.labels = labels
        self.error = error
        self.seen: list[tuple[str, list[str]]] = []

    async def check(
        self, items: Sequence[tuple[str, Sequence[str]]]
    ) -> tuple[list[SupportVerdict], JudgeUsage]:
        self.seen = [(text, list(excerpts)) for text, excerpts in items]
        if self.error is not None:
            raise self.error
        assert self.labels is not None
        verdicts = [SupportVerdict(label=label, reason="r") for label in self.labels]
        return verdicts, JudgeUsage(input_tokens=100, output_tokens=20)


async def answer_with(checker: SupportChecker | None, draft: dict[str, Any] = DRAFT) -> Any:
    found = evidence()
    retrieval = AsyncMock(spec=RetrievalService)
    retrieval.retrieve.return_value = found

    async def generate(_: Any) -> Any:
        return draft

    service = AnswerService(retrieval, RunnableLambda(generate), checker=checker)
    return await service.answer(
        RetrievalRequest(question=found.question, paper_ids=found.paper_ids)
    )


async def test_unsupported_statements_are_dropped_and_listed() -> None:
    checker = FakeChecker(["supported", "unsupported"])
    result = await answer_with(checker)
    assert checker.seen == [
        ("Capacity fell by ten percent.", [EXCERPTS[1]]),
        ("The cells lasted 2,000 cycles.", [EXCERPTS[2]]),
    ]
    assert result.answer == "Capacity fell by ten percent. [1]"
    assert result.unverified == ["The cells lasted 2,000 cycles."]
    assert result.support_check == "checked" and not result.insufficient_evidence
    assert result.usage.llm_calls == 1 and result.usage.input_tokens == 100


async def test_partial_support_counts_as_not_verified() -> None:
    result = await answer_with(FakeChecker(["partial", "supported"]))
    assert result.answer == "The cells lasted 2,000 cycles. [2]"
    assert result.unverified == ["Capacity fell by ten percent."]


async def test_nothing_supported_gives_no_answer_but_lists_the_statements() -> None:
    result = await answer_with(FakeChecker(["unsupported", "unsupported"]))
    assert result.insufficient_evidence and result.answer == NOTHING_VERIFIED
    assert len(result.unverified) == 2


async def test_a_failed_check_keeps_the_answer_and_says_it_is_unchecked() -> None:
    result = await answer_with(FakeChecker(error=JudgeError("judge request failed")))
    assert result.support_check == "unavailable"
    assert result.answer.count("[") == 2 and result.unverified == []


async def test_without_a_checker_answers_are_unchanged() -> None:
    result = await answer_with(None)
    assert result.support_check == "off" and result.answer.count("[") == 2


async def test_abstentions_are_not_checked() -> None:
    checker = FakeChecker(["supported"])
    result = await answer_with(checker, {"insufficient_evidence": True, "statements": []})
    assert checker.seen == [] and result.support_check == "off"


def judge_replying(*replies: dict[str, Any]) -> tuple[Judge, list[str]]:
    sent: list[str] = []
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["messages"][1]["content"])
        body = {
            "choices": [{"message": {"content": json.dumps(queue.pop(0))}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10},
        }
        return httpx.Response(200, json=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Judge(JudgeConfig(), client), sent


def test_batched_judge_returns_verdicts_in_statement_order() -> None:
    judge, sent = judge_replying(
        {
            "verdicts": [
                {"statement": 2, "label": "unsupported", "reason": "500, not 2,000"},
                {"statement": 1, "label": "supported", "reason": "stated"},
            ]
        }
    )
    verdicts, usage = judge.support_batch_with_usage(
        [("A", [EXCERPTS[1]]), ("B", [EXCERPTS[2], EXCERPTS[1]])]
    )
    assert [v.label for v in verdicts] == ["supported", "unsupported"]
    assert usage.input_tokens == 50
    assert "Statement 2: B" in sent[0] and "  [2] Capacity decreased" in sent[0]


def test_batched_judge_retries_a_reply_that_skips_a_statement() -> None:
    skip = {"verdicts": [{"statement": 1, "label": "supported", "reason": ""}]}
    full = {
        "verdicts": [
            {"statement": 1, "label": "supported", "reason": ""},
            {"statement": 2, "label": "partial", "reason": ""},
        ]
    }
    judge, sent = judge_replying(skip, full)
    verdicts, usage = judge.support_batch_with_usage([("A", ["x"]), ("B", ["y"])])
    assert [v.label for v in verdicts] == ["supported", "partial"]
    assert len(sent) == 2 and usage.input_tokens == 100

    judge, _ = judge_replying(skip, skip)
    with pytest.raises(JudgeError, match="statements 1-2"):
        judge.support_batch_with_usage([("A", ["x"]), ("B", ["y"])])


def test_the_check_uses_the_answer_model() -> None:
    local = judge_config_for_answers(Settings(_env_file=None, generation_context_tokens=8192))
    assert local.base_url == "http://127.0.0.1:11434/v1" and local.model == "gemma4:12b"
    # Same context size as the answer call, so Ollama does not reload the model.
    assert local.ollama_num_ctx == 8192
    hosted = judge_config_for_answers(
        Settings(
            _env_file=None,
            model_provider="openai",
            openai_base_url="https://llm.example.com/v1/",
            openai_api_key="sk-test",
            openai_generation_model="hosted-model",
            openai_embedding_model="hosted-embed",
        )
    )
    assert hosted.base_url == "https://llm.example.com/v1" and hosted.model == "hosted-model"
    assert hosted.api_key == "sk-test" and hosted.ollama_num_ctx is None


def test_a_local_ollama_judge_uses_the_apps_context_size_and_no_thinking() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        reply = {"verdicts": [{"statement": 1, "label": "supported", "reason": "stated"}]}
        body = {
            "message": {"role": "assistant", "content": json.dumps(reply)},
            "prompt_eval_count": 70,
            "eval_count": 12,
        }
        return httpx.Response(200, json=body)

    config = JudgeConfig(base_url="http://127.0.0.1:11434/v1", model="m", ollama_num_ctx=16384)
    judge = Judge(config, httpx.Client(transport=httpx.MockTransport(handler)))
    verdicts, usage = judge.support_batch_with_usage([("A", ["x"])])

    assert verdicts[0].label == "supported"
    assert (usage.input_tokens, usage.output_tokens) == (70, 12)
    assert str(seen[0].url) == "http://127.0.0.1:11434/api/chat"
    payload = json.loads(seen[0].content)
    assert payload["options"] == {"temperature": 0, "num_ctx": 16384}
    assert payload["think"] is False and payload["stream"] is False


def test_the_agent_verifier_uses_the_agents_context_size() -> None:
    from research_paper_assistant.agent.verify import judge_config_for_agent

    config = judge_config_for_agent(Settings(_env_file=None, generation_context_tokens=8192))
    assert config.ollama_num_ctx == 8192


async def test_the_agents_single_pass_route_reports_dropped_statements() -> None:
    from typing import cast

    from .agent_fakes import make_service, single_pass_answer, standard_models
    from .test_agent import REQUEST, collect

    answers = AsyncMock(spec=AnswerService)
    answers.answer.return_value = single_pass_answer().model_copy(
        update={"unverified": ["Model B reaches 99%."], "support_check": "checked"}
    )
    models = standard_models(
        structured={"RouteDecision": [{"route": "single_pass", "reason": "lookup"}]}
    )
    service, _ = make_service(models, answers=cast(AnswerService, answers))
    final = (await collect(service.stream(REQUEST)))[-1].data
    assert final["status"] == "partial"
    assert final["unverified"] == ["Model B reaches 99%."]
