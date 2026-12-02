"""Agent tools, graph behaviour, budgets, plan approval and the routed API."""

import json
from typing import Any, cast
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import aiosqlite
import httpx
import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import ValidationError
from research_paper_assistant.agent.graph import (
    AgentLimits,
    claims_absence,
    clean_text,
    mask_titles,
    name_papers,
    normalize_plan,
)
from research_paper_assistant.agent.schemas import (
    AgentEvent,
    AgentRequest,
    Plan,
    PlanDecision,
)
from research_paper_assistant.agent.service import (
    AgentRunNotFoundError,
    AgentRunStateError,
    AgentService,
)
from research_paper_assistant.agent.tools import PaperRef, _preview
from research_paper_assistant.core.config import Settings
from research_paper_assistant.evaluation.answers import parse_answer
from research_paper_assistant.main import create_app
from research_paper_assistant.services.answers import AnswerService

from .agent_fakes import (
    PAPER_A,
    PAPER_B,
    AgentModelError,
    FakePageTools,
    FakePapers,
    FakeRetrieval,
    FakeVerifier,
    PaperStateError,
    done,
    extract_by_keyword,
    make_service,
    single_pass_answer,
    standard_models,
    synthesize_from_findings,
    tool_call,
)

REQUEST = AgentRequest(
    question="Compare the methods and accuracy of these papers.", paper_ids=[PAPER_A, PAPER_B]
)
SCOPE = {
    "P1": PaperRef("P1", str(PAPER_A), "Transformers for QA", "a.pdf", 10),
    "P2": PaperRef("P2", str(PAPER_B), "Recurrent QA", "b.pdf", 10),
}


async def collect(events: Any) -> list[AgentEvent]:
    return [event async for event in events]


# --- Tools -----------------------------------------------------------------------


def tools() -> tuple[FakePageTools, FakeRetrieval]:
    retrieval = FakeRetrieval()
    return FakePageTools(cast(Any, FakePapers()), cast(Any, retrieval)), retrieval


async def test_search_is_scoped_and_registers_evidence_once() -> None:
    paper_tools, retrieval = tools()
    first = await paper_tools.execute(
        "search_papers", {"query": "accuracy", "papers": ["p2"]}, SCOPE, []
    )
    assert first.valid and first.new_ids == [1, 2]
    assert retrieval.requests[0].paper_ids == [PAPER_B]
    assert {item["paper_key"] for item in first.evidence} == {"P2"}
    again = await paper_tools.execute("search_papers", {"query": "again"}, SCOPE, first.evidence)
    # Every selected paper is searched, one retrieval each; P2's chunks keep their ids.
    assert [r.paper_ids for r in retrieval.requests[1:]] == [[PAPER_A], [PAPER_B]]
    assert again.new_ids == [3, 4, 1, 2]
    assert len(again.evidence) == 4
    passages = json.loads(again.content)
    assert passages[0] == {
        "evidence": 3,
        "paper": "P1",
        "page": 2,
        "section": None,
        "text": "Model A uses a transformer encoder.",
    }


@pytest.mark.parametrize(
    ("name", "args", "message"),
    [
        ("delete_paper", {}, "unknown tool"),
        ("search_papers", {"query": ""}, "invalid arguments"),
        ("search_papers", {"query": "x", "papers": ["P7"]}, "not selected"),
        ("search_papers", {"query": "x", "extra": 1}, "invalid arguments"),
        ("get_page", {"paper": "P1", "page": 11}, "has 10 pages"),
        ("get_page", {"paper": "P1", "page": 3}, "no extractable text"),
        ("get_metadata", {"paper": "P3"}, "not selected"),
    ],
)
async def test_invalid_tool_calls_return_correctable_errors(
    name: str, args: dict[str, Any], message: str
) -> None:
    paper_tools, retrieval = tools()
    outcome = await paper_tools.execute(name, args, SCOPE, [])
    assert not outcome.valid and outcome.evidence == []
    assert message in json.loads(outcome.content)["error"]
    assert retrieval.requests == []


async def test_page_metadata_and_listing_tools() -> None:
    paper_tools, _ = tools()
    page = await paper_tools.execute("get_page", {"paper": "P1", "page": 5}, SCOPE, [])
    assert page.valid and page.new_ids == [1]
    assert page.evidence[0]["origin"] == "page" and page.evidence[0]["chunk_id"] is None
    repeat = await paper_tools.execute("get_page", {"paper": "p1", "page": 5}, SCOPE, page.evidence)
    assert repeat.new_ids == [1] and len(repeat.evidence) == 1
    metadata = json.loads(
        (await paper_tools.execute("get_metadata", {"paper": "P2"}, SCOPE, [])).content
    )
    assert metadata == {"paper": "P2", "title": "Recurrent QA", "file_name": "b.pdf", "pages": 10}
    listing = json.loads((await paper_tools.execute("list_papers", {}, SCOPE, [])).content)
    assert [item["paper"] for item in listing] == ["P1", "P2"]


def test_plan_normalization_and_marker_cleaning() -> None:
    plan = normalize_plan(
        Plan.model_validate(
            {
                "task": "comparison",
                "aspects": ["Method", "method", "  Result  "],
                "steps": [{"question": "Q", "papers": ["p2", "P9", "P2"]}],
            }
        ),
        ["P1", "P2"],
        "question",
    )
    assert plan.aspects == ["method", "result"]
    assert plan.steps[0].papers == ["P2"]
    empty = normalize_plan(Plan(task="multi_part", aspects=[], steps=[]), ["P1", "P2"], "Q")
    assert [step.papers for step in empty.steps] == [["P1"], ["P2"]]
    assert empty.aspects[0] == "method"
    assert clean_text("Accuracy is 91% [1] [2, 3].") == "Accuracy is 91% ."
    with pytest.raises(ValidationError):
        Plan.model_validate({"task": "poem"})


# --- Graph -----------------------------------------------------------------------


async def test_agent_run_end_to_end_with_streamed_events() -> None:
    models = standard_models(
        tool_replies=[
            tool_call(
                "search_papers", {"query": "method and accuracy", "papers": ["P1", "P2"], "k": 8}
            ),
            done(),
        ]
    )
    verifier = FakeVerifier()
    service, _ = make_service(models, verifier)
    events = await collect(service.stream(REQUEST))
    types = [event.type for event in events]
    assert types[0] == "route" and events[0].data["route"] == "agent"
    assert events[0].data["run_id"] == events[-1].data["run_id"] is not None
    assert types[1] == "plan"
    assert types.index("tool_call") < types.index("findings") < types.index("synthesis")
    assert types[-2:] == ["verification", "final"]

    final = events[-1].data
    assert final["status"] == "completed" and final["route"] == "agent"
    assert final["unverified"] == [] and final["stop_reason"] is None
    statements = parse_answer(final["answer"])
    assert [s.source_ids for s in statements] == [(2,), (4,)]
    assert "[9]" not in final["answer"]
    by_id = {source["source_id"]: source for source in final["sources"]}
    assert by_id[2]["page_number"] == 5 and by_id[4]["page_number"] == 7
    table = final["comparison"]
    assert table["columns"] == ["method", "result"]
    assert [row["paper_id"] for row in table["rows"]] == [str(PAPER_A), str(PAPER_B)]
    assert table["rows"][1]["cells"][0] == {
        "text": "Model B uses a recurrent network.",
        "source_ids": [3],
        "verified": True,
    }
    usage = final["usage"]
    assert usage["tool_calls"] == 1 and usage["invalid_tool_calls"] == 0
    assert usage["fallback_searches"] == 0 and usage["verify_rounds"] == 1
    # router, planner, 2 research turns, 2 extractions, synthesis
    assert usage["llm_calls"] == 7
    assert usage["judge_calls"] == len(verifier.calls) == 6
    assert usage["input_tokens"] > 0


async def test_coverage_searches_papers_the_model_skipped() -> None:
    models = standard_models(tool_replies=[done()])
    service, retrieval = make_service(models)
    final = await service.run(REQUEST.model_copy(update={"mode": "agent"}))
    assert final.status == "completed"
    # Two plan steps cover each paper, so each paper gets up to two direct searches.
    assert final.usage.fallback_searches == 4 and final.usage.tool_calls == 0
    assert [r.paper_ids for r in retrieval.requests] == [[PAPER_A]] * 2 + [[PAPER_B]] * 2
    assert final.route_reason == "mode set by the request"
    assert "RouteDecision" not in models.calls


async def test_unsupported_claim_triggers_replan_then_is_dropped() -> None:
    def rule(text: str, call: int) -> str:
        return "unsupported" if "84%" in text else "supported"

    verifier = FakeVerifier(rule)
    service, _ = make_service(standard_models(), verifier, AgentLimits(max_verify_rounds=2))
    final = await service.run(REQUEST)
    assert final.status == "partial"
    assert final.usage.verify_rounds == 2
    assert models_calls(service).count("Plan") == 2
    assert "84%" not in final.answer and "91%" in final.answer
    assert any("84%" in item for item in final.unverified)
    assert any(item.startswith("Recurrent QA — result:") for item in final.unverified)
    cell = final.comparison.rows[1].cells[1] if final.comparison else None
    assert cell is not None and cell.verified is False and cell.text is None
    # Verdicts are cached: round two re-judges nothing it already judged.
    assert len(verifier.calls) == len(set(verifier.calls))


def models_calls(service: Any) -> list[str]:
    return cast(list[str], service.models.calls)


async def test_tool_budget_stops_research_and_marks_partial() -> None:
    looping = [tool_call("search_papers", {"query": f"q{i}"}) for i in range(5)]
    models = standard_models(tool_replies=looping)
    service, _ = make_service(models, limits=AgentLimits(max_tool_calls=2))
    final = await service.run(REQUEST)
    assert final.usage.tool_calls == 2
    assert final.stop_reason == "tool-call budget reached"
    assert final.status == "partial"


async def test_invalid_tool_calls_are_counted_and_fed_back() -> None:
    models = standard_models(
        tool_replies=[
            tool_call("search_papers", {"query": "x", "papers": ["P5"]}),
            tool_call("get_page", {"paper": "P1", "page": 5}),
            done(),
        ]
    )
    service, _ = make_service(models)
    final = await service.run(REQUEST)
    assert final.usage.tool_calls == 2 and final.usage.invalid_tool_calls == 1
    assert any(source.origin == "page" for source in final.sources)


async def test_all_claims_unsupported_means_insufficient_evidence() -> None:
    service, _ = make_service(
        standard_models(),
        FakeVerifier(lambda text, call: "partial"),
        AgentLimits(max_verify_rounds=1),
    )
    final = await service.run(REQUEST)
    assert final.status == "insufficient_evidence" and final.insufficient_evidence
    assert final.answer.startswith("The selected papers do not provide")
    assert final.unverified


async def test_model_failures_fall_back_safely() -> None:
    answers = AsyncMock(spec=AnswerService)
    answers.answer.return_value = single_pass_answer()
    models = standard_models(structured={"RouteDecision": [AgentModelError("offline")]})
    service, _ = make_service(models, answers=cast(AnswerService, answers))
    final = await service.run(REQUEST)
    assert final.route == "single_pass" and final.run_id is None
    assert final.route_reason.startswith("router unavailable")

    models = standard_models(
        structured={"Plan": [AgentModelError("bad json")]},
        tool_replies=[AgentModelError("no tool support")],
    )
    service, _ = make_service(models)
    final = await service.run(REQUEST)
    assert final.status == "completed"
    assert final.plan is not None and final.plan.task == "comparison"
    assert final.usage.fallback_searches == 2


async def test_single_pass_route_wraps_the_existing_answer() -> None:
    answers = AsyncMock(spec=AnswerService)
    answers.answer.return_value = single_pass_answer()
    models = standard_models(
        structured={"RouteDecision": [{"route": "single_pass", "reason": "lookup"}]}
    )
    service, _ = make_service(models, answers=cast(AnswerService, answers))
    events = await collect(service.stream(REQUEST))
    assert [event.type for event in events] == ["route", "final"]
    final = events[-1].data
    assert (
        final["route"] == "single_pass" and final["answer"] == "Model A reaches 91% accuracy. [1]"
    )
    assert final["sources"][0]["origin"] == "search"
    assert final["usage"]["llm_calls"] == 2
    sent = answers.answer.call_args.args[0]
    assert sent.question == REQUEST.question and sent.paper_ids == REQUEST.paper_ids


async def test_unready_or_unknown_papers_are_rejected_before_routing() -> None:
    models = standard_models()
    service, _ = make_service(models, papers=FakePapers({PAPER_A: "ready", PAPER_B: "processing"}))
    with pytest.raises(PaperStateError):
        await service.run(REQUEST)
    assert models.calls == []


async def test_plan_approval_pause_resume_and_reject() -> None:
    models = standard_models()
    service, _ = make_service(models)
    request = REQUEST.model_copy(update={"require_plan_approval": True, "mode": "agent"})
    events = await collect(service.stream(request))
    assert [event.type for event in events][-2:] == ["awaiting_approval", "final"]
    paused = events[-1].data
    assert paused["status"] == "awaiting_approval" and paused["plan"]["task"] == "comparison"
    run_id = UUID(paused["run_id"])
    assert (await service.status(run_id)).status == "awaiting_approval"
    assert "tools" not in models.calls

    edited = Plan(task="comparison", aspects=["result"], steps=[])
    final = await service.resume_run(run_id, PlanDecision(approved=True, plan=edited))
    assert final.status == "completed" and final.comparison is not None
    assert final.comparison.columns == ["result"]
    status = await service.status(run_id)
    assert status.status == "finished" and status.result is not None
    with pytest.raises(AgentRunStateError):
        await service.resume_run(run_id, PlanDecision(approved=True))
    with pytest.raises(AgentRunNotFoundError):
        await service.status(uuid4())

    events = await collect(service.stream(request))
    rejected = await service.resume_run(
        UUID(events[-1].data["run_id"]), PlanDecision(approved=False)
    )
    assert rejected.status == "rejected" and rejected.answer == ""


# --- API -------------------------------------------------------------------------


def client_for(service: Any, **settings: Any) -> httpx.AsyncClient:
    app = create_app(Settings(_env_file=None, **settings), agent_service=service)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


async def test_agent_api_json_stream_and_errors() -> None:
    service, _ = make_service(standard_models())
    body = REQUEST.model_dump(mode="json")
    async with client_for(service) as client:
        response = await client.post("/api/v1/agent/answers", json=body)
        assert response.status_code == 200
        assert response.json()["status"] == "completed"

        cast(Any, service.models).structured_replies["RouteDecision"] = [
            {"route": "agent", "reason": "x"}
        ]
        response = await client.post("/api/v1/agent/answers/stream", json=body)
        assert response.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(response.text)
        assert events[0][0] == "route" and events[-1][0] == "final"

        missing = {**body, "paper_ids": [str(uuid4())]}
        assert (await client.post("/api/v1/agent/answers", json=missing)).status_code == 404
        streamed = parse_sse((await client.post("/api/v1/agent/answers/stream", json=missing)).text)
        assert streamed == [("error", {"detail": "Paper not found"})]
        assert (await client.get(f"/api/v1/agent/runs/{uuid4()}")).status_code == 404
        resume = await client.post(f"/api/v1/agent/runs/{uuid4()}/resume", json={"approved": True})
        assert resume.status_code == 404
        invalid = await client.post("/api/v1/agent/answers", json={**body, "mode": "fast"})
        assert invalid.status_code == 422
        config = (await client.get("/api/v1/agent/config")).json()
        assert config["enabled"] is True and config["max_verify_rounds"] == 3


async def test_agent_api_plan_approval_flow() -> None:
    service, _ = make_service(standard_models())
    body = {**REQUEST.model_dump(mode="json"), "mode": "agent", "require_plan_approval": True}
    async with client_for(service) as client:
        paused = (await client.post("/api/v1/agent/answers", json=body)).json()
        assert paused["status"] == "awaiting_approval"
        run = f"/api/v1/agent/runs/{paused['run_id']}"
        assert (await client.get(run)).json()["status"] == "awaiting_approval"
        events = parse_sse(
            (await client.post(f"{run}/resume/stream", json={"approved": True})).text
        )
        assert events[-1][0] == "final" and events[-1][1]["status"] == "completed"
        again = await client.post(f"{run}/resume", json={"approved": True})
        assert again.status_code == 409


async def test_agent_routes_are_not_mounted_when_disabled() -> None:
    app = create_app(Settings(_env_file=None))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/api/v1/agent/answers", json={})
        config = await client.get("/api/v1/agent/config")
    assert response.status_code == 404 and config.status_code == 404


def test_hosted_agent_settings_require_endpoint_and_model() -> None:
    with pytest.raises(ValidationError, match="AGENT_BASE_URL"):
        Settings(_env_file=None, agent_enabled=True, agent_provider="openai")
    settings = Settings(
        _env_file=None,
        agent_enabled=True,
        agent_provider="openai",
        agent_base_url="https://api.example.com/v1",
        agent_model="some-model",
        agent_api_key="secret",
    )
    assert settings.agent_resolved_model == "some-model"
    assert "secret" not in repr(settings)
    assert Settings(_env_file=None).agent_resolved_model == "gemma4:12b"


async def test_paused_run_survives_a_restart_with_the_sqlite_checkpointer(tmp_path: Any) -> None:
    path = str(tmp_path / "checkpoints.db")

    def service_with(saver: AsyncSqliteSaver) -> AgentService:
        papers = FakePapers()
        return AgentService(
            cast(Any, papers),
            cast(Any, AsyncMock(spec=AnswerService)),
            standard_models(),
            FakePageTools(cast(Any, papers), cast(Any, FakeRetrieval())),
            FakeVerifier(),
            saver,
        )

    request = REQUEST.model_copy(update={"mode": "agent", "require_plan_approval": True})
    async with aiosqlite.connect(path) as connection:
        saver = AsyncSqliteSaver(connection)
        await saver.setup()
        paused = await service_with(saver).run(request)
    assert paused.status == "awaiting_approval" and paused.run_id is not None

    async with aiosqlite.connect(path) as connection:
        restarted = service_with(AsyncSqliteSaver(connection))
        assert (await restarted.status(paused.run_id)).status == "awaiting_approval"
        final = await restarted.resume_run(paused.run_id, PlanDecision(approved=True))
    assert final.status == "completed" and final.question == REQUEST.question


def test_leftover_paper_keys_become_titles() -> None:
    papers = [{"key": "P1", "title": "Transformers [2] for QA"}, {"key": "P2", "title": "RNN QA"}]
    text = "P1 beats P2 on SQuAD, unlike P12 or HP1."
    assert name_papers(text, papers) == (
        '"Transformers for QA" beats "RNN QA" on SQuAD, unlike P12 or HP1.'
    )


async def test_statements_name_papers_and_verifier_errors_are_reported() -> None:
    def rule(text: str, call: int) -> str:
        return "error" if "transformer" in text else "supported"

    service, _ = make_service(standard_models(), FakeVerifier(rule))
    events = await collect(service.stream(REQUEST))
    final = events[-1].data
    assert '"Transformers for QA" result:' in final["answer"] and "P1 " not in final["answer"]
    verification = [event.data for event in events if event.type == "verification"]
    # Verifier errors are reported with their cause and do not trigger re-planning.
    assert len(verification) == 1 and verification[0]["replan"] is False
    assert verification[0]["failed"][0]["reason"].startswith("verifier error:")
    assert final["unverified"] == [
        "Transformers for QA — method: Model A uses a transformer encoder."
        " (verifier error: judge returned unusable output)"
    ]


async def test_replanning_stops_when_a_round_does_not_help() -> None:
    verifier = FakeVerifier(lambda text, call: "unsupported" if "84%" in text else "supported")
    service, _ = make_service(standard_models(), verifier, AgentLimits(max_verify_rounds=5))
    final = await service.run(REQUEST)
    # Round 1 fails two claims; round 2 fails the same two, so it stops there.
    assert final.usage.verify_rounds == 2 and final.status == "partial"


def test_titles_are_hidden_from_the_verifier_only() -> None:
    papers = [
        {"key": "P1", "title": "Meeting Agenda | TheWrap🌯"},
        {"key": "P2", "title": "Kelly criterion for Ensemble learning"},
    ]
    text = (
        '"Meeting Agenda | TheWrap🌯" offers analytics, Meeting agenda | TheWrap lists trades, '
        "and Kelly Criterion for Ensemble Learning uses REINFORCE."
    )
    assert mask_titles(text, papers) == (
        "document P1 offers analytics, document P1 lists trades, and document P2 uses REINFORCE."
    )
    assert mask_titles("No titles here.", papers) == "No titles here."


async def test_verifier_sees_claims_without_paper_titles() -> None:
    verifier = FakeVerifier()
    service, _ = make_service(standard_models(), verifier)
    final = await service.run(REQUEST)
    assert '"Transformers for QA" result:' in final.answer
    statements = [call for call in verifier.calls if "result:" in call]
    assert statements and all(
        call.startswith(("document P1 result:", "document P2 result:")) for call in statements
    )
    assert not any(
        "Transformers for QA" in call or "Recurrent QA" in call for call in verifier.calls
    )


async def test_the_best_verification_round_is_kept() -> None:
    synth_calls = 0

    def rewording_synthesis(messages: Any) -> dict[str, Any]:
        nonlocal synth_calls
        synth_calls += 1
        result = synthesize_from_findings(messages)
        if synth_calls > 1:
            for statement in result["statements"]:
                statement["text"] += " (reworded)"
        return result

    def rule(text: str, call: int) -> str:
        # Round 1 fails only the 84% claims; every reworded claim fails.
        return "unsupported" if "84%" in text or "reworded" in text else "supported"

    models = standard_models(structured={"Synthesis": rewording_synthesis})
    service, _ = make_service(models, FakeVerifier(rule), AgentLimits(max_verify_rounds=3))
    final = await service.run(REQUEST)
    assert final.usage.verify_rounds == 2
    assert final.verified_round == 1
    assert "91%" in final.answer and "reworded" not in final.answer
    assert not any("reworded" in item for item in final.unverified)


@pytest.mark.parametrize("papers", ["P2", "[P2]", "p2", '["P2"]', "P2,"])
async def test_paper_lists_sent_as_text_are_accepted(papers: str) -> None:
    paper_tools, retrieval = tools()
    outcome = await paper_tools.execute(
        "search_papers", {"query": "q", "papers": papers}, SCOPE, []
    )
    assert outcome.valid
    assert retrieval.requests[0].paper_ids == [PAPER_B]
    page = await paper_tools.execute("get_page", {"paper": "[P1]", "page": 5}, SCOPE, [])
    assert page.valid


def test_long_passages_are_previewed_for_the_model() -> None:
    long_text = "word " * 400
    assert len(_preview(long_text)) <= 602 and _preview(long_text).endswith("…")
    assert _preview("short") == "short"


def test_claims_about_what_a_paper_does_not_say_are_detected() -> None:
    assert claims_absence("The document does not explicitly state numerical results.")
    assert claims_absence("Results are not reported in the paper.")
    assert not claims_absence("Model A reaches 91% accuracy and does well on SQuAD.")


async def test_absence_claims_are_dropped_before_verification() -> None:
    def extract(messages: Any) -> dict[str, Any]:
        result = extract_by_keyword(messages)
        # First in the list, so only the absence filter (not the one-per-aspect rule) drops it.
        result["findings"].insert(
            0,
            {"aspect": "result", "text": "The document does not report results.", "evidence": [1]},
        )
        return result

    verifier = FakeVerifier()
    service, _ = make_service(standard_models(structured={"PaperFindings": extract}), verifier)
    final = await service.run(REQUEST)
    assert not any("does not report" in call for call in verifier.calls)
    assert "does not report" not in final.answer


async def test_no_new_round_once_the_tool_budget_is_spent() -> None:
    verifier = FakeVerifier(lambda text, call: "unsupported" if "84%" in text else "supported")
    models = standard_models(tool_replies=[tool_call("search_papers", {"query": "q"})])
    service, _ = make_service(models, verifier, AgentLimits(max_tool_calls=1, max_verify_rounds=3))
    final = await service.run(REQUEST)
    assert final.usage.tool_calls == 1
    assert final.usage.verify_rounds == 1 and final.status == "partial"


async def test_long_page_reply_is_valid_json_and_matches_its_cited_excerpt() -> None:
    paper_tools, _ = tools()
    text = ('A quoted "value" and a newline\n' * 300) + "tail"
    paper_tools._pages = AsyncMock(return_value={5: text})  # type: ignore[method-assign]
    outcome = await paper_tools.execute("get_page", {"paper": "P1", "page": 5}, SCOPE, [])
    payload = json.loads(outcome.content)
    assert outcome.valid and payload["truncated"] is True
    assert payload["text"] == outcome.evidence[0]["excerpt"] == text[:4000]


def test_marker_cleaning_preserves_mathematical_intervals() -> None:
    assert clean_text("Mask rates U[0, 1] and U[0.3, 0.8]. [1]") == (
        "Mask rates U[0, 1] and U[0.3, 0.8]."
    )


async def test_no_calls_after_step_budget_is_reached() -> None:
    models = standard_models()
    service, retrieval = make_service(models, limits=AgentLimits(max_steps=1))
    result = await service.run(REQUEST.model_copy(update={"mode": "agent"}))
    assert models.calls == ["Plan"]
    assert not retrieval.requests
    assert result.stop_reason == "step budget reached"


async def test_token_budget_is_checked_between_per_paper_extractions() -> None:
    models = standard_models(tool_replies=[done()])
    service, _ = make_service(models, limits=AgentLimits(token_budget=200))
    result = await service.run(REQUEST.model_copy(update={"mode": "agent"}))
    assert models.calls.count("PaperFindings") == 1
    assert "Synthesis" not in models.calls
    assert result.stop_reason == "token budget reached"
    assert not result.answer or result.insufficient_evidence


async def test_fallback_searches_respect_the_tool_budget() -> None:
    service, retrieval = make_service(
        standard_models(tool_replies=[done()]), limits=AgentLimits(max_tool_calls=1)
    )
    result = await service.run(REQUEST.model_copy(update={"mode": "agent"}))
    assert result.usage.fallback_searches == len(retrieval.requests) == 1
    assert result.stop_reason == "tool-call budget reached"


async def test_total_deadline_stops_a_slow_model_and_persists_the_result() -> None:
    import asyncio

    models = standard_models()
    models.with_tools = AsyncMock(side_effect=lambda *args: None)  # type: ignore[method-assign]

    async def slow(*args: Any) -> Any:
        await asyncio.Event().wait()

    models.with_tools.side_effect = slow
    service, _ = make_service(models, limits=AgentLimits(timeout_seconds=0.05))
    result = await asyncio.wait_for(
        service.run(REQUEST.model_copy(update={"mode": "agent"})), timeout=2
    )
    assert result.stop_reason == "time budget reached" and result.run_id is not None
    status = await service.status(result.run_id)
    assert status.status == "finished" and status.result is not None
    assert status.result.stop_reason == "time budget reached"


async def test_closing_the_listener_does_not_cancel_the_run() -> None:
    import asyncio

    service, _ = make_service(standard_models())
    released, finished = asyncio.Event(), asyncio.Event()

    async def events() -> Any:
        yield AgentEvent(type="route", data={})
        await released.wait()
        finished.set()
        yield AgentEvent(type="final", data={})

    listener = service.detached(events())
    assert (await anext(listener)).type == "route"
    await listener.aclose()
    released.set()
    await asyncio.wait_for(finished.wait(), timeout=1)
    await service.close()
    assert not service._stream_tasks


async def test_verification_keeps_paper_attribution_when_hiding_titles() -> None:
    verifier = FakeVerifier()
    models = standard_models(
        structured={
            "Synthesis": [
                {
                    "insufficient_evidence": False,
                    "statements": [
                        {"text": "Recurrent QA reaches 91% accuracy.", "evidence": [2]},
                    ],
                },
            ]
        }
    )
    seen: list[tuple[str, list[str]]] = []

    async def inspect(statement: str, excerpts: Any) -> Any:
        seen.append((statement, list(excerpts)))
        if "document P2" in statement and not any("Source document P2:" in e for e in excerpts):
            return "unsupported", "The cited document is P1, not P2."
        return "supported", ""

    verifier.support = inspect  # type: ignore[method-assign]
    service, _ = make_service(models, verifier, limits=AgentLimits(max_verify_rounds=1))
    result = await service.run(REQUEST)
    statement, excerpts = seen[-1]
    assert statement == "document P2 reaches 91% accuracy."
    assert excerpts[0].startswith("Source document P1:")
    assert "Recurrent QA reaches 91%" not in result.answer
    assert any("Recurrent QA reaches 91%" in claim for claim in result.unverified)


async def test_agent_runs_cost_more_request_units_than_single_pass() -> None:
    service, _ = make_service(standard_models())
    body = REQUEST.model_dump(mode="json")
    single = {**body, "mode": "single_pass"}
    settings = Settings(
        _env_file=None,
        rate_limit_enabled=True,
        rate_limit_per_hour=12,
        rate_limit_agent_cost=10,
    )
    app = create_app(settings, agent_service=service)
    # The fake single-pass path is not wired up here; only the limit decision matters.
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/api/v1/agent/answers", json=body)).status_code == 200
        assert (await client.post("/api/v1/agent/answers", json=single)).status_code != 429
        assert (await client.post("/api/v1/agent/answers", json=single)).status_code != 429
        refused = await client.post("/api/v1/agent/answers/stream", json=single)
        assert refused.status_code == 429
        again = await client.post("/api/v1/agent/answers", json=body)
        assert again.status_code == 429 and "per hour" in again.json()["detail"]
