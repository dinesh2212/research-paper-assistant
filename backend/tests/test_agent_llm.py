"""The agent's model adapter against simulated Ollama and OpenAI-compatible servers."""

import asyncio
import json
from typing import Any, cast

import httpx
import pytest
from langchain_core.messages import HumanMessage
from research_paper_assistant.agent.llm import AgentModelError, build_agent_models
from research_paper_assistant.agent.schemas import Plan, RouteDecision
from research_paper_assistant.agent.tools import TOOL_SPECS
from research_paper_assistant.agent.verify import judge_config_for_agent
from research_paper_assistant.core.config import Settings

PLAN = {"task": "comparison", "aspects": ["method"], "steps": [{"question": "Q", "papers": ["P1"]}]}


def ollama_reply(
    content: str = "", tool_calls: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "model": "test-model",
        "message": message,
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 40,
        "eval_count": 7,
    }


def ollama_models(
    replies: list[dict[str, Any]], calls: list[dict[str, Any]], **settings: Any
) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=replies.pop(0))

    config = Settings(_env_file=None, ollama_generation_model="test-model", **settings)
    return build_agent_models(config, httpx.MockTransport(handler))


async def test_ollama_structured_output_uses_a_grammar_safe_schema() -> None:
    calls: list[dict[str, Any]] = []
    models = ollama_models([ollama_reply(json.dumps(PLAN))], calls)
    plan, usage = await models.structured(Plan, [HumanMessage("plan this")])
    assert plan.steps[0].papers == ["P1"]
    assert (usage.input_tokens, usage.output_tokens) == (40, 7)
    schema = calls[0]["format"]
    assert schema["type"] == "object"
    assert "maxLength" not in json.dumps(schema) and "minLength" not in json.dumps(schema)
    # The schema is also written into the prompt for json_mode providers.
    assert '"task"' in calls[0]["messages"][-1]["content"]


async def test_structured_output_retries_once_then_fails_clearly() -> None:
    calls: list[dict[str, Any]] = []
    models = ollama_models(
        [ollama_reply(json.dumps({"task": "poem"})), ollama_reply(json.dumps(PLAN))], calls
    )
    plan, usage = await models.structured(Plan, [HumanMessage("plan")])
    assert plan.task == "comparison" and len(calls) == 2
    assert usage.input_tokens == 80

    models = ollama_models([ollama_reply("not json"), ollama_reply("{}")], calls)
    with pytest.raises(AgentModelError, match="invalid RouteDecision"):
        await models.structured(RouteDecision, [HumanMessage("route")])


async def test_ollama_tool_calls_are_parsed() -> None:
    calls: list[dict[str, Any]] = []
    reply = ollama_reply(
        tool_calls=[{"function": {"name": "search_papers", "arguments": {"query": "accuracy"}}}]
    )
    models = ollama_models([reply], calls)
    message = await models.with_tools(TOOL_SPECS, [HumanMessage("go")])
    assert message.tool_calls[0]["name"] == "search_papers"
    assert message.tool_calls[0]["args"] == {"query": "accuracy"}
    names = [tool["function"]["name"] for tool in calls[0]["tools"]]
    assert names == ["search_papers", "get_page", "list_papers", "get_metadata"]


async def test_openai_compatible_provider_sends_key_and_parses_replies() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        if body.get("tools"):
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "get_page", "arguments": '{"paper": "P1", "page": 2}'},
                    }
                ],
            }
        else:
            message = {
                "role": "assistant",
                "content": json.dumps({"route": "agent", "reason": "r"}),
            }
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "hosted-model",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34},
            },
        )

    settings = Settings(
        _env_file=None,
        agent_provider="openai",
        agent_base_url="https://llm.example.com/v1",
        agent_model="hosted-model",
        agent_api_key="sk-test",
        agent_structured_output="json_mode",
    )
    models = build_agent_models(settings, httpx.MockTransport(handler))
    decision, usage = await models.structured(RouteDecision, [HumanMessage("route")])
    assert decision.route == "agent" and usage.input_tokens == 30
    message = await models.with_tools(TOOL_SPECS, [HumanMessage("go")])
    assert message.tool_calls[0]["args"] == {"paper": "P1", "page": 2}
    assert seen[0].url.path == "/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer sk-test"
    assert json.loads(seen[0].content)["response_format"] == {"type": "json_object"}


async def test_model_timeout_is_reported() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, json=ollama_reply("{}"))

    settings = Settings(_env_file=None, agent_call_timeout_seconds=0.05)
    models = build_agent_models(settings, httpx.MockTransport(slow))
    with pytest.raises(AgentModelError, match="timed out"):
        await models.with_tools(TOOL_SPECS, [HumanMessage("go")])


def test_verifier_uses_the_agent_endpoint_unless_overridden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("EVAL_JUDGE_BASE_URL", "EVAL_JUDGE_MODEL", "EVAL_JUDGE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    local = judge_config_for_agent(Settings(_env_file=None, agent_model="qwen3:14b"))
    assert local.base_url == "http://127.0.0.1:11434/v1" and local.model == "qwen3:14b"
    hosted = judge_config_for_agent(
        Settings(
            _env_file=None,
            agent_provider="openai",
            agent_base_url="https://llm.example.com/v1/",
            agent_model="hosted-model",
            agent_api_key="sk-test",
        )
    )
    assert hosted.base_url == "https://llm.example.com/v1" and hosted.api_key == "sk-test"
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "judge-model")
    assert judge_config_for_agent(Settings(_env_file=None)).model == "judge-model"


def busy_then_ok(statuses: list[int], seen: list[int]) -> httpx.MockTransport:
    """An OpenAI-compatible server that answers ``statuses`` first, then a route decision."""

    def handler(request: httpx.Request) -> httpx.Response:
        if statuses:
            status = statuses.pop(0)
            seen.append(status)
            body = {"error": {"code": status, "details": [{"retryDelay": "7s"}]}}
            return httpx.Response(status, json=body)
        seen.append(200)
        message = {"role": "assistant", "content": json.dumps({"route": "agent", "reason": "r"})}
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "hosted-model",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )

    return httpx.MockTransport(handler)


HOSTED: dict[str, Any] = {
    "agent_provider": "openai",
    "agent_base_url": "https://llm.example.com/v1",
    "agent_model": "hosted-model",
    "agent_api_key": "sk-test",
    "agent_structured_output": "json_mode",
}


async def test_hosted_agent_waits_out_per_minute_limits() -> None:
    seen: list[int] = []
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    models = build_agent_models(Settings(_env_file=None, **HOSTED), busy_then_ok([429, 503], seen))
    models._sleep = sleep
    decision, _ = await models.structured(RouteDecision, [HumanMessage("route")])
    assert decision.route == "agent"
    assert seen == [429, 503, 200]
    assert waits == [8.0, 8.0]  # Google's retryDelay plus a second, above 2 and 4 s


async def test_hosted_agent_gives_up_after_about_a_minute_of_429s() -> None:
    seen: list[int] = []
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    models = build_agent_models(Settings(_env_file=None, **HOSTED), busy_then_ok([429] * 9, seen))
    models._sleep = sleep
    with pytest.raises(AgentModelError, match="429"):
        await models.structured(RouteDecision, [HumanMessage("route")])
    assert len(seen) == 6 and len(waits) == 5


async def test_hosted_agent_does_not_retry_a_rejected_key() -> None:
    seen: list[int] = []
    models = build_agent_models(Settings(_env_file=None, **HOSTED), busy_then_ok([401], seen))
    with pytest.raises(AgentModelError, match="401"):
        await models.structured(RouteDecision, [HumanMessage("route")])
    assert seen == [401]


async def test_short_server_waits_still_follow_the_backoff_schedule() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"details": [{"retryDelay": "1s"}]}})

    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    models = build_agent_models(Settings(_env_file=None, **HOSTED), httpx.MockTransport(handler))
    models._sleep = sleep
    with pytest.raises(AgentModelError):
        await models.structured(RouteDecision, [HumanMessage("route")])
    assert waits == [2.0, 4.0, 8.0, 16.0, 32.0]


async def test_hosted_calls_are_capped_across_runs() -> None:
    in_flight = 0
    peak = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        message = {"role": "assistant", "content": json.dumps({"route": "agent", "reason": "r"})}
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "hosted-model",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )

    settings = Settings(_env_file=None, openai_max_concurrency=2, **HOSTED)
    models = build_agent_models(settings, httpx.MockTransport(handler))
    await asyncio.gather(
        *(models.structured(RouteDecision, [HumanMessage("route")]) for _ in range(6))
    )
    assert peak == 2


async def test_busy_errors_from_the_real_openai_client_are_retried() -> None:
    """openai 3.x raises errors that carry an httpx2 response, not an httpx one."""

    import httpx2
    import openai
    from langchain_core.runnables import RunnableLambda
    from research_paper_assistant.agent.llm import LangChainModels

    request = httpx2.Request("POST", "https://llm.example.com/v1/chat/completions")
    attempts = 0

    def reply(_: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            response = httpx2.Response(429, request=request, json={"error": {"code": 429}})
            raise openai.RateLimitError("Error code: 429", response=response, body=None)
        return {"parsed": {"route": "agent", "reason": "r"}, "raw": None}

    class Chat:
        def with_structured_output(self, *args: Any, **kwargs: Any) -> Any:
            return RunnableLambda(reply)

    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    models = LangChainModels(cast(Any, Chat()), serialize_calls=False, busy_retries=5, sleep=sleep)
    decision, _ = await models.structured(RouteDecision, [HumanMessage("route")])
    assert decision.route == "agent"
    assert attempts == 3 and waits == [2.0, 4.0]
