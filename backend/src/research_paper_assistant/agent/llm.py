"""Chat models for the agent: local Ollama by default, any OpenAI-compatible API by config.

The agent talks to models through the small ``AgentModels`` protocol, so tests can
script replies without a model server and the graph code stays provider-neutral.
"""

import asyncio
import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.runnables.config import var_child_runnable_config
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr, ValidationError

from research_paper_assistant.core.config import Settings
from research_paper_assistant.observability.tracing import current_trace


class AgentModelError(RuntimeError):
    """The model was unreachable, timed out, or returned output that failed validation."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


def message_usage(message: BaseMessage | None) -> Usage:
    """Token counts reported by the provider, or a 4-characters-per-token estimate."""

    if isinstance(message, AIMessage) and message.usage_metadata:
        return Usage(
            int(message.usage_metadata.get("input_tokens", 0)),
            int(message.usage_metadata.get("output_tokens", 0)),
        )
    if message is None:
        return Usage()
    text = message.content if isinstance(message.content, str) else json.dumps(message.content)
    return Usage(0, len(text) // 4)


def grammar_safe_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema without string length bounds, which Ollama's grammar compiler rejects.

    Lengths are still enforced when the reply is validated against ``model``.
    """

    schema = copy.deepcopy(model.model_json_schema())

    def strip(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("maxLength", None)
            node.pop("minLength", None)
            for value in node.values():
                strip(value)
        elif isinstance(node, list):
            for value in node:
                strip(value)

    strip(schema)
    return schema


def tool_spec(name: str, model: type[BaseModel]) -> dict[str, Any]:
    """OpenAI-style function definition built from a Pydantic input model."""

    parameters = grammar_safe_schema(model)
    parameters.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": (model.__doc__ or name).strip(),
            "parameters": parameters,
        },
    }


class AgentModels(Protocol):
    async def structured[M: BaseModel](
        self, schema: type[M], messages: Sequence[BaseMessage]
    ) -> tuple[M, Usage]:
        """Return a validated ``schema`` instance and the call's token usage."""
        ...

    async def with_tools(
        self, tools: Sequence[dict[str, Any]], messages: Sequence[BaseMessage]
    ) -> AIMessage:
        """One tool-calling turn; the reply may contain ``tool_calls``."""
        ...


class LangChainModels:
    """``AgentModels`` over a LangChain chat model."""

    def __init__(
        self,
        chat: BaseChatModel,
        structured_method: str = "json_schema",
        call_timeout_seconds: float = 180,
        serialize_calls: bool = True,
        max_attempts: int = 2,
    ) -> None:
        self.chat = chat
        self.structured_method = structured_method
        self.call_timeout_seconds = call_timeout_seconds
        self.max_attempts = max_attempts
        # A local model serves one request at a time well; hosted APIs do not need this.
        self._lock: asyncio.Lock | None = asyncio.Lock() if serialize_calls else None

    async def _invoke(self, runnable: Any, messages: Sequence[BaseMessage]) -> Any:
        # Inside the agent graph, calls inherit the graph's callbacks (and so nest in
        # its trace). Outside it (the router), attach the request's trace directly.
        config: dict[str, Any] | None = None
        if var_child_runnable_config.get() is None:
            callbacks = current_trace().callbacks()
            if callbacks:
                config = {"callbacks": callbacks}
        try:
            async with asyncio.timeout(self.call_timeout_seconds):
                if self._lock is None:
                    return await runnable.ainvoke(list(messages), config)
                async with self._lock:
                    return await runnable.ainvoke(list(messages), config)
        except TimeoutError as exc:
            raise AgentModelError("The agent model timed out") from exc
        except AgentModelError:
            raise
        except Exception as exc:  # provider and transport errors vary by client
            raise AgentModelError(f"The agent model request failed: {exc}") from exc

    async def structured[M: BaseModel](
        self, schema: type[M], messages: Sequence[BaseMessage]
    ) -> tuple[M, Usage]:
        json_schema = grammar_safe_schema(schema)
        # Spell the schema out too: json_mode providers only see the prompt.
        guide = SystemMessage(
            "Reply with one JSON object matching this JSON schema:\n"
            + json.dumps(json_schema, ensure_ascii=False)
        )
        runnable = self.chat.with_structured_output(
            json_schema, method=self.structured_method, include_raw=True
        )
        total = Usage()
        last_error: Exception | None = None
        for _ in range(self.max_attempts):
            output = await self._invoke(runnable, [*messages, guide])
            usage = message_usage(output.get("raw") if isinstance(output, dict) else None)
            total.input_tokens += usage.input_tokens
            total.output_tokens += usage.output_tokens
            parsed = output.get("parsed") if isinstance(output, dict) else output
            try:
                if parsed is None:
                    raise ValueError(f"unparseable reply: {output.get('parsing_error')}")
                return schema.model_validate(parsed), total
            except (ValidationError, ValueError) as exc:
                last_error = exc
        raise AgentModelError(f"The agent model returned invalid {schema.__name__}: {last_error}")

    async def with_tools(
        self, tools: Sequence[dict[str, Any]], messages: Sequence[BaseMessage]
    ) -> AIMessage:
        reply = await self._invoke(self.chat.bind_tools(list(tools)), messages)
        if not isinstance(reply, AIMessage):
            raise AgentModelError("The agent model returned no message")
        return reply


def build_agent_models(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> LangChainModels:
    """Create the configured chat model. ``transport`` lets tests fake the server."""

    chat: BaseChatModel
    if settings.agent_provider == "openai":
        chat = ChatOpenAI(
            model=settings.agent_model,
            base_url=settings.agent_base_url,
            # Self-hosted OpenAI-compatible servers often need no key; the client needs one.
            api_key=settings.agent_api_key or SecretStr("not-set"),
            temperature=settings.agent_temperature,
            timeout=settings.agent_call_timeout_seconds,
            # The client waits and retries on 429, which free tiers send often.
            max_retries=3,
            http_async_client=httpx.AsyncClient(transport=transport) if transport else None,
        )
    else:
        chat = ChatOllama(
            model=settings.agent_resolved_model,
            base_url=settings.ollama_url,
            temperature=settings.agent_temperature,
            reasoning=False,
            num_ctx=settings.generation_context_tokens,
            num_predict=2048,
            client_kwargs={"timeout": settings.agent_call_timeout_seconds},
            async_client_kwargs={"transport": transport} if transport is not None else {},
        )
    return LangChainModels(
        chat,
        structured_method=settings.agent_structured_output,
        call_timeout_seconds=settings.agent_call_timeout_seconds,
        serialize_calls=settings.agent_provider == "ollama",
    )
