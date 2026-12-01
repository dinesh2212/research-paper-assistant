"""Token counting helpers shared by the answer pipeline, the agent and the judge."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult


@dataclass
class TokenTally:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.calls += 1
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))


class UsageCallback(AsyncCallbackHandler):
    """Count model calls and provider-reported tokens for one LangChain invocation."""

    def __init__(self) -> None:
        self.tally = TokenTally()

    async def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        input_tokens = output_tokens = 0
        for generations in response.generations:
            for generation in generations:
                if isinstance(generation, ChatGeneration) and isinstance(
                    generation.message, AIMessage
                ):
                    usage: Mapping[str, Any] = generation.message.usage_metadata or {}
                    input_tokens += int(usage.get("input_tokens", 0))
                    output_tokens += int(usage.get("output_tokens", 0))
        self.tally.add(input_tokens, output_tokens)


# Judge calls made while verifying claims add to the innermost open tally.
_judge_tally: ContextVar[TokenTally | None] = ContextVar("judge_tally", default=None)


@contextmanager
def judge_tally() -> Iterator[TokenTally]:
    tally = TokenTally()
    token = _judge_tally.set(tally)
    try:
        yield tally
    finally:
        _judge_tally.reset(token)


def record_judge_usage(input_tokens: int, output_tokens: int) -> None:
    tally = _judge_tally.get()
    if tally is not None:
        tally.add(input_tokens, output_tokens)
