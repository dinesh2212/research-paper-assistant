"""Claim verification, reusing the Upgrade C judge so both measure support the same way."""

from collections.abc import Sequence
from typing import Protocol

from anyio import to_thread

from research_paper_assistant.core.config import Settings
from research_paper_assistant.evaluation.judge import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    Judge,
    JudgeConfig,
    JudgeError,
    SupportLabel,
)
from research_paper_assistant.observability.tracing import current_trace
from research_paper_assistant.observability.usage import record_judge_usage


class VerificationError(RuntimeError):
    """The verifier could not judge a claim."""


class ClaimVerifier(Protocol):
    async def support(self, statement: str, excerpts: Sequence[str]) -> tuple[SupportLabel, str]:
        """Return the support label and the verifier's one-sentence reason."""
        ...


class JudgeVerifier:
    """Async wrapper around the synchronous evaluation judge."""

    def __init__(self, judge: Judge) -> None:
        self.judge = judge

    async def support(self, statement: str, excerpts: Sequence[str]) -> tuple[SupportLabel, str]:
        span = current_trace().span(
            "claim_check",
            "generation",
            {"statement": statement, "excerpts": list(excerpts)},
            model=self.judge.config.model,
        )
        try:
            verdict, usage = await to_thread.run_sync(
                self.judge.support_with_usage, statement, list(excerpts), abandon_on_cancel=True
            )
        except JudgeError as exc:
            span.end(error=str(exc))
            raise VerificationError(str(exc)) from exc
        except BaseException as exc:
            span.end(error=f"{type(exc).__name__}: {exc}")
            raise
        record_judge_usage(usage.input_tokens, usage.output_tokens)
        span.end(
            {"label": verdict.label, "reason": verdict.reason},
            usage_details={"input": usage.input_tokens, "output": usage.output_tokens},
        )
        return verdict.label, verdict.reason

    def close(self) -> None:
        self.judge.close()


def judge_config_for_agent(settings: Settings) -> JudgeConfig:
    """Point the judge at the agent's model endpoint unless EVAL_JUDGE_* overrides it."""

    defaults = JudgeConfig.from_env()
    if defaults.base_url != DEFAULT_BASE_URL or defaults.model != DEFAULT_MODEL:
        return defaults
    if settings.agent_provider == "openai":
        key = settings.agent_api_key.get_secret_value() if settings.agent_api_key else None
        return JudgeConfig(
            base_url=settings.agent_base_url.rstrip("/"),
            model=settings.agent_model,
            api_key=key,
            timeout_seconds=settings.agent_call_timeout_seconds,
        )
    return JudgeConfig(
        base_url=f"{settings.ollama_url.rstrip('/')}/v1",
        model=settings.agent_resolved_model,
        ollama_num_ctx=settings.generation_context_tokens,
        timeout_seconds=settings.agent_call_timeout_seconds,
    )
