"""Check that each statement of a quick answer is supported by the passages it cites.

One request judges every statement at once, with the same labels as the agent's
verifier and the evaluation judge, so all three measure support the same way.
"""

from collections.abc import Sequence

from anyio import to_thread

from research_paper_assistant.core.config import Settings
from research_paper_assistant.evaluation.judge import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    Judge,
    JudgeConfig,
    JudgeUsage,
    SupportVerdict,
)


class SupportChecker:
    """Async wrapper around the judge's batched support check."""

    def __init__(self, judge: Judge) -> None:
        self.judge = judge

    @property
    def model(self) -> str:
        return self.judge.config.model

    async def check(
        self, items: Sequence[tuple[str, Sequence[str]]]
    ) -> tuple[list[SupportVerdict], JudgeUsage]:
        return await to_thread.run_sync(
            self.judge.support_batch_with_usage, list(items), abandon_on_cancel=True
        )

    def close(self) -> None:
        self.judge.close()


def judge_config_for_answers(settings: Settings) -> JudgeConfig:
    """Use the answer model's endpoint unless EVAL_JUDGE_* points elsewhere."""

    defaults = JudgeConfig.from_env()
    if defaults.base_url != DEFAULT_BASE_URL or defaults.model != DEFAULT_MODEL:
        return defaults
    if settings.hosted_models:
        key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
        return JudgeConfig(
            base_url=settings.openai_base_url.rstrip("/"),
            model=settings.openai_generation_model,
            api_key=key,
            timeout_seconds=settings.generation_timeout_seconds,
        )
    return JudgeConfig(
        base_url=f"{settings.ollama_url.rstrip('/')}/v1",
        model=settings.ollama_generation_model,
        ollama_num_ctx=settings.generation_context_tokens,
        timeout_seconds=settings.generation_timeout_seconds,
    )
