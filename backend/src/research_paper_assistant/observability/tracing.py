"""Optional Langfuse tracing: one trace per request, with child spans and generations.

Observations are always created with an explicit parent rather than through the
OpenTelemetry "current span", because agent runs stream across many awaits and
tasks where an implicit current span would be lost or mixed between requests.
With no Langfuse keys configured every call here is a cheap no-op.
"""

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.callbacks import BaseCallbackHandler

if TYPE_CHECKING:
    from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult

logger = logging.getLogger(__name__)

ObservationType = Literal["span", "generation", "retriever", "tool", "chain", "agent", "evaluator"]
MASKED = "[masked]"


# A started Langfuse span or generation (the SDK's wrapper types). Typed loosely:
# the SDK's overloads differ per observation type and are not needed here.
Observation = Any


@dataclass
class Span:
    """A child observation. A null span ignores every call."""

    _observation: Observation | None = None
    _ended: bool = False

    def end(self, output: Any = None, *, error: str | None = None, **fields: Any) -> None:
        """Record ``output`` (and any fields) and close the span; later calls do nothing."""

        if self._observation is None or self._ended:
            return
        self._ended = True
        try:
            if error is not None:
                fields.update(level="ERROR", status_message=error[:500])
            if output is not None:
                fields["output"] = output
            if fields:
                self._observation.update(**fields)
            self._observation.end()
        except Exception:  # tracing must never break a request
            logger.warning("Could not end a trace span", exc_info=True)


@dataclass
class RequestTrace:
    """The trace of one request. ``trace_id`` is None when tracing is off."""

    trace_id: str | None = None
    _root: Observation | None = None
    _callbacks: Callable[[], list[BaseCallbackHandler]] | None = None
    _ended: bool = field(default=False, init=False)

    @property
    def enabled(self) -> bool:
        return self._root is not None

    def callbacks(self) -> list[BaseCallbackHandler]:
        """LangChain callbacks that nest model calls under this trace (fresh each call)."""

        if self._callbacks is None:
            return []
        try:
            return self._callbacks()
        except Exception:
            logger.warning("Could not create the Langfuse LangChain handler", exc_info=True)
            return []

    def span(
        self,
        name: str,
        as_type: ObservationType = "span",
        input: Any = None,
        **fields: Any,
    ) -> Span:
        if self._root is None:
            return Span()
        try:
            return Span(
                self._root.start_observation(name=name, as_type=as_type, input=input, **fields)
            )
        except Exception:
            logger.warning("Could not start a trace span", exc_info=True)
            return Span()

    @contextmanager
    def timed(
        self, name: str, as_type: ObservationType = "span", input: Any = None
    ) -> Iterator[Span]:
        """A span closed on exit, marked as an error if the block raises."""

        span = self.span(name, as_type, input)
        try:
            yield span
        except BaseException as exc:
            span.end(error=f"{type(exc).__name__}: {exc}")
            raise
        else:
            span.end()

    def end(self, output: Any = None, *, error: str | None = None, **fields: Any) -> None:
        if self._ended or self._root is None:
            return
        self._ended = True
        Span(self._root).end(output, error=error, **fields)


class Tracer:
    """Tracing switched off: requests get a trace object that records nothing."""

    enabled = False

    def start(
        self,
        name: str,
        trace_id: str,
        input: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> RequestTrace:
        return RequestTrace()

    def score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float,
        score_id: str,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        return False

    def trace_url(self, trace_id: str | None) -> str | None:
        return None

    def flush(self) -> None:
        return None

    def shutdown(self) -> None:
        return None


def mask_text(*, data: Any, **_: Any) -> Any:
    """Langfuse mask hook: replace every string with a placeholder.

    Keys, numbers and booleans survive, so traces still show structure, counts
    and timings without any question, prompt, excerpt or answer text.
    """

    if isinstance(data, str):
        return MASKED
    if isinstance(data, dict):
        return {key: mask_text(data=value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return [mask_text(data=value) for value in data]
    if data is None or isinstance(data, bool | int | float):
        return data
    return MASKED


def mask_exported_spans(*, params: "MaskOtelSpansParams") -> "MaskOtelSpansResult":
    """Redact error text too; the SDK's content mask does not cover status messages."""

    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, span in params.spans.items():
        updates = {}
        for key, value in span.attributes.items():
            if key.endswith("status_message") or key in (
                "exception.message",
                "exception.stacktrace",
            ):
                updates[key] = MASKED
            elif key.endswith((".input", ".output")) or ".metadata." in key:
                try:
                    data = json.loads(value) if isinstance(value, str) else value
                except (TypeError, ValueError):
                    data = value
                updates[key] = json.dumps(mask_text(data=data))
            elif key.startswith(
                (
                    "gen_ai.prompt.",
                    "gen_ai.completion.",
                    "gen_ai.input.messages",
                    "gen_ai.output.messages",
                )
            ):
                updates[key] = MASKED
        if updates:
            patches[identifier] = OtelSpanPatch(set_attributes=updates)
    return MaskOtelSpansResult(span_patches=patches)


class LangfuseTracer(Tracer):
    """Send traces and feedback scores to Langfuse (Cloud or self-hosted)."""

    enabled = True

    def __init__(
        self,
        public_key: str,
        secret_key: str,
        base_url: str,
        *,
        project_id: str = "",
        mask_content: bool = False,
        environment: str = "development",
        release: str | None = None,
        flush_interval: float = 5.0,
        span_exporter: Any = None,
    ) -> None:
        # Imported here so the SDK and OpenTelemetry load only when tracing is on.
        from langfuse import Langfuse

        self.public_key = public_key
        self.base_url = base_url.rstrip("/")
        self.project_id = project_id
        self.mask_content = mask_content
        self.client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=self.base_url,
            environment=environment,
            release=release,
            flush_interval=flush_interval,
            mask=mask_text if mask_content else None,
            mask_otel_spans=mask_exported_spans if mask_content else None,
            span_exporter=span_exporter,
        )

    def start(
        self,
        name: str,
        trace_id: str,
        input: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> RequestTrace:
        try:
            root: Observation
            if name.startswith("agent"):
                root = self.client.start_observation(
                    trace_context={"trace_id": trace_id},
                    name=name,
                    as_type="agent",
                    input=input,
                    metadata=metadata,
                )
            else:
                root = self.client.start_observation(
                    trace_context={"trace_id": trace_id},
                    name=name,
                    as_type="chain",
                    input=input,
                    metadata=metadata,
                )
        except Exception:
            logger.warning("Could not start a Langfuse trace", exc_info=True)
            return RequestTrace()

        def callbacks() -> list[BaseCallbackHandler]:
            from langfuse.langchain import CallbackHandler

            handler = CallbackHandler(
                public_key=self.public_key,
                trace_context={"trace_id": trace_id, "parent_span_id": root.id},
            )
            return [handler]

        return RequestTrace(trace_id=trace_id, _root=root, _callbacks=callbacks)

    def score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float,
        score_id: str,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        try:
            self.client.create_score(
                name=name,
                value=value,
                trace_id=trace_id,
                score_id=score_id,
                data_type="BOOLEAN",
                comment=MASKED if self.mask_content and comment is not None else comment,
                metadata=mask_text(data=metadata) if self.mask_content else metadata,
            )
            return True
        except Exception:
            logger.warning("Could not send a feedback score to Langfuse", exc_info=True)
            return False

    def trace_url(self, trace_id: str | None) -> str | None:
        if not trace_id or not self.project_id:
            return None
        return f"{self.base_url}/project/{self.project_id}/traces/{trace_id}"

    def flush(self) -> None:
        try:
            self.client.flush()
        except Exception:
            logger.warning("Could not flush Langfuse traces", exc_info=True)

    def shutdown(self) -> None:
        try:
            self.client.shutdown()
        except Exception:
            logger.warning("Could not shut down the Langfuse client", exc_info=True)


# The trace of the request being served, for code that cannot take it as an
# argument (the claim verifier runs inside graph nodes).
_current_trace: ContextVar[RequestTrace | None] = ContextVar("current_trace", default=None)


def current_trace() -> RequestTrace:
    return _current_trace.get() or RequestTrace()


@contextmanager
def use_trace(trace: RequestTrace) -> Iterator[None]:
    token = _current_trace.set(trace)
    try:
        yield
    finally:
        _current_trace.reset(token)


def set_current_trace(trace: RequestTrace) -> None:
    """Bind ``trace`` for the rest of the current task (async generators cannot reset)."""

    _current_trace.set(trace)
