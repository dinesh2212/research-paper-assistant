"""Route each question, run the agent with checkpoints, and stream its progress."""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any, cast
from uuid import UUID, uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from research_paper_assistant.agent.graph import (
    AgentLimits,
    AgentState,
    build_graph,
    build_result,
    default_plan,
    new_usage,
)
from research_paper_assistant.agent.llm import AgentModelError, AgentModels
from research_paper_assistant.agent.router import classify
from research_paper_assistant.agent.schemas import (
    AgentEvent,
    AgentRequest,
    AgentResponse,
    AgentRunStatus,
    AgentSource,
    AgentUsage,
    Plan,
    PlanDecision,
)
from research_paper_assistant.agent.tools import PaperRef, PaperTools
from research_paper_assistant.agent.verify import ClaimVerifier
from research_paper_assistant.observability.service import (
    Observability,
    Outcome,
    RequestContext,
    statement_claims,
)
from research_paper_assistant.observability.tracing import set_current_trace
from research_paper_assistant.schemas.retrieval import RetrievalRequest
from research_paper_assistant.services.answers import AnswerService
from research_paper_assistant.services.papers import PaperService, PaperStateError

logger = logging.getLogger(__name__)


class AgentRunNotFoundError(LookupError):
    """No agent run has this id."""


class AgentRunStateError(RuntimeError):
    """The run cannot accept this request in its current state."""


class AgentService:
    def __init__(
        self,
        papers: PaperService,
        answers: AnswerService,
        models: AgentModels,
        tools: PaperTools,
        verifier: ClaimVerifier,
        checkpointer: BaseCheckpointSaver[Any],
        limits: AgentLimits | None = None,
        observability: Observability | None = None,
    ) -> None:
        self.observability = observability or Observability()
        self.papers = papers
        self.answers = answers
        self.models = models
        self.limits = limits or AgentLimits()
        self.graph = build_graph(models, tools, verifier, self.limits, checkpointer)
        self._active: set[str] = set()
        self._stream_tasks: set[asyncio.Task[None]] = set()

    async def close(self) -> None:
        """Stop detached streams before the application's dependencies are closed."""

        tasks = list(self._stream_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._stream_tasks.difference_update(tasks)

    async def detached(self, events: AsyncIterator[AgentEvent]) -> AsyncGenerator[AgentEvent, None]:
        """Keep a streamed run alive when its browser stops listening."""

        queue: asyncio.Queue[AgentEvent | Exception | None] = asyncio.Queue()

        async def produce() -> None:
            try:
                async for event in events:
                    queue.put_nowait(event)
            except Exception as exc:
                queue.put_nowait(exc)
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(produce())
        self._stream_tasks.add(task)
        task.add_done_callback(self._stream_tasks.discard)
        while True:
            item = await queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def _config(self, run_id: str, context: RequestContext | None = None) -> RunnableConfig:
        config: RunnableConfig = {
            "configurable": {"thread_id": run_id},
            "recursion_limit": self.limits.max_steps * 2 + 20,
        }
        if context is not None:
            callbacks = context.trace.callbacks()
            if callbacks:
                config["callbacks"] = callbacks
                config["run_name"] = "agent_graph"
        return config

    async def _refs(self, paper_ids: list[UUID]) -> list[PaperRef]:
        refs: list[PaperRef] = []
        for index, paper_id in enumerate(paper_ids, start=1):
            paper = await self.papers.get_paper(paper_id)
            if paper.status != "ready":
                raise PaperStateError(
                    f"Paper {paper_id} is {paper.status}; select only ready papers"
                )
            refs.append(
                PaperRef(
                    key=f"P{index}",
                    id=str(paper_id),
                    title=paper.title,
                    original_filename=paper.original_filename,
                    page_count=paper.page_count,
                )
            )
        return refs

    async def stream(self, request: AgentRequest) -> AsyncIterator[AgentEvent]:
        """Yield progress events, ending with one ``final`` event.

        Domain errors (unknown or unready papers, retrieval or model failures)
        are raised to the caller, which decides how to report them.
        """

        context = self.observability.begin(
            "agent",
            request.question,
            request.paper_ids,
            trace_name="agent",
            metadata={"mode": request.mode},
        )
        set_current_trace(context.trace)
        try:
            async for event in self._stream(request, context):
                yield event
        except Exception as exc:
            await self._failed(context, exc)
            raise

    async def _stream(
        self, request: AgentRequest, context: RequestContext
    ) -> AsyncIterator[AgentEvent]:
        started = context.started
        refs = await self._refs(request.paper_ids)
        usage = new_usage()
        if request.mode == "auto":
            route_started = time.perf_counter()
            try:
                decision, call = await classify(self.models, request.question, refs)
                usage["llm_calls"] += 1
                usage["input_tokens"] += call.input_tokens
                usage["output_tokens"] += call.output_tokens
                route, reason = decision.route, decision.reason or "router decision"
            except AgentModelError as exc:
                route, reason = "single_pass", f"router unavailable, used single pass: {exc}"
            context.stages["route"] = time.perf_counter() - route_started
        else:
            route, reason = request.mode, "mode set by the request"
        run_id = str(uuid4()) if route == "agent" else None
        # The run id comes first so a client can poll or resume while the run continues.
        yield AgentEvent(
            type="route",
            data={
                "route": route,
                "reason": reason,
                "run_id": run_id,
                "request_id": context.request_id,
            },
        )

        if route == "single_pass":
            answer = await self.answers.answer(
                RetrievalRequest.model_validate(
                    request.model_dump(
                        include={"question", "paper_ids", "limit", "score_threshold"}
                    )
                ),
                context.trace,
            )
            # A generation ran whenever there were sources, even if no tokens were reported.
            usage["llm_calls"] += max(answer.usage.llm_calls, 1 if answer.sources else 0)
            usage["input_tokens"] += answer.usage.input_tokens
            usage["output_tokens"] += answer.usage.output_tokens
            context.stages.update(
                retrieval=answer.usage.retrieval_seconds,
                generation=answer.usage.generation_seconds,
            )
            response = AgentResponse(
                run_id=None,
                route="single_pass",
                route_reason=reason,
                status="insufficient_evidence"
                if answer.insufficient_evidence
                else "partial"
                if answer.unverified
                else "completed",
                question=answer.question,
                paper_ids=answer.paper_ids,
                answer=answer.answer,
                insufficient_evidence=answer.insufficient_evidence,
                # Statements the support check dropped (Upgrade I).
                unverified=answer.unverified,
                sources=[
                    AgentSource(**source.model_dump(), origin="search") for source in answer.sources
                ],
                candidate_count=answer.candidate_count,
                usage=AgentUsage(**usage, latency_seconds=time.perf_counter() - started),
            )
            response = await self._finished(context, response)
            yield AgentEvent(type="final", data=response.model_dump(mode="json"))
            return

        assert run_id is not None
        state: AgentState = {
            "question": request.question,
            "paper_ids": [str(value) for value in request.paper_ids],
            "route_reason": reason,
            "papers": [ref.__dict__ for ref in refs],
            "require_plan_approval": request.require_plan_approval,
            "plan": None,
            "evidence": [],
            "round": 0,
            "usage": usage,
            "deadline": time.time() + self.limits.timeout_seconds,
            "notes": [],
            "trace_id": context.trace_id or context.request_id,
        }
        async for event in self._drive(run_id, state, context):
            yield event

    async def resume(self, run_id: UUID, decision: PlanDecision) -> AsyncIterator[AgentEvent]:
        """Continue a run paused for plan approval (traced into the run's first trace)."""

        key = str(run_id)
        snapshot = await self.graph.aget_state(self._config(key))
        if not snapshot.values:
            raise AgentRunNotFoundError("Agent run not found")
        if "approve" not in snapshot.next:
            raise AgentRunStateError("This run is not waiting for plan approval")
        values = snapshot.values
        context = self.observability.begin(
            "agent",
            values["question"],
            values["paper_ids"],
            trace_name="agent_resume",
            trace_id=values.get("trace_id"),
            metadata={"run_id": key, "approved": decision.approved},
        )
        context.prior_usage = dict(values.get("usage") or {})
        set_current_trace(context.trace)
        command: Command[Any] = Command(
            resume=decision.model_dump(mode="json"),
            update={"deadline": time.time() + self.limits.timeout_seconds},
        )
        try:
            async for event in self._drive(key, command, context):
                yield event
        except Exception as exc:
            await self._failed(context, exc)
            raise

    async def _drive(
        self, run_id: str, graph_input: Any, context: RequestContext
    ) -> AsyncIterator[AgentEvent]:
        started = context.started
        if run_id in self._active:
            raise AgentRunStateError("This run is already in progress")
        self._active.add(run_id)
        config = self._config(run_id)
        run_config = self._config(run_id, context)
        graph_started = time.perf_counter()
        try:
            remaining = max(0, self.limits.timeout_seconds - (time.perf_counter() - started))
            try:
                async with asyncio.timeout(remaining):
                    async for update in self.graph.astream(
                        graph_input, run_config, stream_mode="updates"
                    ):
                        for node, values in update.items():
                            if node.startswith("__") or not isinstance(values, dict):
                                continue
                            for item in values.get("trace") or []:
                                event = AgentEvent.model_validate(item)
                                logger.info(
                                    "agent step",
                                    extra={
                                        "event": "agent_step",
                                        "run_id": run_id,
                                        "node": node,
                                        "step": event.type,
                                    },
                                )
                                yield event
            except TimeoutError:
                snapshot = await self.graph.aget_state(config)
                timed_out = dict(snapshot.values)
                if not timed_out:
                    timed_out = dict(graph_input) if isinstance(graph_input, dict) else {}
                if not timed_out.get("plan"):
                    keys = [ref["key"] for ref in timed_out["papers"]]
                    timed_out["plan"] = default_plan(keys, timed_out["question"]).model_dump()
                best = timed_out.get("best")
                if best:
                    timed_out.update(
                        claims=best["claims"],
                        findings=best["findings"],
                        verified_round=best["round"],
                    )
                timed_out["stop_reason"] = "time budget reached"
                timed_out["result"] = build_result(cast(AgentState, timed_out))
                await self.graph.aupdate_state(config, timed_out, as_node="finalize")
            snapshot = await self.graph.aget_state(config)
        finally:
            self._active.discard(run_id)
        context.stages["graph"] = time.perf_counter() - graph_started
        values = snapshot.values
        response = self._response(run_id, values, time.perf_counter() - started)
        response = await self._finished(context, response)
        if "approve" in snapshot.next:
            yield AgentEvent(
                type="awaiting_approval", data={"run_id": run_id, "plan": values.get("plan")}
            )
        yield AgentEvent(type="final", data=response.model_dump(mode="json"))

    async def _finished(self, context: RequestContext, response: AgentResponse) -> AgentResponse:
        """Store and trace a final response, and add its request id, trace and cost."""

        # Checkpoints accumulate the whole run; a resumed HTTP request must not
        # charge the planner/router work already recorded by its approval pause.
        counters = {
            name: max(0, value - context.prior_usage.get(name, 0))
            for name, value in response.usage.model_dump(exclude={"latency_seconds"}).items()
        }
        usage = response.usage.model_copy(update=counters)
        response = response.model_copy(update={"usage": usage})
        claims: list[dict[str, Any]] = []
        if not response.insufficient_evidence and response.status not in (
            "awaiting_approval",
            "rejected",
        ):
            claims = statement_claims(response.answer)
        if response.comparison is not None:
            for row in response.comparison.rows:
                for column, cell in zip(response.comparison.columns, row.cells, strict=False):
                    if cell.verified and cell.text:
                        claims.append(
                            {
                                "kind": "cell",
                                "paper_id": str(row.paper_id),
                                "paper_title": row.paper_title,
                                "column": column,
                                "text": cell.text,
                                "source_ids": cell.source_ids,
                            }
                        )
        await self.observability.finish(
            context,
            Outcome(
                status=response.status,
                route=response.route,
                run_id=str(response.run_id) if response.run_id else None,
                answer=response.answer,
                claims=claims,
                sources=[
                    {
                        "source_id": source.source_id,
                        "paper_id": str(source.paper_id),
                        "paper_title": source.paper_title,
                        "page_number": source.page_number,
                    }
                    for source in response.sources
                ],
                latency_seconds=usage.latency_seconds,
                llm_calls=usage.llm_calls,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                judge_input_tokens=usage.judge_input_tokens,
                judge_output_tokens=usage.judge_output_tokens,
                tool_calls=usage.tool_calls,
                judge_calls=usage.judge_calls,
            ),
        )
        return response.model_copy(
            update={
                "request_id": context.request_id,
                "trace_id": context.trace_id,
                "trace_url": self.observability.trace_url(context.trace_id),
                "cost": self.observability.cost(
                    usage.input_tokens + usage.judge_input_tokens,
                    usage.output_tokens + usage.judge_output_tokens,
                ),
            }
        )

    async def _failed(self, context: RequestContext, exc: BaseException) -> None:
        await self.observability.finish(
            context, Outcome(status="error", route=None, error=f"{type(exc).__name__}: {exc}")
        )

    def _response(self, run_id: str, values: dict[str, Any], elapsed: float) -> AgentResponse:
        result = values.get("result")
        usage = AgentUsage(**(values.get("usage") or new_usage()), latency_seconds=elapsed)
        common: dict[str, Any] = {
            "run_id": run_id,
            "route": "agent",
            "route_reason": values.get("route_reason", ""),
            "question": values["question"],
            "paper_ids": values["paper_ids"],
            "usage": usage,
        }
        if result is None:
            return AgentResponse(
                **common,
                status="awaiting_approval",
                answer="",
                insufficient_evidence=True,
                sources=[],
                plan=Plan.model_validate(values["plan"]) if values.get("plan") else None,
            )
        return AgentResponse.model_validate({**result, **common})

    async def run(self, request: AgentRequest) -> AgentResponse:
        return await self._final(self.stream(request))

    async def resume_run(self, run_id: UUID, decision: PlanDecision) -> AgentResponse:
        return await self._final(self.resume(run_id, decision))

    @staticmethod
    async def _final(events: AsyncIterator[AgentEvent]) -> AgentResponse:
        final: AgentResponse | None = None
        async for event in events:
            if event.type == "final":
                final = AgentResponse.model_validate(event.data)
        if final is None:
            raise AgentRunStateError("The agent run ended without a result")
        return final

    async def status(self, run_id: UUID) -> AgentRunStatus:
        key = str(run_id)
        snapshot = await self.graph.aget_state(self._config(key))
        values = snapshot.values
        if not values:
            raise AgentRunNotFoundError("Agent run not found")
        plan = Plan.model_validate(values["plan"]) if values.get("plan") else None
        if values.get("result") is not None:
            return AgentRunStatus(
                run_id=run_id,
                status="finished",
                plan=plan,
                result=self._response(key, values, 0.0),
            )
        waiting = "approve" in snapshot.next and key not in self._active
        return AgentRunStatus(
            run_id=run_id, status="awaiting_approval" if waiting else "running", plan=plan
        )
