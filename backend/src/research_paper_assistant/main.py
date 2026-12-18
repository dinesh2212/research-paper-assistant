"""FastAPI application factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import aiosqlite
import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from research_paper_assistant import __version__
from research_paper_assistant.agent.graph import AgentLimits
from research_paper_assistant.agent.llm import build_agent_models
from research_paper_assistant.agent.service import AgentService
from research_paper_assistant.agent.tools import PaperTools
from research_paper_assistant.agent.verify import JudgeVerifier, judge_config_for_agent
from research_paper_assistant.api.rate_limit import build_rate_limiter
from research_paper_assistant.api.router import api_router
from research_paper_assistant.api.routes.agent import router as agent_router
from research_paper_assistant.api.routes.retrieval import router as retrieval_router
from research_paper_assistant.core.config import Settings, get_settings
from research_paper_assistant.db import Database
from research_paper_assistant.evaluation.judge import Judge
from research_paper_assistant.observability.logs import configure_logging
from research_paper_assistant.observability.service import Observability, Pricing
from research_paper_assistant.observability.store import RequestStore
from research_paper_assistant.observability.tracing import LangfuseTracer, Tracer
from research_paper_assistant.services.answers import AnswerService, build_answer_chain
from research_paper_assistant.services.arxiv import (
    ArxivClient,
    ArxivLibrary,
    FinderLimits,
    JudgeTermWriter,
    PaperFinder,
)
from research_paper_assistant.services.health import HealthChecker, HealthService
from research_paper_assistant.services.indexing import (
    Embedder,
    OllamaEmbedder,
    OpenAIEmbedder,
    QdrantStore,
)
from research_paper_assistant.services.ingestion import IngestionWorker
from research_paper_assistant.services.papers import PaperService
from research_paper_assistant.services.reranking import TeiReranker
from research_paper_assistant.services.retrieval import RetrievalOptions, RetrievalService
from research_paper_assistant.services.support import SupportChecker, judge_config_for_answers


def create_app(
    settings: Settings | None = None,
    health_checker: HealthChecker | None = None,
    paper_service: PaperService | None = None,
    indexing_transport: httpx.AsyncBaseTransport | None = None,
    retrieval_service: RetrievalService | None = None,
    answer_service: AnswerService | None = None,
    agent_service: AgentService | None = None,
    observability: Observability | None = None,
) -> FastAPI:
    """Create a configured FastAPI application."""

    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        database: Database | None = None
        http_client: httpx.AsyncClient | None = None
        indexing_client: httpx.AsyncClient | None = None
        ingestion_worker: IngestionWorker | None = None
        checkpoint_connection: aiosqlite.Connection | None = None
        verifier: JudgeVerifier | None = None
        support_checker: SupportChecker | None = None
        arxiv_client: httpx.AsyncClient | None = None
        term_writer: JudgeTermWriter | None = None

        if paper_service is None or health_checker is None:
            database = Database(app_settings.database_url)
            await database.initialize()

        if app_settings.app_env != "test":
            configure_logging(app_settings.log_format, app_settings.log_level)
        runtime_observability = observability or Observability(
            RequestStore(database) if database is not None else None,
            build_tracer(app_settings),
            pricing_from(app_settings),
        )
        application.state.observability = runtime_observability

        if paper_service is None:
            if database is None:
                raise RuntimeError("Database initialization failed")
            indexing_client = httpx.AsyncClient(
                timeout=app_settings.indexing_timeout_seconds,
                transport=indexing_transport,
            )
            vectors = QdrantStore(
                indexing_client,
                app_settings.qdrant_url,
                app_settings.qdrant_collection,
                app_settings.embedding_dimensions,
                schema=app_settings.index_schema,
            )
            runtime_paper_service = PaperService(
                database=database,
                storage_root=app_settings.paper_storage_path,
                max_pdf_size_bytes=app_settings.max_pdf_size_bytes,
                vector_store=vectors,
            )
            await runtime_paper_service.initialize()
            application.state.paper_service = runtime_paper_service
            ingestion_worker = IngestionWorker(
                database,
                runtime_paper_service,
                build_embedder(app_settings, indexing_client),
                vectors,
                app_settings,
            )
            application.state.retrieval_service = retrieval_service or RetrievalService(
                runtime_paper_service,
                ingestion_worker.embedder,
                vectors,
                timeout_seconds=app_settings.retrieval_timeout_seconds,
                options=RetrievalOptions(
                    mode=app_settings.retrieval_mode,
                    candidates=app_settings.retrieval_candidates,
                    reranker=TeiReranker(
                        indexing_client,
                        app_settings.reranker_url,
                        app_settings.reranker_batch_size,
                    )
                    if app_settings.reranker_enabled
                    else None,
                    rerank_candidates=app_settings.reranker_candidates,
                    references_weight=app_settings.references_weight,
                ),
            )
            if answer_service is None and app_settings.answer_support_check:
                support_checker = SupportChecker(Judge(judge_config_for_answers(app_settings)))
            application.state.answer_service = answer_service or AnswerService(
                application.state.retrieval_service,
                build_answer_chain(app_settings),
                app_settings.generation_timeout_seconds,
                max_concurrency=app_settings.openai_max_concurrency
                if app_settings.hosted_models
                else 1,
                checker=support_checker,
            )
            if app_settings.arxiv_finder_enabled:
                arxiv_client = httpx.AsyncClient(timeout=60, follow_redirects=True)
                arxiv = ArxivClient(
                    arxiv_client,
                    app_settings.arxiv_api_url,
                    app_settings.arxiv_site_url,
                    interval=app_settings.arxiv_request_interval_seconds,
                )
                term_writer = JudgeTermWriter(Judge(judge_config_for_answers(app_settings)))
                application.state.arxiv_finder = PaperFinder(
                    arxiv,
                    ingestion_worker.embedder,
                    term_writer,
                    FinderLimits(
                        per_query=app_settings.arxiv_results_per_query,
                        wanted=app_settings.arxiv_wanted,
                        max_shown=app_settings.arxiv_max_shown,
                        max_rounds=app_settings.arxiv_max_rounds,
                        min_score=app_settings.arxiv_close_match,
                        embed_batch=app_settings.embedding_batch_size,
                    ),
                )
                application.state.arxiv_library = ArxivLibrary(
                    database, runtime_paper_service, arxiv, app_settings.max_pdf_size_bytes
                )
                if app_settings.demo_mode:
                    await application.state.arxiv_library.tidy_demo(
                        app_settings.arxiv_demo_max_added, app_settings.arxiv_demo_unused_days
                    )
            if agent_service is None and app_settings.agent_enabled:
                # Imported here so the optional checkpointer loads only when enabled.
                from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

                checkpoint_path = app_settings.agent_checkpoint_path
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                checkpoint_connection = await aiosqlite.connect(str(checkpoint_path))
                checkpointer = AsyncSqliteSaver(checkpoint_connection)
                await checkpointer.setup()
                verifier = JudgeVerifier(Judge(judge_config_for_agent(app_settings)))
                application.state.agent_info = {
                    "provider": app_settings.agent_provider,
                    "model": app_settings.agent_resolved_model,
                }
                application.state.agent_service = AgentService(
                    runtime_paper_service,
                    application.state.answer_service,
                    build_agent_models(app_settings),
                    PaperTools(runtime_paper_service, application.state.retrieval_service),
                    verifier,
                    checkpointer,
                    AgentLimits(
                        max_steps=app_settings.agent_max_steps,
                        max_tool_calls=app_settings.agent_max_tool_calls,
                        max_verify_rounds=app_settings.agent_max_verify_rounds,
                        token_budget=app_settings.agent_token_budget,
                        timeout_seconds=app_settings.agent_timeout_seconds,
                    ),
                    runtime_observability,
                )
        else:
            application.state.paper_service = paper_service

        if health_checker is None:
            if database is None:
                raise RuntimeError("Database initialization failed")
            http_client = httpx.AsyncClient(timeout=app_settings.health_timeout_seconds)
            application.state.health_checker = HealthService(
                settings=app_settings,
                database=database,
                http_client=http_client,
            )
        else:
            application.state.health_checker = health_checker

        try:
            if ingestion_worker is not None:
                await ingestion_worker.start()
            yield
        finally:
            running_agent = getattr(application.state, "agent_service", None)
            if running_agent is not None:
                await running_agent.close()
            if ingestion_worker is not None:
                await ingestion_worker.stop()
            if verifier is not None:
                verifier.close()
            if support_checker is not None:
                support_checker.close()
            if term_writer is not None:
                term_writer.close()
            if arxiv_client is not None:
                await arxiv_client.aclose()
            if checkpoint_connection is not None:
                await checkpoint_connection.close()
            if indexing_client is not None:
                await indexing_client.aclose()
            if http_client is not None:
                await http_client.aclose()
            runtime_observability.shutdown()
            if database is not None:
                await database.close()

    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.state.rate_limiter = build_rate_limiter(app_settings)
    if health_checker is not None:
        application.state.health_checker = health_checker
    if paper_service is not None:
        application.state.paper_service = paper_service
    if retrieval_service is not None:
        application.state.retrieval_service = retrieval_service
    if answer_service is not None:
        application.state.answer_service = answer_service
    if agent_service is not None:
        application.state.agent_service = agent_service
    if observability is not None:
        application.state.observability = observability
    application.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(api_router, prefix=app_settings.api_prefix)
    if app_settings.agent_enabled or agent_service is not None:
        application.include_router(agent_router, prefix=app_settings.api_prefix)
    if app_settings.app_env != "production" or app_settings.retrieval_debug_enabled:
        application.include_router(retrieval_router, prefix=app_settings.api_prefix)

    @application.get("/", tags=["application"])
    async def application_metadata() -> dict[str, Any]:
        return {
            "name": app_settings.app_name,
            "version": __version__,
            "environment": app_settings.app_env,
            "docs": "/docs",
        }

    return application


def build_embedder(settings: Settings, client: httpx.AsyncClient) -> Embedder:
    """The configured embedding source: local Ollama or an OpenAI-compatible API."""

    if settings.hosted_models:
        key = settings.openai_api_key
        return OpenAIEmbedder(
            client,
            settings.openai_base_url,
            settings.openai_embedding_model,
            settings.embedding_dimensions,
            api_key=key.get_secret_value() if key else None,
            send_dimensions=settings.openai_send_dimensions,
        )
    return OllamaEmbedder(
        client,
        settings.ollama_url,
        settings.ollama_embedding_model,
        settings.embedding_dimensions,
    )


def build_tracer(settings: Settings) -> Tracer:
    """Langfuse when both keys are set; otherwise a tracer that records nothing."""

    if not settings.tracing_enabled or settings.langfuse_secret_key is None:
        return Tracer()
    return LangfuseTracer(
        settings.langfuse_public_key,
        settings.langfuse_secret_key.get_secret_value(),
        settings.langfuse_base_url,
        project_id=settings.langfuse_project_id,
        mask_content=settings.langfuse_mask_content,
        environment=settings.app_env,
        release=__version__,
        flush_interval=settings.langfuse_flush_interval_seconds,
    )


def pricing_from(settings: Settings) -> Pricing:
    return Pricing(
        input_per_mtok=settings.cost_input_per_mtok,
        output_per_mtok=settings.cost_output_per_mtok,
        estimate_label=settings.estimate_label,
        estimate_input_per_mtok=settings.estimate_input_per_mtok,
        estimate_output_per_mtok=settings.estimate_output_per_mtok,
    )


app = create_app()
