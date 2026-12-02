"""Hybrid index, reranker client and rescoring (Upgrade D)."""

import json
from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid4, uuid5

import httpx
import pytest
from research_paper_assistant.core.config import Settings
from research_paper_assistant.schemas.retrieval import ScoredChunk
from research_paper_assistant.services.extraction import TextChunk
from research_paper_assistant.services.indexing import IndexingError, IndexSchema, QdrantStore
from research_paper_assistant.services.reranking import RerankingError, TeiReranker
from research_paper_assistant.services.retrieval import (
    RetrievalOptions,
    min_max,
    rescore,
    select_diverse,
)

PAPER = uuid4()


def chunk(index: int, score: float, *, references: bool = False) -> ScoredChunk:
    chunk_id = uuid5(PAPER, f"1:{index}")
    return ScoredChunk.model_validate(
        {
            "id": str(chunk_id),
            "score": score,
            "vector": {"dense": [1.0, float(index)]},
            "payload": {
                "paper_id": str(PAPER),
                "chunk_id": str(chunk_id),
                "page_number": 1,
                "chunk_index": index,
                "text": f"passage {index}",
                "embedding_model": "test-embedding",
                "section": "References" if references else "2 Method",
                "is_references": references,
            },
        }
    )


class Recorder:
    def __init__(self, responses: list[Any]) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.methods: list[str] = []
        self.responses = responses

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.methods.append(request.method)
        self.bodies.append(json.loads(request.content) if request.content else {})
        return httpx.Response(200, json=self.responses.pop(0))


def ok(result: Any) -> dict[str, Any]:
    return {"status": "ok", "result": result}


def store(recorder: Recorder, schema: IndexSchema = "hybrid") -> QdrantStore:
    client = httpx.AsyncClient(transport=httpx.MockTransport(recorder.handle))
    return QdrantStore(client, "http://qdrant.test", "chunks", 2, schema=schema)


async def test_hybrid_collection_has_named_dense_and_bm25_vectors() -> None:
    recorder = Recorder([ok(True), ok(True)])

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404) if request.method == "GET" else recorder.handle(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    await QdrantStore(client, "http://qdrant.test", "chunks", 2, "hybrid").ensure_collection()

    assert recorder.bodies[0] == {
        "vectors": {"dense": {"size": 2, "distance": "Cosine"}},
        "sparse_vectors": {"bm25": {"modifier": "idf"}},
    }


async def test_hybrid_store_rejects_a_dense_only_collection() -> None:
    existing = ok({"config": {"params": {"vectors": {"size": 2, "distance": "Cosine"}}}})
    with pytest.raises(IndexingError):
        await store(Recorder([existing])).ensure_collection()


async def test_hybrid_upsert_sends_text_for_server_side_bm25() -> None:
    recorder = Recorder([ok({"status": "completed"})])
    item = TextChunk(str(uuid5(PAPER, "1:0")), 1, 0, "Exact term GPT-4.", "2 Method", False)
    await store(recorder).upsert(str(PAPER), "Title", [item], [[1.0, 0.0]], "test-embedding")

    point = recorder.bodies[0]["points"][0]
    assert point["vector"] == {
        "dense": [1.0, 0.0],
        "bm25": {"text": "Exact term GPT-4.", "model": "qdrant/bm25"},
    }
    assert point["payload"]["section"] == "2 Method"
    assert "is_references" not in point["payload"]


async def test_dense_upsert_payload_is_unchanged() -> None:
    recorder = Recorder([ok({"status": "completed"})])
    item = TextChunk(str(uuid5(PAPER, "1:0")), 1, 0, "Text.")
    await store(recorder, "dense").upsert(str(PAPER), "T", [item], [[1.0, 0.0]], "m")

    point = recorder.bodies[0]["points"][0]
    assert point["vector"] == [1.0, 0.0]
    assert set(point["payload"]) == {
        "paper_id",
        "paper_title",
        "page_number",
        "chunk_id",
        "chunk_index",
        "text",
        "embedding_model",
    }


async def test_hybrid_query_fuses_dense_and_bm25_with_rrf() -> None:
    raw = chunk(0, 0.03).model_dump(mode="json")
    raw["vector"] = {"dense": [1.0, 0.0]}
    recorder = Recorder([ok({"points": [raw]})])
    results = await store(recorder).query(
        [1.0, 0.0], [PAPER], "test-embedding", 20, 0.4, text="GPT-4 accuracy", mode="hybrid"
    )

    body = recorder.bodies[0]
    dense, sparse = body["prefetch"]
    assert body["query"] == {"fusion": "rrf"}
    assert body["with_vector"] == ["dense"]
    assert dense["using"] == "dense" and dense["score_threshold"] == 0.4
    assert sparse["using"] == "bm25"
    assert sparse["query"] == {"text": "GPT-4 accuracy", "model": "qdrant/bm25"}
    assert "score_threshold" not in body
    assert results[0].vector == [1.0, 0.0]


async def test_dense_query_on_hybrid_index_names_the_vector() -> None:
    recorder = Recorder([ok({"points": []})])
    await store(recorder).query([1.0, 0.0], [PAPER], "m", 20, text="q")
    assert recorder.bodies[0]["using"] == "dense"
    assert "prefetch" not in recorder.bodies[0]


async def test_hybrid_query_requires_hybrid_index() -> None:
    with pytest.raises(IndexingError):
        await store(Recorder([]), "dense").query([1.0], [PAPER], "m", text="q", mode="hybrid")


async def test_reranker_batches_and_keeps_input_order() -> None:
    seen: list[list[str]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["texts"]
        seen.append(texts)
        # TEI returns results sorted by score, not by input position.
        results = [{"index": i, "score": float(len(text))} for i, text in enumerate(texts)]
        return httpx.Response(200, json=sorted(results, key=lambda r: -r["score"]))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    scores = await TeiReranker(client, "http://rerank.test", batch_size=2).score(
        "q", ["a", "bbb", "cc"]
    )
    assert scores == [1.0, 3.0, 2.0]
    assert seen == [["a", "bbb"], ["cc"]]


async def test_reranker_rejects_incomplete_scores() -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=[{"index": 0, "score": 0.5}])
        )
    )
    with pytest.raises(RerankingError):
        await TeiReranker(client, "http://rerank.test").score("q", ["a", "b"])


async def test_reranker_rejects_duplicate_indices_even_when_all_inputs_are_present() -> None:
    response = [{"index": 0, "score": 0.5}, {"index": 1, "score": 0.2}, {"index": 0, "score": 0.7}]
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response))
    )
    with pytest.raises(RerankingError):
        await TeiReranker(client, "http://rerank.test").score("q", ["a", "b"])


class FakeReranker:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[list[str]] = []

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append(list(texts))
        return [self.scores[text] for text in texts]


def test_default_options_keep_the_original_pipeline() -> None:
    assert RetrievalOptions().rescores is False
    assert RetrievalOptions(mode="hybrid").rescores is True
    assert RetrievalOptions(references_weight=0.8).rescores is True


def test_min_max() -> None:
    assert min_max([0.5, 0.25, 0.0]) == [1.0, 0.5, 0.0]
    assert min_max([0.3, 0.3]) == [1.0, 1.0]


async def test_hybrid_scores_are_scaled_for_mmr() -> None:
    ranked = await rescore("q", [chunk(0, 0.016), chunk(1, 0.033)], RetrievalOptions("hybrid"))
    assert [(item.payload.chunk_index, item.score) for item in ranked] == [(1, 1.0), (0, 0.0)]


async def test_reranker_rescoring_keeps_only_top_candidates() -> None:
    reranker = FakeReranker({"passage 0": 0.9, "passage 1": 0.2})
    options = RetrievalOptions(reranker=reranker, rerank_candidates=2)
    ranked = await rescore("q", [chunk(0, 0.5), chunk(1, 0.7), chunk(2, 0.1)], options)

    assert reranker.calls == [["passage 1", "passage 0"]]
    assert {item.payload.chunk_index: item.score for item in ranked} == {1: 0.2, 0: 0.9}
    assert select_diverse(ranked, 1)[0].payload.chunk_index == 0


async def test_references_are_down_weighted_not_removed() -> None:
    options = RetrievalOptions(references_weight=0.5)
    ranked = await rescore("q", [chunk(0, 0.8, references=True), chunk(1, 0.6)], options)
    scores = {item.payload.chunk_index: item.score for item in ranked}
    assert scores == {0: 0.4, 1: 0.6}


async def test_reference_penalty_does_not_promote_negative_cosine_scores() -> None:
    ranked = await rescore(
        "q",
        [chunk(0, -0.6, references=True), chunk(1, -0.5)],
        RetrievalOptions(references_weight=0.5),
    )
    scores = {item.payload.chunk_index: item.score for item in ranked}
    assert scores[0] < -0.6
    assert scores[1] == -0.5


@pytest.mark.parametrize("scores", [[float("nan")], []])
async def test_rescore_rejects_invalid_reranker_scores(scores: list[float]) -> None:
    class BadReranker:
        async def score(self, query: str, texts: Sequence[str]) -> list[float]:
            return scores

    with pytest.raises(IndexingError, match="invalid relevance"):
        await rescore("q", [chunk(0, 0.5)], RetrievalOptions(reranker=BadReranker()))


def test_hybrid_mode_requires_hybrid_schema() -> None:
    with pytest.raises(ValueError):
        Settings(retrieval_mode="hybrid", index_schema="dense")
    with pytest.raises(ValueError):
        Settings(retrieval_candidates=10, reranker_candidates=20)


def test_dense_vector_is_taken_from_named_vectors() -> None:
    assert chunk(3, 0.5).vector == [1.0, 3.0]
    assert isinstance(chunk(3, 0.5).id, UUID)
