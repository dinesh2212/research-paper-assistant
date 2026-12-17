"""Small, validated HTTP adapters for embeddings and vector storage."""

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol
from urllib.parse import quote
from uuid import UUID

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from research_paper_assistant.schemas.retrieval import QueryResult, ScoredChunk
from research_paper_assistant.services.extraction import TextChunk


class IndexingError(Exception):
    """An embedding or vector-storage operation failed."""


class EmbeddingResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    embeddings: list[list[float]] = Field(min_length=1)


class Embedder(Protocol):
    """Turns texts into fixed-size vectors; ``model`` is stored with every chunk."""

    model: str
    dimensions: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


def _checked(vectors: list[list[float]], texts: list[str], dimensions: int, source: str) -> None:
    if len(vectors) != len(texts) or any(
        len(vector) != dimensions or not any(vector) for vector in vectors
    ):
        raise IndexingError(
            f"{source} returned an invalid embedding count, dimension, or zero vector"
        )


class OllamaEmbedder:
    def __init__(self, client: httpx.AsyncClient, url: str, model: str, dimensions: int) -> None:
        self.client = client
        self.url = url.rstrip("/")
        self.model = model
        self.dimensions = dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = await self.client.post(
                f"{self.url}/api/embed",
                json={"model": self.model, "input": texts, "truncate": False},
            )
            response.raise_for_status()
            vectors = EmbeddingResponse.model_validate(response.json()).embeddings
        except (httpx.HTTPError, ValueError, ValidationError) as exc:
            raise IndexingError(
                "Embedding generation failed. Check Ollama and the configured "
                "embedding model, then retry ingestion."
            ) from exc
        _checked(vectors, texts, self.dimensions, "Ollama")
        return vectors


class _OpenAIEmbedding(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    # OpenAI sends each item's position. Gemini's compatible API leaves out a zero
    # index (protobuf drops default values), so a missing index means 0.
    index: int | None = Field(default=None, ge=0)
    embedding: list[float] = Field(min_length=1)


class _OpenAIEmbeddingResponse(BaseModel):
    data: list[_OpenAIEmbedding] = Field(min_length=1)


class OpenAIEmbedder:
    """Embeddings from any OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        dimensions: int,
        api_key: str | None = None,
        send_dimensions: bool = False,
        max_retries: int = 6,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.client = client
        self.url = f"{base_url.rstrip('/')}/embeddings"
        self.model = model
        self.dimensions = dimensions
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._send_dimensions = send_dimensions
        self._max_retries = max_retries
        self._sleep = sleep

    async def embed(self, texts: list[str]) -> list[list[float]]:
        body: dict[str, Any] = {"model": self.model, "input": texts}
        if self._send_dimensions:
            body["dimensions"] = self.dimensions
        try:
            response = await self._post_with_retries(body)
            response.raise_for_status()
            items = _OpenAIEmbeddingResponse.model_validate(response.json()).data
        except httpx.HTTPStatusError as exc:
            raise IndexingError(
                f"The embedding API refused the request (HTTP {exc.response.status_code}: "
                f"{_api_message(exc.response)}). Check the API key, model name and quota, "
                "then retry ingestion."
            ) from exc
        except (httpx.HTTPError, ValueError, ValidationError) as exc:
            raise IndexingError(
                "Embedding generation failed. Check the embedding API and the configured "
                "model, then retry ingestion."
            ) from exc
        indexes = [item.index or 0 for item in items]
        if len(items) > 1 and all(item.index is None for item in items):
            ordered = items  # no positions given at all: the reply follows the input order
        elif sorted(indexes) == list(range(len(items))):
            ordered = [item for _, item in sorted(zip(indexes, items, strict=True))]
        else:
            raise IndexingError("The embedding API returned duplicate or out-of-range indexes")
        vectors = [item.embedding for item in ordered]
        _checked(vectors, texts, self.dimensions, "The embedding API")
        return vectors

    async def _post_with_retries(self, body: dict[str, Any]) -> httpx.Response:
        """Free tiers limit requests per minute: wait and retry on 429 and 5xx busy replies."""

        for attempt in range(self._max_retries + 1):
            response = await self.client.post(self.url, json=body, headers=self._headers)
            if response.status_code not in RETRY_STATUSES or attempt == self._max_retries:
                return response
            await self._sleep(retry_delay(response, attempt))
        raise AssertionError("unreachable")


RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRY_DELAY = 60.0
_RETRY_DELAY_FIELD = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


class _Reply(Protocol):
    """Any HTTP reply with headers and text (httpx, or httpx2 inside the OpenAI client)."""

    @property
    def headers(self) -> Any: ...

    @property
    def text(self) -> str: ...


def retry_delay(response: _Reply, attempt: int) -> float:
    """The server's suggested wait (Retry-After or Google's retryDelay), else 2, 4, 8 ... s."""

    header = response.headers.get("retry-after", "")
    if header.replace(".", "", 1).isdigit():
        return min(float(header), MAX_RETRY_DELAY)
    match = _RETRY_DELAY_FIELD.search(response.text)
    if match:
        return min(float(match.group(1)) + 1, MAX_RETRY_DELAY)
    return min(2.0 ** (attempt + 1), MAX_RETRY_DELAY)


def _api_message(response: httpx.Response) -> str:
    """The API's own error message, shortened, for the paper's error field."""

    try:
        payload = response.json()
    except ValueError:
        return response.reason_phrase or "no details"
    error = payload[0] if isinstance(payload, list) and payload else payload
    if isinstance(error, dict):
        error = error.get("error", error)
    message = error.get("message") if isinstance(error, dict) else None
    return str(message or response.reason_phrase or "no details")[:200]


DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"
BM25_MODEL = "qdrant/bm25"
IndexSchema = Literal["dense", "hybrid"]


class QdrantStore:
    """Qdrant collection adapter.

    ``schema="dense"`` is the original single unnamed vector. ``schema="hybrid"``
    stores a named dense vector plus a BM25 sparse vector that Qdrant computes
    from the chunk text on the server (Qdrant 1.15.2 or later).
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        url: str,
        collection: str,
        dimensions: int,
        schema: IndexSchema = "dense",
    ) -> None:
        self.client = client
        self.collection_url = f"{url.rstrip('/')}/collections/{quote(collection, safe='')}"
        self.dimensions = dimensions
        self.schema: IndexSchema = schema

    async def _request(
        self,
        method: str,
        suffix: str = "",
        body: dict[str, Any] | None = None,
        *,
        missing_ok: bool = False,
    ) -> dict[str, Any] | None:
        try:
            response = await self.client.request(
                method, f"{self.collection_url}{suffix}", json=body
            )
            if missing_ok and response.status_code == 404:
                return None
            response.raise_for_status()
            data: dict[str, Any] = response.json()
            if not isinstance(data, dict) or data.get("status") != "ok":
                raise ValueError("Unexpected Qdrant response")
            if (
                method != "GET"
                and (suffix.startswith("/points?") or suffix.startswith("/points/delete"))
                and data.get("result", {}).get("status") != "completed"
            ):
                raise ValueError("Qdrant operation did not complete")
            return data
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            raise IndexingError(
                "Vector storage failed. Check Qdrant, then retry the operation."
            ) from exc

    async def ensure_collection(self) -> None:
        dense = {"size": self.dimensions, "distance": "Cosine"}
        data = await self._request("GET", missing_ok=True)
        if data is None:
            body: dict[str, Any] = (
                {"vectors": dense}
                if self.schema == "dense"
                else {
                    "vectors": {DENSE_VECTOR: dense},
                    "sparse_vectors": {SPARSE_VECTOR: {"modifier": "idf"}},
                }
            )
            await self._request("PUT", body=body)
        else:
            params = data.get("result", {}).get("config", {}).get("params", {})
            vectors = params.get("vectors", {})
            sparse = None
            if self.schema == "hybrid":
                vectors = vectors.get(DENSE_VECTOR, {})
                sparse = (params.get("sparse_vectors") or {}).get(SPARSE_VECTOR)
            if (
                vectors.get("size") != self.dimensions
                or vectors.get("distance") != "Cosine"
                or (self.schema == "hybrid" and (not sparse or sparse.get("modifier") != "idf"))
            ):
                raise IndexingError(
                    "Qdrant collection has incompatible vectors. Configure a new "
                    "collection for this embedding model and index schema."
                )
        await self._request(
            "PUT",
            "/index?wait=true",
            {
                "field_name": "paper_id",
                "field_schema": "keyword",
            },
        )

    async def delete_paper(self, paper_id: str) -> None:
        await self._request(
            "POST",
            "/points/delete?wait=true",
            {
                "filter": {"must": [{"key": "paper_id", "match": {"value": paper_id}}]},
            },
            missing_ok=True,
        )

    async def query(
        self,
        vector: list[float],
        paper_ids: list[UUID],
        model: str,
        limit: int = 20,
        score_threshold: float | None = None,
        *,
        text: str | None = None,
        mode: Literal["dense", "hybrid"] = "dense",
    ) -> list[ScoredChunk]:
        """Dense search, or dense plus BM25 fused with Reciprocal Rank Fusion.

        In hybrid mode the score threshold applies to the dense prefetch only;
        the returned scores are RRF scores, not cosine similarities.
        """

        if not paper_ids:
            raise IndexingError("Retrieval requires an explicit paper selection")
        if mode == "hybrid" and (self.schema != "hybrid" or not text):
            raise IndexingError("Hybrid retrieval needs a hybrid index and the query text")
        query_filter = {
            "must": [
                {"key": "paper_id", "match": {"any": [str(value) for value in paper_ids]}},
                {"key": "embedding_model", "match": {"value": model}},
            ]
        }
        body: dict[str, Any]
        if mode == "hybrid":
            dense_prefetch: dict[str, Any] = {
                "query": vector,
                "using": DENSE_VECTOR,
                "filter": query_filter,
                "limit": limit,
            }
            if score_threshold is not None:
                dense_prefetch["score_threshold"] = score_threshold
            body = {
                "prefetch": [
                    dense_prefetch,
                    {
                        "query": {"text": text, "model": BM25_MODEL},
                        "using": SPARSE_VECTOR,
                        "filter": query_filter,
                        "limit": limit,
                    },
                ],
                "query": {"fusion": "rrf"},
                "filter": query_filter,
                "limit": limit,
                "with_payload": True,
                "with_vector": [DENSE_VECTOR],
            }
        else:
            body = {
                "query": vector,
                "filter": query_filter,
                "limit": limit,
                "with_payload": True,
                "with_vector": True,
            }
            if self.schema == "hybrid":
                body["using"] = DENSE_VECTOR
                body["with_vector"] = [DENSE_VECTOR]
            if score_threshold is not None:
                body["score_threshold"] = score_threshold
        data = await self._request("POST", "/points/query", body)
        try:
            result = QueryResult.model_validate(data["result"] if data is not None else None)
            if len(result.points) > limit:
                raise ValueError("Qdrant exceeded the candidate limit")
            return result.points
        except (ValueError, KeyError) as exc:
            raise IndexingError("Qdrant returned invalid retrieval results") from exc

    async def upsert(
        self,
        paper_id: str,
        title: str,
        chunks: list[TextChunk],
        vectors: list[list[float]],
        model: str,
    ) -> None:
        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            payload: dict[str, Any] = {
                "paper_id": paper_id,
                "paper_title": title,
                "page_number": chunk.page_number,
                "chunk_id": chunk.id,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "embedding_model": model,
            }
            if chunk.section is not None:
                payload["section"] = chunk.section
            if chunk.is_references:
                payload["is_references"] = True
            point_vector: Any = (
                vector
                if self.schema == "dense"
                else {
                    DENSE_VECTOR: vector,
                    SPARSE_VECTOR: {"text": chunk.text, "model": BM25_MODEL},
                }
            )
            points.append({"id": chunk.id, "vector": point_vector, "payload": payload})
        await self._request("PUT", "/points?wait=true", {"points": points})
