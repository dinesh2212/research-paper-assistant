"""Cross-encoder reranking through a Hugging Face Text Embeddings Inference server.

TEI serves rerankers such as BAAI/bge-reranker-v2-m3 at ``POST /rerank``:
request ``{"query": ..., "texts": [...]}``, response ``[{"index": i, "score": s}]``.
Ollama has no official reranker support, so the reranker runs as its own service.
"""

from collections.abc import Sequence

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from research_paper_assistant.services.indexing import IndexingError


class RerankingError(IndexingError):
    """The reranker could not score the candidates."""


class RerankScore(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="ignore")

    index: int = Field(ge=0)
    score: float


_SCORES = TypeAdapter(list[RerankScore])


class TeiReranker:
    def __init__(self, client: httpx.AsyncClient, url: str, batch_size: int = 32) -> None:
        self.client = client
        self.url = url.rstrip("/")
        self.batch_size = batch_size

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one relevance score per text, in the order given."""

        scores: list[float] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            try:
                response = await self.client.post(
                    f"{self.url}/rerank",
                    json={"query": query, "texts": batch, "truncate": True, "raw_scores": False},
                )
                response.raise_for_status()
                results = _SCORES.validate_python(response.json())
            except (httpx.HTTPError, ValueError, ValidationError) as exc:
                raise RerankingError(
                    "Reranking failed. Check the reranker service or set RERANKER_ENABLED=false."
                ) from exc
            by_index = {item.index: item.score for item in results}
            if len(results) != len(batch) or sorted(by_index) != list(range(len(batch))):
                raise RerankingError("The reranker returned an incomplete set of scores")
            scores.extend(by_index[index] for index in range(len(batch)))
        return scores
