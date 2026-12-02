"""Check hybrid retrieval against live Qdrant using a temporary collection only.

Uses synthetic two-dimensional vectors, so no Ollama model or GPU is needed.
It never reads the application's SQLite database or its paper collection.
"""

import argparse
import asyncio
from uuid import uuid4, uuid5

import httpx
from research_paper_assistant.services.extraction import TextChunk
from research_paper_assistant.services.indexing import QdrantStore


async def check(url: str) -> None:
    collection = f"rpa_hybrid_smoke_{uuid4().hex}"
    paper, other = uuid4(), uuid4()
    async with httpx.AsyncClient(timeout=10) as client:
        deadline = asyncio.get_running_loop().time() + 30
        while True:
            try:
                response = await client.get(f"{url.rstrip('/')}/healthz")
                response.raise_for_status()
                break
            except httpx.HTTPError:
                if asyncio.get_running_loop().time() >= deadline:
                    raise
                await asyncio.sleep(0.25)

        store = QdrantStore(client, url, collection, 2, schema="hybrid")
        try:
            await store.ensure_collection()
            # Re-opening must validate the actual schema returned by Qdrant.
            await store.ensure_collection()
            chunks = [
                TextChunk(str(uuid5(paper, "1:0")), 1, 0, "Quasar spectroscopy uses sodium lines."),
                TextChunk(
                    str(uuid5(paper, "2:0")), 2, 0, "Battery capacity declines during cycling."
                ),
            ]
            await store.upsert(str(paper), "Selected", chunks, [[1.0, 0.0], [0.0, 1.0]], "smoke")
            excluded = TextChunk(
                str(uuid5(other, "1:0")), 1, 0, "Quasar spectroscopy sodium lines."
            )
            await store.upsert(str(other), "Unselected", [excluded], [[0.0, 1.0]], "smoke")

            dense = await store.query([0.0, 1.0], [paper], "smoke", text="quasar sodium")
            assert dense and dense[0].payload.page_number == 2
            hybrid = await store.query(
                [0.0, 1.0], [paper], "smoke", text="quasar sodium", mode="hybrid"
            )
            assert {item.payload.page_number for item in hybrid} == {1, 2}
            assert all(item.payload.paper_id == paper for item in hybrid)
            assert all(len(item.vector) == 2 for item in hybrid)
            assert not await store.query(
                [0.0, 1.0], [paper], "wrong-model", text="quasar sodium", mode="hybrid"
            )

            await store.delete_paper(str(paper))
            assert not await store.query(
                [0.0, 1.0], [paper], "smoke", text="quasar sodium", mode="hybrid"
            )
            remaining = await store.query(
                [0.0, 1.0], [other], "smoke", text="quasar sodium", mode="hybrid"
            )
            assert len(remaining) == 1 and remaining[0].payload.paper_id == other
            print("PASS: live BM25 upsert, dense/hybrid search, filtering, and scoped deletion")
        finally:
            response = await client.delete(store.collection_url)
            if response.status_code != 404:
                response.raise_for_status()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    asyncio.run(check(parser.parse_args().qdrant_url))
