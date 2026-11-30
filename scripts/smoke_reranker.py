"""Check a live TEI reranker with synthetic text and report one batch's latency."""

import argparse
import asyncio
import time

import httpx
from research_paper_assistant.services.reranking import TeiReranker


async def check(url: str) -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        deadline = time.monotonic() + 600
        while True:
            try:
                response = await client.get(f"{url.rstrip('/')}/health")
                response.raise_for_status()
                break
            except httpx.HTTPError:
                if time.monotonic() >= deadline:
                    raise
                await asyncio.sleep(5)
        started = time.perf_counter()
        scores = await TeiReranker(client, url).score(
            "What is the capital of France?",
            ["The capital of France is Paris.", "Battery capacity declines during charge cycles."],
        )
        assert len(scores) == 2 and scores[0] > scores[1], scores
        print(
            "PASS: live reranker scored the relevant text higher; "
            f"batch {time.perf_counter() - started:.3f}s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8081")
    asyncio.run(check(parser.parse_args().url))
