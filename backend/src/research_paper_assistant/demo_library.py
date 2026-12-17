"""Load the public demo's paper library from arXiv (Upgrade H).

Only papers whose arXiv licence allows redistribution are loaded, because the demo
shows their text to anyone. The licence is read from each paper's arXiv page at load
time, so a paper is skipped if its licence differs from what the list below expects.

Run on the server, against the running API:

    docker compose -f compose.prod.yaml --env-file .env.prod exec backend \\
        python -m research_paper_assistant.demo_library

ADMIN_TOKEN must be set in the environment; inside the backend container it already is.
"""

import argparse
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

# Openly licensed papers on the demo's four topics. Titles and licences were read from
# arXiv on 17 Dec 2026 (CC BY 4.0 unless noted) and are checked again at load time.
DEFAULT_PAPERS: tuple[str, ...] = (
    # RAG, agents and evaluation
    "2210.03629",  # ReAct: Synergizing Reasoning and Acting in Language Models
    "2310.11511",  # Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection
    "2403.14403",  # Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large... (CC0 1.0)
    "2404.16130",  # From Local to Global: A Graph RAG Approach to Query-Focused Summarization
    "2309.15217",  # Ragas: Automated Evaluation of Retrieval Augmented Generation
    "2311.09476",  # ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation...
    "2402.03216",  # M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text...
    "2308.11432",  # A Survey on Large Language Model based Autonomous Agents
    "2402.07927",  # A Systematic Survey of Prompt Engineering in Large Language Models...
    "2401.18059",  # RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval
    "2408.08067",  # RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented...
    "2407.01219",  # Searching for Best Practices in Retrieval-Augmented Generation
    "2403.10131",  # RAFT: Adapting Language Model to Domain Specific RAG
    "2407.16833",  # Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study...
    "2407.11005",  # RAGBench: Explainable Benchmark for Retrieval-Augmented Generation Systems
    "2303.11366",  # Reflexion: Language Agents with Verbal Reinforcement Learning
    "2308.08155",  # AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation
    "2308.00352",  # MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework
    "2308.03688",  # AgentBench: Evaluating LLMs as Agents
    # LLMs in finance
    "2412.20138",  # TradingAgents: Multi-Agents LLM Financial Trading Framework
    "2311.13743",  # FinMem: A Performance-Enhanced LLM Trading Agent with Layered Memory and...
    "2502.13165",  # HedgeAgents: A Balanced-aware Multi-agent Financial Trading System
    "2402.18485",  # A Multimodal Foundation Agent for Financial Trading: Tool-Augmented...
    "2311.10723",  # Large Language Models in Finance: A Survey
    "2408.06361",  # Large Language Model Agent in Financial Trading: A Survey
    "2402.10986",  # FinTral: A Family of GPT-4 Level Multimodal Financial Large... (CC BY-SA 4.0)
    "2308.00016",  # Alpha-GPT: Human-AI Interactive Alpha Mining for Quantitative Investment
    "2502.16789",  # AlphaAgent: LLM-Driven Alpha Mining with Regularized Exploration to...
    "2105.07624",  # TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual...
    "2404.07221",  # Improving Retrieval for RAG based Question Answering Models on Financial...
    # Core LLM methods
    "2201.11903",  # Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
    "2203.11171",  # Self-Consistency Improves Chain of Thought Reasoning in Language Models
    "2305.10601",  # Tree of Thoughts: Deliberate Problem Solving with Large Language Models
    "2305.14314",  # QLoRA: Efficient Finetuning of Quantized LLMs
    "2305.18290",  # Direct Preference Optimization: Your Language Model is Secretly a Reward Model
    "2310.06825",  # Mistral 7B
    "2312.00752",  # Mamba: Linear-Time Sequence Modeling with Selective State Spaces
    "2309.06180",  # Efficient Memory Management for Large Language Model Serving with...
    "2408.03314",  # Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling...
    "2402.06196",  # Large Language Models: A Survey
    # AI safety and reliability
    "2401.01313",  # A Comprehensive Survey of Hallucination Mitigation Techniques in Large...
    "2303.08896",  # SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for...
    "2302.09664",  # Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in...
    "2207.05221",  # Language Models (Mostly) Know What They Know
    "2310.13548",  # Towards Understanding Sycophancy in Language Models
    "2212.08073",  # Constitutional AI: Harmlessness from AI Feedback
    "2312.06674",  # Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations
    "2310.12815",  # Formalizing and Benchmarking Prompt Injection Attacks and Defenses
    "2403.14720",  # Defending Against Indirect Prompt Injection Attacks With Spotlighting
    "2503.18813",  # Defeating Prompt Injections by Design
)

# Licences that let anyone redistribute the full text, including commercially.
REDISTRIBUTABLE = re.compile(
    r"creativecommons\.org/(licenses/(by|by-sa)/\d\.\d|publicdomain/zero/1\.0)/?$"
)
LICENSE_LINK = re.compile(
    r"https?://(creativecommons\.org/[a-z/.\-0-9]+|arxiv\.org/licenses/[a-z/.\-0-9]+)"
)
ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")
USER_AGENT = "research-paper-assistant-demo-loader/1.0 (+https://github.com/dinesh2212)"


class LoadError(Exception):
    pass


@dataclass
class Outcome:
    arxiv_id: str
    status: str  # loaded, skipped, exists, failed
    detail: str


def arxiv_license(client: httpx.Client, arxiv_id: str) -> str:
    """The licence URL linked from the paper's arXiv page, without the scheme."""

    response = client.get(f"https://arxiv.org/abs/{arxiv_id}")
    response.raise_for_status()
    links = [match.group(1).rstrip("/") + "/" for match in LICENSE_LINK.finditer(response.text)]
    licences = [link for link in links if "creativecommons" in link or "/licenses/" in link]
    if not licences:
        raise LoadError("no licence link found on the arXiv page")
    return licences[0]


def load(
    client: httpx.Client,
    api: str,
    admin_token: str,
    arxiv_ids: list[str],
    pause: Callable[[float], None] = time.sleep,
    wait_seconds: float | None = None,
) -> list[Outcome]:
    """Check each licence, download allowed PDFs and upload them; then wait for indexing.

    Papers an earlier run already uploaded are skipped without asking arXiv again, so an
    interrupted run can simply be repeated.
    """

    headers = {"Authorization": f"Bearer {admin_token}"}
    api = api.rstrip("/")
    outcomes: list[Outcome] = []
    uploaded: dict[str, str] = {}
    present = library_files(client, api)
    asked_arxiv = False
    for arxiv_id in arxiv_ids:
        if not ARXIV_ID.match(arxiv_id):
            outcomes.append(Outcome(arxiv_id, "failed", "not an arXiv identifier"))
            continue
        if f"{arxiv_id}.pdf" in present:
            status = present[f"{arxiv_id}.pdf"]
            if status == "failed":
                outcomes.append(
                    Outcome(arxiv_id, "failed", "indexing failed; rerun with --retry-failed")
                )
            else:
                outcomes.append(Outcome(arxiv_id, "exists", "already in the library"))
            continue
        if asked_arxiv:
            pause(3)  # arXiv asks automated clients to wait between requests
        asked_arxiv = True
        try:
            licence = arxiv_license(client, arxiv_id)
            if not REDISTRIBUTABLE.search(licence.rstrip("/")):
                outcomes.append(Outcome(arxiv_id, "skipped", f"licence {licence}"))
                continue
            pause(3)
            pdf = client.get(f"https://arxiv.org/pdf/{arxiv_id}")
            pdf.raise_for_status()
            if not pdf.content.startswith(b"%PDF"):
                raise LoadError("arXiv did not return a PDF")
            reply = client.post(
                f"{api}/api/v1/papers",
                headers=headers,
                files={"file": (f"{arxiv_id}.pdf", pdf.content, "application/pdf")},
            )
        except (httpx.HTTPError, LoadError) as exc:
            outcomes.append(Outcome(arxiv_id, "failed", str(exc)))
            continue
        if reply.status_code == 409:
            outcomes.append(Outcome(arxiv_id, "exists", "already in the library"))
        elif reply.status_code == 201:
            uploaded[arxiv_id] = reply.json()["id"]
            outcomes.append(Outcome(arxiv_id, "loaded", licence))
        else:
            outcomes.append(Outcome(arxiv_id, "failed", f"API HTTP {reply.status_code}"))

    wait_until_indexed(
        client, api, uploaded, outcomes, pause, wait_seconds or indexing_wait(len(uploaded))
    )
    return outcomes


def library_files(client: httpx.Client, api: str) -> dict[str, str]:
    """File name -> status of every paper already in the library."""

    reply = client.get(f"{api}/api/v1/papers")
    if reply.status_code != 200:
        return {}
    return {
        str(paper.get("original_filename", "")): str(paper.get("status", ""))
        for paper in reply.json()
    }


def indexing_wait(papers: int) -> float:
    """Free model tiers pause often, so allow two minutes a paper, at least ten in all."""

    return max(600.0, 120.0 * papers)


def retry_failed(
    client: httpx.Client,
    api: str,
    admin_token: str,
    pause: Callable[[float], None] = time.sleep,
    wait_seconds: float | None = None,
) -> list[Outcome]:
    """Requeue every paper whose indexing failed, then wait for them."""

    api = api.rstrip("/")
    headers = {"Authorization": f"Bearer {admin_token}"}
    outcomes: list[Outcome] = []
    requeued: dict[str, str] = {}
    papers = client.get(f"{api}/api/v1/papers").json()
    for paper in papers:
        if paper.get("status") != "failed":
            continue
        reply = client.post(f"{api}/api/v1/papers/{paper['id']}/retry", headers=headers)
        name = str(paper.get("title", paper["id"]))[:40]
        if reply.status_code == 202:
            requeued[name] = paper["id"]
            outcomes.append(Outcome(name, "loaded", "requeued"))
        else:
            outcomes.append(Outcome(name, "failed", f"retry HTTP {reply.status_code}"))
    wait_until_indexed(
        client, api, requeued, outcomes, pause, wait_seconds or indexing_wait(len(requeued))
    )
    return outcomes


def wait_until_indexed(
    client: httpx.Client,
    api: str,
    uploaded: dict[str, str],
    outcomes: list[Outcome],
    pause: Callable[[float], None],
    wait_seconds: float,
) -> None:
    deadline = time.monotonic() + wait_seconds
    pending = dict(uploaded)
    while pending and time.monotonic() < deadline:
        for arxiv_id, paper_id in list(pending.items()):
            status = client.get(f"{api}/api/v1/papers/{paper_id}").json().get("status")
            if status in {"ready", "failed"}:
                del pending[arxiv_id]
                if status == "failed":
                    for outcome in outcomes:
                        if outcome.arxiv_id == arxiv_id:
                            outcome.status = "failed"
                            outcome.detail = "indexing failed; rerun with --retry-failed"
        if pending:
            pause(5)
    for arxiv_id in pending:
        for outcome in outcomes:
            if outcome.arxiv_id == arxiv_id:
                outcome.detail += " (still indexing when the loader stopped waiting)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="API base address")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="re-index papers whose indexing failed (for example on a model quota error)",
    )
    parser.add_argument(
        "arxiv_ids", nargs="*", help="arXiv IDs to load instead of the default list"
    )
    args = parser.parse_args(argv)
    token = os.environ.get("ADMIN_TOKEN", "")
    if not token:
        print("Set ADMIN_TOKEN to the API's admin token.", file=sys.stderr)
        return 2
    with httpx.Client(
        timeout=120, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    ) as client:
        if args.retry_failed:
            outcomes = retry_failed(client, args.api, token)
        else:
            outcomes = load(client, args.api, token, args.arxiv_ids or list(DEFAULT_PAPERS))
    for outcome in outcomes:
        print(f"{outcome.arxiv_id:<12} {outcome.status:<8} {outcome.detail}")
    failed = sum(outcome.status == "failed" for outcome in outcomes)
    if not failed:
        return 0
    print(
        f"\n{failed} failed. If indexing failed on the model's limits, run this again with "
        "--retry-failed after the limit resets; the other papers are kept.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
