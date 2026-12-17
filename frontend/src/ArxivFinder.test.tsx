import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import { authors, licenceLabel } from "./arxivFormat";

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status });

const CC_BY = "creativecommons.org/licenses/by/4.0/";
const ARXIV_ONLY = "arxiv.org/licenses/nonexclusive-distrib/1.0/";

const found = (count: number) =>
  Array.from({ length: count }, (_, index) => ({
    arxiv_id: `2401.000${String(index).padStart(2, "0")}`,
    title: `Adaptive retrieval paper ${String(index)}`,
    authors: ["Ada Lovelace", "Alan Turing", "Grace Hopper", "Edsger Dijkstra"],
    year: "2024",
    category: "cs.CL",
    summary: "When to retrieve.",
    score: index === count - 1 ? 0.3 : 0.8 - index / 100,
    weak: index === count - 1,
    url: `https://arxiv.org/abs/2401.000${String(index).padStart(2, "0")}`,
  }));

function finderResponse(demo = false) {
  return {
    terms: [{ phrase: "adaptive retrieval", synonyms: [] }],
    rounds: [
      { terms: ["adaptive retrieval", "generation"], results: 4, new: 4 },
      { terms: ["adaptive retrieval"], results: 30, new: 8 },
    ],
    papers: found(12),
    in_library: [
      {
        arxiv_id: "2310.11511",
        title: "Self-RAG",
        paper_id: "self-rag",
        score: 0.7,
      },
    ],
    close_matches: 11,
    note: "",
    open_licence_only: demo,
    max_per_load: demo ? 5 : 10,
  };
}

function backend({ demo = false } = {}) {
  let papers = [{ id: "self-rag", title: "Self-RAG", status: "ready" }] as {
    id: string;
    title: string;
    status: string;
  }[];
  const calls: { url: string; body: unknown }[] = [];
  vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
    const url = input as string;
    const body =
      typeof init?.body === "string"
        ? (JSON.parse(init.body) as unknown)
        : null;
    calls.push({ url, body });
    if (url === "/api/v1/config")
      return Promise.resolve(
        json({
          demo_mode: demo,
          library_editable: !demo,
          model_provider: "ollama",
          generation_model: "gemma4:12b",
          arxiv_finder: true,
          arxiv_max_per_load: demo ? 5 : 10,
        }),
      );
    if (url === "/api/v1/agent/config")
      return Promise.resolve(json({ detail: "Not Found" }, 404));
    if (url === "/api/v1/health/ready")
      return Promise.resolve(
        json({
          status: "ok",
          services: {
            database: { status: "ok", latency_ms: 1, detail: "ok" },
            qdrant: { status: "ok", latency_ms: 1, detail: "ok" },
            ollama: { status: "ok", latency_ms: 1, detail: "ok" },
          },
        }),
      );
    if (url === "/api/v1/arxiv/search")
      return Promise.resolve(json(finderResponse(demo)));
    if (url.startsWith("/api/v1/arxiv/licence/")) {
      const id = url.split("/").pop() ?? "";
      const licence = id.endsWith("01") ? ARXIV_ONLY : CC_BY;
      return Promise.resolve(
        json({ arxiv_id: id, licence, redistributable: licence === CC_BY }),
      );
    }
    if (url === "/api/v1/arxiv/load") {
      const ids = (body as { arxiv_ids: string[] }).arxiv_ids;
      papers = [
        ...ids.map((id) => ({ id: `paper-${id}`, title: id, status: "ready" })),
        ...papers,
      ];
      return Promise.resolve(
        json({
          results: ids.map((id) => ({
            arxiv_id: id,
            status: "loaded",
            detail: "",
            paper_id: `paper-${id}`,
            licence: CC_BY,
          })),
        }),
      );
    }
    if (url === "/api/v1/papers") return Promise.resolve(json(papers));
    return Promise.resolve(
      json({
        question: "When should RAG retrieve?",
        paper_ids: [],
        candidate_count: 0,
        answer: "Adaptively. [1]",
        insufficient_evidence: false,
        sources: [],
      }),
    );
  });
  return calls;
}

afterEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
});

describe("arXiv finder", () => {
  it("names licences and shortens author lists", () => {
    expect(licenceLabel(CC_BY)).toBe("CC BY 4.0");
    expect(licenceLabel("creativecommons.org/licenses/by-nc-sa/4.0/")).toBe(
      "CC BY-NC-SA 4.0",
    );
    expect(licenceLabel("creativecommons.org/publicdomain/zero/1.0/")).toBe(
      "CC0 1.0",
    );
    expect(licenceLabel(ARXIV_ONLY)).toBe("arXiv licence");
    expect(licenceLabel("")).toBe("No licence listed");
    expect(authors(["A", "B", "C", "D"])).toBe("A, B, C et al.");
  });

  it("finds papers, loads the chosen ones and answers with them", async () => {
    const calls = backend();
    render(<App />);
    fireEvent.change(await screen.findByLabelText("Your question"), {
      target: { value: "When should RAG retrieve?" },
    });
    fireEvent.click(
      await screen.findByRole("checkbox", {
        name: /Also find papers on arXiv/,
      }),
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Find papers on arXiv" }),
    );

    const list = await screen.findByRole("region", {
      name: "Papers found on arXiv",
    });
    expect(list).toHaveTextContent("2 searches, dropping the least important");
    expect(
      screen.getAllByRole("link", { name: /Adaptive retrieval paper/ }),
    ).toHaveLength(10);
    expect(await screen.findAllByText("Licence: CC BY 4.0")).not.toHaveLength(
      0,
    );
    fireEvent.click(screen.getByRole("button", { name: "Show 2 more" }));
    expect(screen.getByText("weak match")).toBeInTheDocument();
    expect(screen.getAllByText("80% match")).toHaveLength(1);

    fireEvent.click(
      screen.getByRole("checkbox", { name: "Adaptive retrieval paper 0" }),
    );
    fireEvent.click(
      screen.getByRole("checkbox", { name: "Adaptive retrieval paper 2" }),
    );
    fireEvent.click(within(list).getByRole("checkbox", { name: "Self-RAG" }));
    fireEvent.click(
      screen.getByRole("button", { name: "Load 2 papers and answer" }),
    );

    expect(
      await screen.findByText("Adaptively.", { exact: false }),
    ).toBeInTheDocument();
    const load = calls.find((call) => call.url === "/api/v1/arxiv/load");
    expect(load?.body).toEqual({ arxiv_ids: ["2401.00000", "2401.00002"] });
    const asked = calls.find((call) => call.url === "/api/v1/answers");
    expect(asked?.body).toMatchObject({
      paper_ids: ["paper-2401.00000", "paper-2401.00002", "self-rag"],
    });
    await waitFor(() =>
      expect(
        screen.getByRole("checkbox", { name: "2401.00000" }),
      ).toBeChecked(),
    );
  });

  it("on the demo, papers whose licence forbids sharing cannot be ticked", async () => {
    backend({ demo: true });
    render(<App />);
    fireEvent.change(await screen.findByLabelText("Your question"), {
      target: { value: "When should RAG retrieve?" },
    });
    fireEvent.click(
      await screen.findByRole("checkbox", {
        name: /Also find papers on arXiv/,
      }),
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Find papers on arXiv" }),
    );
    expect(
      await screen.findByText(/loads only papers whose licence allows sharing/),
    ).toBeInTheDocument();
    expect(
      await screen.findByText(
        "Licence: arXiv licence (cannot be loaded on the demo)",
      ),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("checkbox", { name: "Adaptive retrieval paper 1" }),
    ).toBeDisabled();
  });
});
