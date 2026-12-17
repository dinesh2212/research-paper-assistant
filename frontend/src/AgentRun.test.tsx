import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import { describeEvent } from "./agentEvents";

const health = {
  status: "ok",
  services: {
    database: { status: "ok", latency_ms: 1, detail: "SQLite reachable" },
    qdrant: { status: "ok", latency_ms: 1, detail: "Qdrant reachable" },
    ollama: { status: "ok", latency_ms: 1, detail: "Ollama reachable" },
  },
};
const papers = [
  { id: "paper-a", title: "Battery study", status: "ready" },
  { id: "paper-b", title: "Water study", status: "ready" },
];
const config = {
  enabled: true,
  provider: "ollama",
  model: "gemma4:12b",
  max_verify_rounds: 3,
  timeout_seconds: 600,
};
const plan = {
  task: "comparison",
  aspects: ["method", "result"],
  steps: [{ question: "What method?", papers: ["P1", "P2"], aspect: "" }],
};
const source = (id: number, paper: string, title: string, page: number) => ({
  source_id: id,
  paper_id: paper,
  paper_title: title,
  page_number: page,
  chunk_id: `chunk-${String(id)}`,
  excerpt: `Excerpt ${String(id)}`,
  score: 0.9,
  section: null,
  origin: "search",
});
const final = {
  run_id: "run-1",
  route: "agent",
  route_reason: "comparison",
  status: "partial",
  question: "Compare them",
  paper_ids: ["paper-a", "paper-b"],
  answer:
    "Battery study reports 91% retention [1]\n\nWater study reports 84% [2] [3]",
  insufficient_evidence: false,
  sources: [
    source(1, "paper-a", "Battery study", 4),
    source(2, "paper-b", "Water study", 7),
    source(3, "paper-b", "Water study", 8),
  ],
  plan,
  comparison: {
    columns: ["method", "result"],
    rows: [
      {
        paper_id: "paper-a",
        paper_title: "Battery study",
        cells: [
          { text: "Cycling tests", source_ids: [1], verified: true },
          { text: null, source_ids: [], verified: false },
        ],
      },
    ],
  },
  unverified: ["Water study — method: Uses sensors."],
  stop_reason: null,
  verified_round: 1,
  usage: {
    steps: 9,
    llm_calls: 7,
    tool_calls: 2,
    invalid_tool_calls: 0,
    judge_calls: 6,
    verify_rounds: 1,
    latency_seconds: 42.4,
  },
};

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status });

function sse(events: [string, unknown][]): Response {
  const text = events
    .map(([type, data]) => `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`)
    .join("");
  return new Response(text, {
    headers: { "Content-Type": "text/event-stream" },
  });
}

function mockBackend(
  agent: ((url: string, body: unknown) => Response) | null,
  answers?: () => Response,
) {
  return vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
    const url = input as string;
    if (url === "/api/v1/health/ready") return Promise.resolve(json(health));
    if (url === "/api/v1/papers") return Promise.resolve(json(papers));
    if (url === "/api/v1/agent/config")
      return Promise.resolve(
        agent ? json(config) : json({ detail: "Not Found" }, 404),
      );
    if (url === "/api/v1/answers" && answers) return Promise.resolve(answers());
    if (agent && url.startsWith("/api/v1/agent/")) {
      const body: unknown = JSON.parse(init?.body as string);
      return Promise.resolve(agent(url, body));
    }
    return Promise.reject(new Error(`unexpected ${url}`));
  });
}

async function askAbout(question: string) {
  fireEvent.click(
    await screen.findByRole("checkbox", { name: "Battery study" }),
  );
  fireEvent.click(screen.getByRole("checkbox", { name: "Water study" }));
  fireEvent.change(screen.getByLabelText("Your question"), {
    target: { value: question },
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("agent mode", () => {
  it("is hidden when the backend has the agent switched off", async () => {
    mockBackend(null);
    render(<App />);
    await screen.findByRole("checkbox", { name: "Battery study" });
    expect(screen.queryByText("Answer mode")).not.toBeInTheDocument();
  });

  it("streams progress, then shows the answer, table and unverified claims", async () => {
    const fetchMock = mockBackend(() =>
      sse([
        [
          "route",
          { route: "agent", reason: "needs a comparison", run_id: "run-1" },
        ],
        ["plan", { ...plan, round: 1 }],
        [
          "tool_call",
          {
            name: "search_papers",
            args: { query: "method", papers: ["P2"] },
            valid: true,
          },
        ],
        [
          "tool_result",
          { name: "search_papers", valid: true, evidence: [2, 3] },
        ],
        ["verification", { round: 1, claims: 4, supported: 3, replan: false }],
        ["final", final],
      ]),
    );
    render(<App />);
    expect(await screen.findByText("Answer mode")).toBeInTheDocument();
    await askAbout("Compare them");
    fireEvent.click(screen.getByRole("button", { name: "Get answer" }));

    const progress = await screen.findByRole("list", {
      name: "Agent progress",
    });
    expect(
      within(progress).getByText(
        "Routed to deep comparison: needs a comparison",
      ),
    ).toBeInTheDocument();
    expect(
      within(progress).getByText("Searched Water study for “method”"),
    ).toBeInTheDocument();
    expect(
      within(progress).getByText("Checked claims (round 1): 3 of 4 verified"),
    ).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/agent/answers/stream",
      expect.objectContaining({
        body: JSON.stringify({
          question: "Compare them",
          paper_ids: ["paper-a", "paper-b"],
          mode: "auto",
          require_plan_approval: false,
          limit: 8,
        }),
      }),
    );

    expect(
      await screen.findByText(/Battery study reports 91% retention/),
    ).toBeInTheDocument();
    const citation = screen.getAllByRole("link", { name: "[1]" })[0];
    expect(citation).toHaveAttribute("href", "#agent-source-1");
    const table = screen.getByRole("table");
    expect(within(table).getByText("Cycling tests")).toBeInTheDocument();
    expect(within(table).getByText("No verified finding")).toBeInTheDocument();
    expect(screen.getByText("Not verified (1)")).toBeInTheDocument();
    expect(
      screen.getByText(/Some claims could not be verified/),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Deep comparison · 42 s · 7 model calls · 2 tool calls/),
    ).toBeInTheDocument();
    expect(document.getElementById("agent-source-3")).toHaveTextContent(
      "Excerpt 3",
    );
    expect(screen.getByRole("button", { name: "Get answer" })).toBeEnabled();
  });

  it("says a run stopped early instead of claiming the papers lack evidence", async () => {
    const stopped = {
      ...final,
      status: "partial",
      insufficient_evidence: true,
      answer:
        "The run stopped early (time budget reached) before anything could be checked against the papers, so there is no verified answer. This is not a finding that the papers lack the evidence.",
      unverified: [
        "Battery study — method: Cycling tests. (not checked: time budget reached)",
      ],
      stop_reason: "time budget reached",
    };
    mockBackend(() =>
      sse([
        [
          "route",
          { route: "agent", reason: "needs a comparison", run_id: "run-1" },
        ],
        ["final", stopped],
      ]),
    );
    render(<App />);
    expect(await screen.findByText("Answer mode")).toBeInTheDocument();
    await askAbout("Compare them");
    fireEvent.click(screen.getByRole("button", { name: "Get answer" }));

    expect(
      await screen.findByText(/The run stopped early \(time budget reached\)/),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Nothing could be verified before the run stopped/),
    ).toBeInTheDocument();
    expect(screen.getByText("Not verified (1)")).toBeInTheDocument();
    expect(screen.queryByText(/do not provide enough evidence/)).toBeNull();
    expect(
      screen.queryByRole("button", { name: /helpful/i }),
    ).not.toBeInTheDocument();
  });

  it("uses the original endpoint for a quick answer", async () => {
    const fetchMock = mockBackend(
      () => json({}),
      () =>
        json({
          question: "Fact?",
          paper_ids: ["paper-a", "paper-b"],
          candidate_count: 0,
          answer: "Quick reply.",
          insufficient_evidence: false,
          sources: [],
        }),
    );
    render(<App />);
    fireEvent.click(await screen.findByRole("radio", { name: /Quick answer/ }));
    expect(
      screen.getByRole("checkbox", { name: "Review the plan before it runs" }),
    ).toBeDisabled();
    await askAbout("Fact?");
    fireEvent.click(screen.getByRole("button", { name: "Get answer" }));
    expect(await screen.findByText("Quick reply.")).toBeInTheDocument();
    expect(fetchMock).toHaveBeenLastCalledWith(
      "/api/v1/answers",
      expect.anything(),
    );
  });

  it("pauses for plan review and resumes when approved", async () => {
    const calls: [string, unknown][] = [];
    mockBackend((url, body) => {
      calls.push([url, body]);
      if (url.endsWith("/resume/stream"))
        return sse([
          [
            "verification",
            { round: 1, claims: 2, supported: 2, replan: false },
          ],
          ["final", { ...final, status: "completed", unverified: [] }],
        ]);
      return sse([
        ["route", { route: "agent", reason: "comparison", run_id: "run-1" }],
        ["plan", { ...plan, round: 1 }],
        ["awaiting_approval", { run_id: "run-1", plan }],
        ["final", { ...final, status: "awaiting_approval", answer: "" }],
      ]);
    });
    render(<App />);
    fireEvent.click(
      await screen.findByRole("radio", { name: /Deep comparison/ }),
    );
    fireEvent.click(
      screen.getByRole("checkbox", { name: "Review the plan before it runs" }),
    );
    await askAbout("Compare them");
    fireEvent.click(screen.getByRole("button", { name: "Get answer" }));

    const review = await screen.findByRole("region", {
      name: "Plan to review",
    });
    expect(within(review).getByText("What method?")).toBeInTheDocument();
    expect(
      within(review).getByText("(Battery study, Water study)"),
    ).toBeInTheDocument();
    // The form stays busy until the plan is approved or rejected.
    expect(screen.getByRole("button", { name: "Answering…" })).toBeDisabled();
    expect(calls[0]?.[1]).toMatchObject({
      mode: "agent",
      require_plan_approval: true,
    });

    fireEvent.click(
      within(review).getByRole("button", { name: "Approve plan" }),
    );
    expect(
      await screen.findByText(/Battery study reports 91% retention/),
    ).toBeInTheDocument();
    expect(calls[1]).toEqual([
      "/api/v1/agent/runs/run-1/resume/stream",
      { approved: true },
    ]);
    expect(screen.queryByText(/Some claims could not be verified/)).toBeNull();
    expect(screen.getByText("Plan approved")).toBeInTheDocument();
  });

  it("shows stream errors and request failures", async () => {
    let attempt = 0;
    mockBackend(() => {
      attempt += 1;
      return attempt === 1
        ? sse([["error", { detail: "Paper not found" }]])
        : json({ detail: "Paper is processing" }, 409);
    });
    render(<App />);
    await askAbout("Compare them");
    fireEvent.click(await screen.findByRole("button", { name: "Get answer" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Paper not found",
    );
    fireEvent.click(screen.getByRole("button", { name: "Get answer" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Paper is processing",
    );
  });
});

describe("describeEvent", () => {
  const titles = ["Battery study", "Water study"];

  it("names papers and steps in plain words", () => {
    expect(
      describeEvent(
        {
          type: "tool_call",
          data: {
            name: "get_page",
            args: { paper: "P1", page: 3 },
            valid: false,
          },
        },
        titles,
      ),
    ).toBe(
      "Read page 3 of Battery study (invalid call, sent back to the model)",
    );
    expect(
      describeEvent(
        {
          type: "tool_result",
          data: {
            name: "search_papers",
            fallback: true,
            paper: "P2",
            evidence: [1],
          },
        },
        titles,
      ),
    ).toBe("Searched Water study directly: 1 passages");
    expect(
      describeEvent(
        {
          type: "tool_call",
          data: { name: "get_metadata", args: { paper: "P2" }, valid: true },
        },
        titles,
      ),
    ).toBe("Read the details of Water study");
    expect(
      describeEvent(
        {
          type: "tool_result",
          data: { name: "get_metadata", valid: true, evidence: [] },
        },
        titles,
      ),
    ).toBeNull();
    expect(
      describeEvent(
        { type: "plan", data: { ...plan, task: "comparison", round: 2 } },
        titles,
      ),
    ).toBe(
      "Round 2: re-planned to find support for unverified claims (1 steps)",
    );
    expect(
      describeEvent(
        {
          type: "verification",
          data: { round: 2, claims: 5, supported: 3, replan: true },
        },
        titles,
      ),
    ).toBe(
      "Checked claims (round 2): 3 of 5 verified, searching again for the rest",
    );
  });
});
