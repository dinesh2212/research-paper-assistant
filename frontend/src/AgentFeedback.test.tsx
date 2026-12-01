import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import AgentRunView from "./AgentRun";
import type { AgentResult } from "./api";
import type { AgentRunState } from "./useAgentRun";

const result: AgentResult = {
  run_id: "run-1",
  route: "agent",
  route_reason: "comparison",
  status: "partial",
  question: "Compare them",
  paper_ids: ["paper-a"],
  answer:
    "Battery study reports 91% retention [1]\n\nIt used cycling tests [1]",
  insufficient_evidence: false,
  sources: [
    {
      source_id: 1,
      paper_id: "paper-a",
      paper_title: "Battery study",
      page_number: 4,
      chunk_id: "c1",
      excerpt: "Excerpt",
      score: 0.9,
      section: null,
      origin: "search",
    },
  ],
  plan: null,
  comparison: {
    columns: ["method"],
    rows: [
      {
        paper_id: "paper-a",
        paper_title: "Battery study",
        cells: [{ text: "Cycling tests", source_ids: [1], verified: true }],
      },
    ],
  },
  unverified: [],
  stop_reason: "tool-call budget reached",
  verified_round: 2,
  usage: {
    steps: 9,
    llm_calls: 7,
    tool_calls: 12,
    invalid_tool_calls: 0,
    judge_calls: 6,
    verify_rounds: 2,
    latency_seconds: 430,
    input_tokens: 1000,
    output_tokens: 200,
    judge_input_tokens: 300,
    judge_output_tokens: 30,
  },
  request_id: "b".repeat(32),
  trace_id: "b".repeat(32),
  trace_url: "https://cloud.langfuse.com/project/p/traces/bbb",
  cost: { actual_usd: 0, estimated_usd: 0.0021, estimate_label: "gpt-4o-mini" },
};

function view(overrides: Partial<AgentResult> = {}) {
  const state: AgentRunState = {
    request: {
      question: "Compare them",
      paperIds: ["paper-a"],
      titles: ["Battery study"],
      mode: "auto",
      reviewPlan: false,
    },
    phase: "finished",
    lines: [],
    plan: null,
    result: { ...result, ...overrides },
    error: "",
  };
  render(
    <AgentRunView
      state={state}
      onDecide={() => undefined}
      onStop={() => undefined}
    />,
  );
}

describe("agent result feedback and notes", () => {
  it("says an early stop kept only verified claims when nothing is unverified", () => {
    view();
    expect(
      screen.getByText(/Every claim shown was verified/),
    ).toHaveTextContent("Stopped early: tool-call budget reached.");
    expect(screen.queryByText(/could not be verified/)).not.toBeInTheDocument();
  });

  it("keeps the unverified note when claims were left out", () => {
    view({ unverified: ["Uses sensors."] });
    expect(screen.getByText(/could not be verified/)).toBeInTheDocument();
  });

  it("offers feedback on each statement, each verified cell and the answer", () => {
    view();
    expect(
      screen.getAllByRole("button", { name: /^Mark wrong:/ }),
    ).toHaveLength(3);
    expect(
      screen.getByRole("button", {
        name: "Mark wrong: Battery study — method",
      }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("region", { name: "Rate this answer" }),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/1,530 tokens · \$0 \(est\. \$0\.0021 on gpt-4o-mini\)/),
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Trace" })).toHaveAttribute(
      "href",
      "https://cloud.langfuse.com/project/p/traces/bbb",
    );
  });

  it("offers no feedback without a request id", () => {
    view({ request_id: null });
    expect(
      screen.queryByRole("button", { name: /^Mark wrong:/ }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("region", { name: "Rate this answer" }),
    ).not.toBeInTheDocument();
  });
});
