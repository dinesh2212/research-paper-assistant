import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AnswerFeedback, ClaimFeedback } from "./Feedback";
import { tokensAndCost } from "./format";

const REQUEST_ID = "a".repeat(32);

function mockFetch(ok = true) {
  const fetchMock = vi.fn().mockResolvedValue(
    new Response(
      JSON.stringify(
        ok
          ? { id: "f1", sent_to_langfuse: false }
          : { detail: "No stored answer has this request id" },
      ),
      {
        status: ok ? 200 : 404,
        headers: { "Content-Type": "application/json" },
      },
    ),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function sentBodies(fetchMock: ReturnType<typeof vi.fn>): unknown[] {
  return fetchMock.mock.calls.map(([, init]): unknown => {
    const body = (init as RequestInit).body;
    return JSON.parse(typeof body === "string" ? body : "null");
  });
}

afterEach(() => vi.unstubAllGlobals());

describe("answer feedback", () => {
  it("renders nothing without a request id", () => {
    const { container } = render(<AnswerFeedback requestId={null} />);
    expect(container).toBeEmptyDOMElement();
  });

  it("sends a rating at once and a comment on request", async () => {
    const fetchMock = mockFetch();
    render(<AnswerFeedback requestId={REQUEST_ID} />);
    fireEvent.click(screen.getByRole("button", { name: "👎 No" }));
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "👎 No" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    fireEvent.change(screen.getByLabelText("What was wrong? (optional)"), {
      target: { value: "Wrong paper" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save comment" }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/feedback",
      expect.anything(),
    );
    expect(sentBodies(fetchMock)).toEqual([
      {
        target: "answer",
        request_id: REQUEST_ID,
        rating: "down",
        comment: null,
      },
      {
        target: "answer",
        request_id: REQUEST_ID,
        rating: "down",
        comment: "Wrong paper",
      },
    ]);
  });

  it("shows the server's error", async () => {
    mockFetch(false);
    render(<AnswerFeedback requestId={REQUEST_ID} />);
    fireEvent.click(screen.getByRole("button", { name: "👍 Yes" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "No stored answer has this request id",
    );
  });
});

describe("claim feedback", () => {
  it("marks a statement wrong with an optional note", async () => {
    const fetchMock = mockFetch();
    render(
      <ClaimFeedback
        requestId={REQUEST_ID}
        target={{ target: "statement", statement_index: 2 }}
        label="Model A reaches 91% accuracy."
      />,
    );
    fireEvent.click(
      screen.getByRole("button", {
        name: "Mark wrong: Model A reaches 91% accuracy.",
      }),
    );
    await screen.findByText("Saved");
    fireEvent.change(
      screen.getByLabelText("What is wrong: Model A reaches 91% accuracy."),
      { target: { value: "It is 89%" } },
    );
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    expect(sentBodies(fetchMock)[1]).toEqual({
      target: "statement",
      statement_index: 2,
      request_id: REQUEST_ID,
      rating: "down",
      comment: "It is 89%",
    });
  });

  it("marks a comparison cell correct", async () => {
    const fetchMock = mockFetch();
    render(
      <ClaimFeedback
        requestId={REQUEST_ID}
        target={{ target: "cell", paper_id: "paper-a", column: "method" }}
        label="Battery study — method"
      />,
    );
    fireEvent.click(
      screen.getByRole("button", {
        name: "Mark correct: Battery study — method",
      }),
    );
    await screen.findByText("Saved");
    expect(sentBodies(fetchMock)[0]).toEqual({
      target: "cell",
      paper_id: "paper-a",
      column: "method",
      request_id: REQUEST_ID,
      rating: "up",
      comment: null,
    });
  });
});

describe("usage line", () => {
  it("shows tokens, actual cost and a labelled estimate", () => {
    expect(
      tokensAndCost(12345, {
        actual_usd: 0,
        estimated_usd: 0.0123,
        estimate_label: "gpt-4o-mini",
      }),
    ).toBe(" · 12,345 tokens · $0 (est. $0.0123 on gpt-4o-mini)");
    expect(
      tokensAndCost(0, {
        actual_usd: 1.5,
        estimated_usd: null,
        estimate_label: null,
      }),
    ).toBe(" · $1.50");
    expect(tokensAndCost(undefined, null)).toBe("");
  });
});
