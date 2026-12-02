import { afterEach, describe, expect, it, vi } from "vitest";

import { streamAgentAnswer } from "./api";

const request = {
  question: "Compare these papers",
  paper_ids: ["paper-a", "paper-b"],
  mode: "agent" as const,
  require_plan_approval: false,
};

afterEach(() => vi.unstubAllGlobals());

describe("agent progress stream", () => {
  it("reports an interrupted stream instead of waiting forever", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          new Response('event: route\ndata: {"route":"agent"}\n\n'),
        ),
    );
    const received = vi.fn();
    await expect(streamAgentAnswer(request, received)).rejects.toThrow(
      "ended before a result",
    );
    expect(received).toHaveBeenCalledOnce();
  });

  it("accepts a terminal error event", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          new Response(
            'event: error\ndata: {"detail":"Model unavailable"}\n\n',
          ),
        ),
    );
    const received = vi.fn();
    await streamAgentAnswer(request, received);
    expect(received).toHaveBeenCalledWith({
      type: "error",
      data: { detail: "Model unavailable" },
    });
  });
});
