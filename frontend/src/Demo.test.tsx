import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import { getAppConfig, LOCAL_APP_CONFIG } from "./api";

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status });

const hostedHealth = {
  status: "ok",
  services: {
    database: { status: "ok", latency_ms: 3, detail: "SQLite reachable" },
    qdrant: { status: "ok", latency_ms: 7, detail: "Qdrant reachable" },
    models: { status: "ok", latency_ms: 90, detail: "Model API reachable" },
  },
};

function mockBackend(config: unknown) {
  vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    if (input === "/api/v1/config") return Promise.resolve(json(config));
    if (input === "/api/v1/agent/config")
      return Promise.resolve(json({ detail: "Not Found" }, 404));
    if (input === "/api/v1/health/ready")
      return Promise.resolve(json(hostedHealth));
    if (input === "/api/v1/papers")
      return Promise.resolve(
        json([{ id: "p1", title: "ReAct", status: "ready" }]),
      );
    return Promise.resolve(json({ detail: "Not Found" }, 404));
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("public demo", () => {
  it("hides uploads and says answers go to a hosted model", async () => {
    mockBackend({
      demo_mode: true,
      library_editable: false,
      model_provider: "openai",
      generation_model: "gemini-flash",
    });
    render(<App />);

    expect(
      await screen.findByText(/fixed library of openly licensed arXiv papers/),
    ).toBeInTheDocument();
    expect(screen.queryByLabelText("Upload a PDF")).not.toBeInTheDocument();
    expect(screen.getByText("Public demo")).toBeInTheDocument();
    expect(screen.getByText("Browse the papers")).toBeInTheDocument();
    expect(screen.getByText("Answers by gemini-flash")).toBeInTheDocument();
    expect(screen.getByText(/sent to a hosted model API/)).toBeInTheDocument();
    expect(screen.queryByText(/stay on this machine/)).not.toBeInTheDocument();
    expect(await screen.findByText("Model API")).toBeInTheDocument();
    expect(
      await screen.findByRole("checkbox", { name: "ReAct" }),
    ).toBeEnabled();
  });

  it("keeps the local workspace when the backend has no config route", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      json({ detail: "Not Found" }, 404),
    );
    expect(await getAppConfig()).toEqual(LOCAL_APP_CONFIG);
  });

  it("ignores a config reply of the wrong shape", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(json(["unexpected"]));
    expect(await getAppConfig()).toEqual(LOCAL_APP_CONFIG);
  });
});
