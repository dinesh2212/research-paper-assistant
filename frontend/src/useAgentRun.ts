import { useEffect, useRef, useState } from "react";

import { describeEvent } from "./agentEvents";
import {
  streamAgentAnswer,
  streamPlanDecision,
  type AgentEvent,
  type AgentMode,
  type AgentPlan,
  type AgentResult,
} from "./api";

export interface AgentRequest {
  question: string;
  paperIds: string[];
  /** Titles in the same order as paperIds; the agent calls them P1, P2, … */
  titles: string[];
  mode: AgentMode;
  reviewPlan: boolean;
}

export type Phase = "running" | "awaiting" | "finished" | "stopped" | "failed";

export interface AgentRunState {
  request: AgentRequest | null;
  phase: Phase;
  lines: string[];
  plan: { runId: string; plan: AgentPlan } | null;
  result: AgentResult | null;
  error: string;
}

const IDLE: AgentRunState = {
  request: null,
  phase: "finished",
  lines: [],
  plan: null,
  result: null,
  error: "",
};

/**
 * Runs the agent from event handlers (not effects), so React's development
 * double-invocation never starts a second, costly run on the server.
 */
export function useAgentRun(onSettled: () => void) {
  const [state, setState] = useState<AgentRunState>(IDLE);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => () => controller.current?.abort(), []);

  function update(change: Partial<AgentRunState>) {
    setState((previous) => ({ ...previous, ...change }));
    if (
      change.phase &&
      change.phase !== "running" &&
      change.phase !== "awaiting"
    )
      onSettled();
  }

  function handle(event: AgentEvent, titles: string[]) {
    if (event.type === "awaiting_approval") {
      update({
        plan: { runId: event.data.run_id, plan: event.data.plan },
        phase: "awaiting",
      });
    } else if (event.type === "final") {
      if (event.data.status !== "awaiting_approval")
        update({ result: event.data, phase: "finished" });
    } else if (event.type === "error") {
      update({ error: event.data.detail, phase: "failed" });
    } else {
      const line = describeEvent(event, titles);
      if (line)
        setState((previous) => ({
          ...previous,
          lines: [...previous.lines, line],
        }));
    }
  }

  function follow(
    titles: string[],
    start: (
      onEvent: (event: AgentEvent) => void,
      signal: AbortSignal,
    ) => Promise<void>,
  ) {
    controller.current?.abort();
    const abort = new AbortController();
    controller.current = abort;
    start((event) => {
      if (!abort.signal.aborted) handle(event, titles);
    }, abort.signal).catch((caught: unknown) => {
      if (abort.signal.aborted) return;
      update({
        error: caught instanceof Error ? caught.message : "The request failed.",
        phase: "failed",
      });
    });
  }

  function start(request: AgentRequest) {
    setState({ ...IDLE, request, phase: "running" });
    follow(request.titles, (onEvent, signal) =>
      streamAgentAnswer(
        {
          question: request.question,
          paper_ids: request.paperIds,
          mode: request.mode,
          require_plan_approval: request.reviewPlan,
        },
        onEvent,
        signal,
      ),
    );
  }

  function decide(approved: boolean) {
    const { plan, request } = state;
    if (!plan || !request) return;
    setState((previous) => ({
      ...previous,
      plan: null,
      phase: "running",
      lines: [...previous.lines, approved ? "Plan approved" : "Plan rejected"],
    }));
    follow(request.titles, (onEvent, signal) =>
      streamPlanDecision(plan.runId, approved, onEvent, signal),
    );
  }

  function stop() {
    controller.current?.abort();
    update({ phase: "stopped" });
  }

  function clear() {
    controller.current?.abort();
    setState(IDLE);
  }

  return { state, start, decide, stop, clear };
}
