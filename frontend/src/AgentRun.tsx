import { Fragment, useEffect, useState, type ReactNode } from "react";

import { papersLabel } from "./agentEvents";
import type { AgentPlan, AgentResult } from "./api";
import type { AgentRunState } from "./useAgentRun";

const CITATION = /(\[\d+\])/;

function withCitations(text: string, sourceIds: Set<number>): ReactNode[] {
  return text.split(CITATION).map((part, index) => {
    const match = /^\[(\d+)\]$/.exec(part);
    const id = match ? Number(match[1]) : NaN;
    if (!match || !sourceIds.has(id))
      return <Fragment key={index}>{part}</Fragment>;
    return (
      <a
        key={index}
        className="citation-link"
        href={`#agent-source-${String(id)}`}
        onClick={(event) => {
          event.preventDefault();
          document
            .getElementById(`agent-source-${String(id)}`)
            ?.scrollIntoView({ behavior: "smooth", block: "center" });
        }}
      >
        {part}
      </a>
    );
  });
}

function citationList(ids: number[], sourceIds: Set<number>): ReactNode {
  return withCitations(ids.map((id) => `[${String(id)}]`).join(" "), sourceIds);
}

function PlanReview({
  plan,
  titles,
  onDecide,
}: {
  plan: AgentPlan;
  titles: string[];
  onDecide: (approved: boolean) => void;
}) {
  return (
    <section className="plan-review" aria-label="Plan to review">
      <h3>Review the plan</h3>
      <p>
        Task: {plan.task.replace("_", " ")}. Table columns:{" "}
        {plan.aspects.join(", ")}.
      </p>
      <ol>
        {plan.steps.map((step, index) => (
          <li key={index}>
            {step.question} <small>({papersLabel(step.papers, titles)})</small>
          </li>
        ))}
      </ol>
      <div className="query-actions">
        <button
          type="button"
          className="primary-button"
          onClick={() => onDecide(true)}
        >
          Approve plan
        </button>
        <button
          type="button"
          className="refresh-button"
          onClick={() => onDecide(false)}
        >
          Reject plan
        </button>
      </div>
    </section>
  );
}

function ResultView({ result }: { result: AgentResult }) {
  const sourceIds = new Set(result.sources.map((source) => source.source_id));
  const paragraphs = result.answer.split(/\n\n+/).filter(Boolean);
  const usage = result.usage;
  return (
    <section className="search-results" aria-label="Answer and sources">
      <h3>Answer to “{result.question}”</h3>
      {result.status === "rejected" ? (
        <p>The plan was rejected, so the agent did not run.</p>
      ) : (
        paragraphs.map((paragraph, index) => (
          <p className="generated-answer" key={index}>
            {withCitations(paragraph, sourceIds)}
          </p>
        ))
      )}
      {result.status === "partial" && (
        <p className="agent-note">
          Some claims could not be verified against the cited passages; they are
          left out of the answer and listed below.
          {result.stop_reason ? ` Stopped early: ${result.stop_reason}.` : ""}
        </p>
      )}
      {result.comparison && result.comparison.rows.length > 0 && (
        <div className="comparison-wrap">
          <table className="comparison-table">
            <caption>Comparison (verified findings only)</caption>
            <thead>
              <tr>
                <th scope="col">Paper</th>
                {result.comparison.columns.map((column) => (
                  <th scope="col" key={column}>
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.comparison.rows.map((row) => (
                <tr key={row.paper_id}>
                  <th scope="row">{row.paper_title}</th>
                  {row.cells.map((cell, index) => (
                    <td key={index}>
                      {cell.verified && cell.text ? (
                        <>
                          {cell.text} {citationList(cell.source_ids, sourceIds)}
                        </>
                      ) : (
                        <span className="muted-cell">No verified finding</span>
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {result.unverified.length > 0 && (
        <details className="unverified">
          <summary>Not verified ({result.unverified.length})</summary>
          <ul>
            {result.unverified.map((item, index) => (
              <li key={index}>{item}</li>
            ))}
          </ul>
        </details>
      )}
      <p className="agent-usage">
        {result.route === "agent" ? "Deep comparison" : "Quick answer"} ·{" "}
        {usage.latency_seconds.toFixed(0)} s · {usage.llm_calls} model calls
        {result.route === "agent"
          ? ` · ${String(usage.tool_calls)} tool calls · ${String(usage.judge_calls)} claim checks · ${String(usage.verify_rounds)} ${usage.verify_rounds === 1 ? "round" : "rounds"}`
          : ""}
      </p>
      <h3>Sources</h3>
      <ol className="source-list">
        {result.sources.map((source) => (
          <li
            key={source.source_id}
            id={`agent-source-${String(source.source_id)}`}
          >
            <div className="source-heading">
              <strong>
                [{source.source_id}] {source.paper_title}
              </strong>
              <span>
                Page {source.page_number}
                {source.origin === "page" ? " (page excerpt)" : ""}
              </span>
            </div>
            <blockquote>{source.excerpt}</blockquote>
          </li>
        ))}
      </ol>
    </section>
  );
}

export default function AgentRunView({
  state,
  onDecide,
  onStop,
}: {
  state: AgentRunState;
  onDecide: (approved: boolean) => void;
  onStop: () => void;
}) {
  const [seconds, setSeconds] = useState(0);
  const running = state.phase === "running";

  useEffect(() => {
    if (!running) return;
    const started = Date.now();
    const timer = setInterval(
      () => setSeconds(Math.round((Date.now() - started) / 1000)),
      1000,
    );
    return () => {
      clearInterval(timer);
      setSeconds(0);
    };
  }, [running]);

  if (!state.request) return null;
  return (
    <div className="agent-run">
      {state.lines.length > 0 && (
        <ol className="agent-progress" aria-label="Agent progress">
          {state.lines.map((line, index) => (
            <li key={index}>{line}</li>
          ))}
        </ol>
      )}
      {running && (
        <div className="query-actions">
          <p role="status">Working… {seconds} s</p>
          <button type="button" className="refresh-button" onClick={onStop}>
            Stop waiting
          </button>
        </div>
      )}
      {state.phase === "stopped" && (
        <p role="status">
          Stopped waiting. The run may still finish on the server.
        </p>
      )}
      {state.phase === "awaiting" && state.plan && (
        <PlanReview
          plan={state.plan.plan}
          titles={state.request.titles}
          onDecide={onDecide}
        />
      )}
      {state.error && (
        <p role="alert" className="inline-error">
          {state.error}
        </p>
      )}
      {state.result && <ResultView result={state.result} />}
    </div>
  );
}
