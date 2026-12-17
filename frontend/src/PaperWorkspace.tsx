import { useCallback, useEffect, useState } from "react";

import AgentRunView from "./AgentRun";
import { withCitations } from "./citations";
import { downloadMarkdown } from "./exportMarkdown";
import { AnswerFeedback, ClaimFeedback } from "./Feedback";
import {
  loadRecent,
  markUsed,
  RECENT_SHOWN,
  visiblePapers,
} from "./recentPapers";
import SourceViewer, { ViewPageButton } from "./SourceViewer";
import { tokensAndCost } from "./format";
import { useAgentRun } from "./useAgentRun";
import {
  getAgentConfig,
  getPaper,
  getPapers,
  answerQuestion,
  uploadPaper,
  type PaperSummary,
  type AgentConfig,
  type AgentMode,
  type AnswerResponse,
  type ViewableSource,
} from "./api";

interface Props {
  papers: PaperSummary[];
  onPapersChange: (papers: PaperSummary[]) => void;
  available: boolean;
  /** False in the public demo: the library is fixed and uploads are off. */
  libraryEditable?: boolean;
}

function message(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "The request failed. Please try again.";
}

export default function PaperWorkspace({
  papers,
  onPapersChange,
  available,
  libraryEditable = true,
}: Props) {
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [question, setQuestion] = useState("");
  const [uploading, setUploading] = useState(false);
  const [searching, setSearching] = useState(false);
  const [libraryError, setLibraryError] = useState("");
  const [searchError, setSearchError] = useState("");
  const [notice, setNotice] = useState("");
  const [result, setResult] = useState<AnswerResponse | null>(null);
  const [failures, setFailures] = useState<Record<string, string>>({});
  const [agentConfig, setAgentConfig] = useState<AgentConfig | null>(null);
  const [mode, setMode] = useState<AgentMode>("auto");
  const [reviewPlan, setReviewPlan] = useState(false);
  const [viewing, setViewing] = useState<ViewableSource | null>(null);
  const [recent, setRecent] = useState<string[]>(loadRecent);
  const [libraryQuery, setLibraryQuery] = useState("");
  const closeViewer = useCallback(() => setViewing(null), []);

  // The agent controls appear only when the backend has the agent switched on.
  useEffect(() => {
    if (!available) return;
    let current = true;
    void getAgentConfig().then((config) => {
      if (current) setAgentConfig(config);
    });
    return () => {
      current = false;
    };
  }, [available]);

  const agentSettled = useCallback(() => setSearching(false), []);
  const agent = useAgentRun(agentSettled);

  // Poll only while ingestion is active; cleanup prevents stale responses
  // from replacing a newer library after uploads or a workspace refresh.
  const pending = papers.some((paper) =>
    ["pending", "processing"].includes(paper.status),
  );
  useEffect(() => {
    if (!pending || !available) return;
    let current = true;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const updated = await getPapers();
        if (current) {
          setLibraryError("");
          onPapersChange(updated);
        }
      } catch (error) {
        if (current) {
          setLibraryError(
            `Could not refresh processing status: ${message(error)}`,
          );
          timer = setTimeout(() => void poll(), 3000);
        }
      }
    };
    timer = setTimeout(() => void poll(), 2000);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [papers, pending, available, onPapersChange]);

  const selected = selectedIds.filter((id) =>
    papers.some((paper) => paper.id === id && paper.status === "ready"),
  );
  const shown = visiblePapers(papers, selected, recent, libraryQuery);

  async function upload(file: File) {
    setUploading(true);
    setLibraryError("");
    setNotice("");
    try {
      const paper = await uploadPaper(file);
      setRecent((previous) => markUsed(previous, [paper.id]));
      const updated = await getPapers();
      onPapersChange(updated);
      setNotice(`${paper.title} uploaded. Select it once its status is ready.`);
    } catch (error) {
      setLibraryError(message(error));
    } finally {
      setUploading(false);
    }
  }

  async function showFailure(id: string) {
    try {
      const paper = await getPaper(id);
      setFailures((previous) => ({
        ...previous,
        [id]: paper.error_message ?? "Processing failed.",
      }));
    } catch (error) {
      setLibraryError(message(error));
    }
  }

  async function search() {
    if (searching || !available || !question.trim() || selected.length === 0)
      return;
    setSearching(true);
    setSearchError("");
    setResult(null);
    setViewing(null);
    setRecent((previous) => markUsed(previous, selected));
    agent.clear();
    if (agentConfig && mode !== "single_pass") {
      agent.start({
        question: question.trim(),
        paperIds: selected,
        titles: selected.map(
          (id) => papers.find((paper) => paper.id === id)?.title ?? id,
        ),
        mode,
        reviewPlan,
      });
      return;
    }
    try {
      setResult(await answerQuestion(question.trim(), selected));
    } catch (error) {
      setSearchError(message(error));
    } finally {
      setSearching(false);
    }
  }

  return (
    <div className="research-panels">
      <article className="panel library-panel" id="library">
        <div className="panel-heading">
          <div>
            <span className="section-number">01</span>
            <h2>Paper library</h2>
          </div>
          <span className="count-badge">{papers.length}</span>
        </div>
        {!libraryEditable && (
          <p className="demo-note">
            This demo has a fixed library of openly licensed arXiv papers. Run
            the app on your own machine to upload your own PDFs.
          </p>
        )}
        {libraryEditable && (
          <div className="upload-control">
            <label htmlFor="paper-upload">Upload a PDF</label>
            <input
              id="paper-upload"
              type="file"
              accept=".pdf,application/pdf"
              disabled={!available || uploading}
              onChange={(event) => {
                const file = event.currentTarget.files?.[0];
                event.currentTarget.value = "";
                if (file) void upload(file);
              }}
            />
            <p>Choose a text-based research paper with selectable text.</p>
          </div>
        )}
        {(uploading || notice) && (
          <p role="status">{uploading ? "Uploading PDF…" : notice}</p>
        )}
        {libraryError && (
          <p className="inline-error" role="alert">
            {libraryError}
          </p>
        )}
        {available && papers.length === 0 && (
          <div className="empty-state">
            <p>Your library is ready.</p>
            <span>
              {libraryEditable
                ? "Upload a PDF to start searching its pages."
                : "The demo papers are still being loaded."}
            </span>
          </div>
        )}
        {papers.length > 0 && (
          <>
            <p className="selection-hint">
              Select up to 20 ready papers to search. {selected.length}{" "}
              selected.
            </p>
            {papers.length > RECENT_SHOWN && (
              <div className="library-search">
                <label htmlFor="library-search">Find a paper</label>
                <input
                  id="library-search"
                  type="search"
                  value={libraryQuery}
                  placeholder="Words from the title"
                  onChange={(event) => setLibraryQuery(event.target.value)}
                />
                <p>
                  {libraryQuery.trim()
                    ? `${String(shown.length)} of ${String(papers.length)} papers match.`
                    : `Showing your ${String(shown.length)} most recently used of ${String(papers.length)} papers. Search to find the others.`}
                </p>
              </div>
            )}
            <ul className="paper-list">
              {shown.map((paper) => (
                <li key={paper.id} className="paper-row">
                  <label>
                    <input
                      type="checkbox"
                      checked={selected.includes(paper.id)}
                      disabled={
                        !available ||
                        searching ||
                        paper.status !== "ready" ||
                        (selected.length >= 20 && !selected.includes(paper.id))
                      }
                      onChange={(event) =>
                        setSelectedIds(
                          event.target.checked
                            ? [...selected, paper.id]
                            : selected.filter((id) => id !== paper.id),
                        )
                      }
                    />
                    <span>{paper.title}</span>
                  </label>
                  <small>{paper.status}</small>
                  {paper.status === "failed" && (
                    <div className="paper-failure">
                      <button
                        type="button"
                        className="refresh-button"
                        onClick={() => void showFailure(paper.id)}
                      >
                        Why did processing fail?
                      </button>
                      {failures[paper.id] && <p>{failures[paper.id]}</p>}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          </>
        )}
      </article>

      <article className="panel query-panel" id="query">
        <div className="panel-heading">
          <div>
            <span className="section-number">02</span>
            <h2>Ask your papers</h2>
          </div>
        </div>
        <p className="query-help" id="query-help">
          Ask a question for an answer with supporting passages and page
          references.
        </p>
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void search();
          }}
        >
          <label htmlFor="question">Your question</label>
          <textarea
            id="question"
            value={question}
            maxLength={2000}
            rows={4}
            aria-describedby="query-help selection-help"
            placeholder="What are the main findings?"
            disabled={searching}
            required
            onChange={(event) => setQuestion(event.target.value)}
          />
          {agentConfig && (
            <fieldset className="agent-options" disabled={searching}>
              <legend>Answer mode</legend>
              {(
                [
                  ["auto", "Auto", "The assistant decides"],
                  ["single_pass", "Quick answer", "One retrieval step"],
                  [
                    "agent",
                    "Deep comparison",
                    "Plans, searches each paper, verifies claims",
                  ],
                ] as const
              ).map(([value, label, hint]) => (
                <label key={value}>
                  <input
                    type="radio"
                    name="answer-mode"
                    value={value}
                    checked={mode === value}
                    onChange={() => setMode(value)}
                  />
                  <span>{label}</span> <small>{hint}</small>
                </label>
              ))}
              <label>
                <input
                  type="checkbox"
                  checked={reviewPlan}
                  disabled={mode === "single_pass"}
                  onChange={(event) => setReviewPlan(event.target.checked)}
                />
                <span>Review the plan before it runs</span>
              </label>
            </fieldset>
          )}
          <div className="query-actions">
            <button
              type="submit"
              className="primary-button"
              disabled={
                !available ||
                searching ||
                !question.trim() ||
                selected.length === 0
              }
            >
              {searching ? "Answering…" : "Get answer"}
            </button>
            <span id="selection-help">
              {selected.length === 0
                ? "Select a ready paper above to search."
                : `Using ${selected.length} selected ${selected.length === 1 ? "paper" : "papers"}.`}
            </span>
          </div>
        </form>
        {searching && !agent.state.request && (
          <p role="status">
            Reading relevant passages and preparing an answer…
          </p>
        )}
        {searchError && (
          <p role="alert" className="inline-error">
            {searchError}
          </p>
        )}
        <AgentRunView
          state={agent.state}
          onDecide={agent.decide}
          onStop={agent.stop}
          onViewSource={setViewing}
        />
        {result && (
          <section className="search-results" aria-label="Answer and sources">
            <h3>Answer to “{result.question}”</h3>
            {result.answer
              .split(/\n\n+/)
              .filter(Boolean)
              .map((paragraph, index) => (
                <div className="claim-row" key={index}>
                  <p className="generated-answer">
                    {withCitations(
                      paragraph,
                      new Set(result.sources.map((item) => item.source_id)),
                      (id) =>
                        setViewing(
                          result.sources.find(
                            (item) => item.source_id === id,
                          ) ?? null,
                        ),
                    )}
                  </p>
                  {!result.insufficient_evidence && (
                    <ClaimFeedback
                      requestId={result.request_id}
                      target={{ target: "statement", statement_index: index }}
                      label={paragraph}
                    />
                  )}
                </div>
              ))}
            {!result.insufficient_evidence && (
              <p>
                {result.support_check === "checked"
                  ? "Each statement was checked against its cited passages."
                  : "Check the cited excerpts below to verify the answer."}
              </p>
            )}
            {result.support_check === "unavailable" && (
              <p className="agent-note">
                The statements could not be checked against their passages this
                time, so they are shown unchecked.
              </p>
            )}
            {(result.unverified?.length ?? 0) > 0 && (
              <details className="unverified">
                <summary>Not verified ({result.unverified?.length})</summary>
                <ul>
                  {result.unverified?.map((item, index) => (
                    <li key={index}>{item}</li>
                  ))}
                </ul>
              </details>
            )}
            {result.usage && (
              <p className="agent-usage">
                Quick answer · {result.usage.latency_seconds.toFixed(0)} s
                {tokensAndCost(
                  result.usage.input_tokens + result.usage.output_tokens,
                  result.cost,
                )}
                {result.trace_url && (
                  <>
                    {" · "}
                    <a href={result.trace_url} target="_blank" rel="noreferrer">
                      Trace
                    </a>
                  </>
                )}
              </p>
            )}
            {!result.insufficient_evidence && (
              <button
                type="button"
                className="refresh-button export-button"
                onClick={() =>
                  downloadMarkdown({ ...result, kind: "Quick answer" })
                }
              >
                Save as Markdown
              </button>
            )}
            {!result.insufficient_evidence && (
              <AnswerFeedback requestId={result.request_id} />
            )}
            <h3>Retrieved sources</h3>
            <p role="status">
              {result.sources.length === 0
                ? "No matching passages found. Try another question or select different papers."
                : `${result.sources.length} retrieved ${result.sources.length === 1 ? "passage" : "passages"}.`}
            </p>
            <ol className="source-list">
              {result.sources.map((source) => (
                <li
                  key={source.source_id}
                  id={`source-${String(source.source_id)}`}
                >
                  <div className="source-heading">
                    <strong>
                      [{source.source_id}] {source.paper_title}
                    </strong>
                    <span>Page {source.page_number}</span>
                  </div>
                  <blockquote>{source.excerpt}</blockquote>
                  <ViewPageButton onClick={() => setViewing(source)} />
                </li>
              ))}
            </ol>
          </section>
        )}
      </article>
      {viewing && (
        <SourceViewer
          key={`${viewing.paper_id}:${String(viewing.page_number)}:${String(viewing.source_id)}`}
          source={viewing}
          onClose={closeViewer}
        />
      )}
    </div>
  );
}
