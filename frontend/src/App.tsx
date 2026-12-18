import { useCallback, useEffect, useState } from "react";

import {
  getAppConfig,
  getPapers,
  getReadiness,
  LOCAL_APP_CONFIG,
  type AppConfig,
  type PaperSummary,
  type ReadinessResponse,
} from "./api";

import PaperWorkspace from "./PaperWorkspace";

type LoadState = "loading" | "ready" | "error";

const serviceLabels: Record<string, string> = {
  database: "SQLite",
  qdrant: "Qdrant",
  ollama: "Ollama",
  models: "Model API",
};

function App() {
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const [loadState, setLoadState] = useState<LoadState>("loading");
  const [errorMessage, setErrorMessage] = useState("");
  const [config, setConfig] = useState<AppConfig>(LOCAL_APP_CONFIG);

  useEffect(() => {
    let isCurrent = true;
    void getAppConfig().then((result) => {
      if (isCurrent) setConfig(result);
    });
    return () => {
      isCurrent = false;
    };
  }, []);

  const loadWorkspace = useCallback(async () => {
    setLoadState("loading");
    setErrorMessage("");

    try {
      const [healthResult, papersResult] = await Promise.all([
        getReadiness(),
        getPapers(),
      ]);
      setReadiness(healthResult);
      setPapers(papersResult);
      setLoadState("ready");
    } catch (error) {
      setReadiness(null);
      setLoadState("error");
      setErrorMessage(
        error instanceof Error
          ? error.message
          : "The backend could not be reached.",
      );
    }
  }, []);

  useEffect(() => {
    let isCurrent = true;

    void Promise.all([getReadiness(), getPapers()])
      .then(([healthResult, papersResult]) => {
        if (!isCurrent) return;
        setReadiness(healthResult);
        setPapers(papersResult);
        setLoadState("ready");
      })
      .catch((error: unknown) => {
        if (!isCurrent) return;
        setReadiness(null);
        setLoadState("error");
        setErrorMessage(
          error instanceof Error
            ? error.message
            : "The backend could not be reached.",
        );
      });

    return () => {
      isCurrent = false;
    };
  }, []);

  const services = readiness ? Object.entries(readiness.services) : [];
  const systemReady = loadState === "ready" && readiness?.status === "ok";
  const hosted = config.model_provider === "openai";
  const demo = config.demo_mode;

  return (
    <main className="app-shell">
      <header className="topbar">
        <a
          className="brand"
          href="#top"
          aria-label="Research Paper Assistant home"
        >
          <span className="brand-mark" aria-hidden="true">
            R
          </span>
          <span>
            Research Paper
            <br />
            Assistant
          </span>
        </a>
        <span className="local-badge">
          <span className="local-dot" />{" "}
          {demo ? "Public demo" : "Local workspace"}
        </span>
      </header>

      <section className="hero" id="top">
        <div className="eyebrow">Citation-grounded research</div>
        <h1>
          <em>Ask your papers.</em> <span>Find the evidence.</span>
        </h1>
        <p>
          {demo
            ? "Ask questions about a library of openly licensed arXiv papers and get answers with source excerpts and references to the original pages."
            : "Upload research papers and get answers with source excerpts and references to the original pages."}
        </p>
        <div className="hero-actions">
          <a className="primary-button" href="#library">
            {demo ? "Browse the papers" : "Upload a paper"}
          </a>
          <a href="#query">Ask your papers</a>
        </div>
      </section>

      <section className="workspace-grid" aria-label="Workspace overview">
        <div className="workspace-main">
          {loadState === "loading" && (
            <p className="panel-message">Loading your workspace…</p>
          )}
          {loadState === "error" && (
            <div className="error-state" role="alert">
              <p>The backend is offline.</p>
              <span>{errorMessage}</span>
              <button type="button" onClick={() => void loadWorkspace()}>
                Try again
              </button>
            </div>
          )}
          <PaperWorkspace
            papers={papers}
            onPapersChange={setPapers}
            available={loadState === "ready"}
            libraryEditable={config.library_editable}
            arxivFinder={config.arxiv_finder ?? false}
            maxSelected={config.max_selected_papers ?? 20}
          />
        </div>

        <article className="panel status-panel">
          <div className="panel-heading">
            <div>
              <span className="section-number">03</span>
              <h2>System status</h2>
            </div>
            <button
              className="refresh-button"
              type="button"
              onClick={() => void loadWorkspace()}
              disabled={loadState === "loading"}
            >
              Refresh
            </button>
          </div>

          <div
            className={`overall-status ${systemReady ? "is-ready" : "is-waiting"}`}
          >
            <span className="status-light" />
            <div>
              <strong>
                {systemReady ? "All systems ready" : "Waiting for services"}
              </strong>
              <span>
                {systemReady
                  ? hosted
                    ? "The search and model services are available."
                    : "Your local AI stack is available."
                  : hosted
                    ? "Checking the application services."
                    : "Checking the local application stack."}
              </span>
            </div>
          </div>

          <ul className="service-list">
            {services.map(([name, service]) => (
              <li key={name}>
                <div>
                  <span className={`service-dot ${service.status}`} />
                  <span>{serviceLabels[name] ?? name}</span>
                </div>
                <small>
                  {service.status === "ok"
                    ? `${String(service.latency_ms)} ms`
                    : "Offline"}
                </small>
              </li>
            ))}
            {services.length === 0 &&
              ["SQLite", "Qdrant", hosted ? "Model API" : "Ollama"].map(
                (name) => (
                  <li key={name} className="service-placeholder">
                    <div>
                      <span className="service-dot" />
                      <span>{name}</span>
                    </div>
                    <small>—</small>
                  </li>
                ),
              )}
          </ul>
        </article>
      </section>

      <footer>
        {hosted ? (
          <>
            <span>
              Answers by {config.generation_model || "a hosted model"}
            </span>
            <span>
              Questions and excerpts are sent to a hosted model API. Do not
              enter personal information.
            </span>
          </>
        ) : (
          <>
            <span>Private by design</span>
            <span>Files and models stay on this machine</span>
          </>
        )}
      </footer>
    </main>
  );
}

export default App;
