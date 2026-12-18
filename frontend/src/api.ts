export type ServiceState = "ok" | "error";
export type ReadinessState = "ok" | "degraded";

export interface ComponentHealth {
  status: ServiceState;
  latency_ms: number;
  detail: string;
}

export interface ReadinessResponse {
  status: ReadinessState;
  services: Record<string, ComponentHealth>;
}

export interface PaperSummary {
  id: string;
  title: string;
  status: "pending" | "processing" | "ready" | "failed";
}

export interface PaperDetail extends PaperSummary {
  error_message: string | null;
}

export interface RetrievalResponse {
  question: string;
  paper_ids: string[];
  candidate_count: number;
  sources: {
    source_id: number;
    paper_id: string;
    paper_title: string;
    page_number: number;
    chunk_id: string;
    excerpt: string;
    score: number;
  }[];
}

// --- Observability (Upgrade G): request ids, cost and feedback ---

export interface CostSummary {
  actual_usd: number;
  estimated_usd: number | null;
  estimate_label: string | null;
}

/** Fields the API adds to every answer so feedback can refer to it. */
export interface RequestInfo {
  request_id?: string | null;
  trace_id?: string | null;
  trace_url?: string | null;
  cost?: CostSummary | null;
}

export interface AnswerResponse extends RetrievalResponse, RequestInfo {
  answer: string;
  insufficient_evidence: boolean;
  /** Upgrade I: whether each statement was checked against its cited passages. */
  support_check?: "off" | "checked" | "unavailable";
  /** Statements the support check dropped. */
  unverified?: string[];
  usage?: {
    llm_calls: number;
    input_tokens: number;
    output_tokens: number;
    retrieval_seconds: number;
    generation_seconds: number;
    latency_seconds: number;
  };
}

export type FeedbackTarget =
  | { target: "answer" }
  | { target: "statement"; statement_index: number }
  | { target: "cell"; paper_id: string; column: string };

export type FeedbackRequest = FeedbackTarget & {
  request_id: string;
  rating: "up" | "down";
  comment?: string | null;
};

export interface FeedbackResponse {
  id: string;
  request_id: string;
  target: "answer" | "statement" | "cell";
  rating: "up" | "down";
  comment: string | null;
  claim_text: string;
  sent_to_langfuse: boolean;
}

export function sendFeedback(
  feedback: FeedbackRequest,
): Promise<FeedbackResponse> {
  return requestJson<FeedbackResponse>("/api/v1/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(feedback),
  });
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { Accept: "application/json", ...init?.headers },
  });

  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null);
    if (
      body &&
      typeof body === "object" &&
      "detail" in body &&
      typeof body.detail === "string"
    ) {
      throw new Error(body.detail);
    }
    throw new Error(`Request failed with status ${String(response.status)}`);
  }

  return (await response.json()) as T;
}

// --- Deployment (Upgrade H): local workspace or the public demo ---

export interface AppConfig {
  demo_mode: boolean;
  library_editable: boolean;
  model_provider: "ollama" | "openai";
  generation_model: string;
  /** Change request 2: the arXiv paper finder is on, and how many papers one load may add. */
  arxiv_finder?: boolean;
  arxiv_max_per_load?: number;
  /** Papers one question may use: 20, or fewer on the public demo. */
  max_selected_papers?: number;
}

export const LOCAL_APP_CONFIG: AppConfig = {
  demo_mode: false,
  library_editable: true,
  model_provider: "ollama",
  generation_model: "",
  arxiv_finder: false,
  arxiv_max_per_load: 0,
  max_selected_papers: 20,
};

/** Falls back to the local workspace when the backend predates /config. */
export async function getAppConfig(): Promise<AppConfig> {
  try {
    const response = await fetch("/api/v1/config", {
      headers: { Accept: "application/json" },
    });
    if (!response.ok) return LOCAL_APP_CONFIG;
    const body = (await response.json()) as Partial<AppConfig> | null;
    return typeof body?.demo_mode === "boolean"
      ? { ...LOCAL_APP_CONFIG, ...body }
      : LOCAL_APP_CONFIG;
  } catch {
    return LOCAL_APP_CONFIG;
  }
}

export function getReadiness(): Promise<ReadinessResponse> {
  return requestJson<ReadinessResponse>("/api/v1/health/ready");
}

export function getPapers(): Promise<PaperSummary[]> {
  return requestJson<PaperSummary[]>("/api/v1/papers");
}

export function uploadPaper(file: File): Promise<PaperDetail> {
  const body = new FormData();
  body.append("file", file);
  return requestJson<PaperDetail>("/api/v1/papers", { method: "POST", body });
}

export function getPaper(id: string): Promise<PaperDetail> {
  return requestJson<PaperDetail>(`/api/v1/papers/${encodeURIComponent(id)}`);
}

/** The stored PDF of a ready paper, for the source viewer and "open full PDF". */
export function paperFileUrl(id: string): string {
  return `/api/v1/papers/${encodeURIComponent(id)}/file`;
}

/** What the source viewer needs from a quick-answer or agent source. */
export interface ViewableSource {
  source_id: number;
  paper_id: string;
  paper_title: string;
  page_number: number;
  excerpt: string;
}

export function answerQuestion(
  question: string,
  paperIds: string[],
): Promise<AnswerResponse> {
  return requestJson<AnswerResponse>("/api/v1/answers", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, paper_ids: paperIds, limit: 8 }),
  });
}

// --- Agent (Upgrade E): available only when the backend sets AGENT_ENABLED=true ---

export type AgentMode = "auto" | "single_pass" | "agent";

export interface AgentConfig {
  enabled: boolean;
  provider: string | null;
  model: string | null;
  max_verify_rounds: number;
  timeout_seconds: number;
}

export interface AgentPlan {
  task: "comparison" | "literature_review" | "multi_part";
  aspects: string[];
  steps: { question: string; papers: string[]; aspect: string }[];
}

export interface AgentSource {
  source_id: number;
  paper_id: string;
  paper_title: string;
  page_number: number;
  chunk_id: string | null;
  excerpt: string;
  score: number | null;
  section: string | null;
  origin: "search" | "page";
}

export interface ComparisonTable {
  columns: string[];
  rows: {
    paper_id: string;
    paper_title: string;
    cells: { text: string | null; source_ids: number[]; verified: boolean }[];
  }[];
}

export interface AgentResult extends RequestInfo {
  run_id: string | null;
  route: "single_pass" | "agent";
  route_reason: string;
  status:
    | "completed"
    | "partial"
    | "insufficient_evidence"
    | "awaiting_approval"
    | "rejected";
  question: string;
  paper_ids: string[];
  answer: string;
  insufficient_evidence: boolean;
  sources: AgentSource[];
  plan: AgentPlan | null;
  comparison: ComparisonTable | null;
  unverified: string[];
  stop_reason: string | null;
  verified_round: number | null;
  usage: {
    steps: number;
    llm_calls: number;
    tool_calls: number;
    invalid_tool_calls: number;
    judge_calls: number;
    verify_rounds: number;
    latency_seconds: number;
    input_tokens?: number;
    output_tokens?: number;
    judge_input_tokens?: number;
    judge_output_tokens?: number;
  };
}

export type AgentEvent =
  | {
      type: "route";
      data: { route: string; reason: string; run_id: string | null };
    }
  | { type: "plan"; data: AgentPlan & { round: number } }
  | { type: "awaiting_approval"; data: { run_id: string; plan: AgentPlan } }
  | {
      type: "tool_call";
      data: { name: string; args: Record<string, unknown>; valid: boolean };
    }
  | {
      type: "tool_result";
      data: {
        name: string;
        valid?: boolean;
        evidence: number[];
        fallback?: boolean;
        paper?: string;
        error?: string | null;
      };
    }
  | { type: "findings"; data: { findings: Record<string, unknown[]> } }
  | {
      type: "synthesis";
      data: { insufficient_evidence: boolean; statements: unknown[] };
    }
  | {
      type: "verification";
      data: {
        round: number;
        claims: number;
        supported: number;
        replan: boolean;
      };
    }
  | { type: "final"; data: AgentResult }
  | { type: "error"; data: { detail: string } };

/** Returns null when the agent is switched off (the route is not mounted). */
export async function getAgentConfig(): Promise<AgentConfig | null> {
  try {
    const response = await fetch("/api/v1/agent/config", {
      headers: { Accept: "application/json" },
    });
    if (!response.ok) return null;
    return (await response.json()) as AgentConfig;
  } catch {
    return null;
  }
}

/** Read a server-sent event stream, calling ``onEvent`` for each event. */
async function readEvents(
  path: string,
  body: unknown,
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) {
    const detail: unknown = await response.json().catch(() => null);
    throw new Error(
      detail &&
        typeof detail === "object" &&
        "detail" in detail &&
        typeof detail.detail === "string"
        ? detail.detail
        : `Request failed with status ${String(response.status)}`,
    );
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let terminal = false;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end = buffer.indexOf("\n\n");
    while (end >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let type = "";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) type = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (type && data) {
        const payload: unknown = JSON.parse(data);
        onEvent({ type, data: payload } as AgentEvent);
        terminal ||= type === "final" || type === "error";
      }
      end = buffer.indexOf("\n\n");
    }
  }
  if (!terminal) {
    throw new Error(
      "The progress stream ended before a result arrived. Check the run status.",
    );
  }
}

export function streamAgentAnswer(
  request: {
    question: string;
    paper_ids: string[];
    mode: AgentMode;
    require_plan_approval: boolean;
  },
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  return readEvents(
    "/api/v1/agent/answers/stream",
    { ...request, limit: 8 },
    onEvent,
    signal,
  );
}

export function streamPlanDecision(
  runId: string,
  approved: boolean,
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  return readEvents(
    `/api/v1/agent/runs/${encodeURIComponent(runId)}/resume/stream`,
    { approved },
    onEvent,
    signal,
  );
}

// arXiv paper finder (change request 2)

export interface FinderPaper {
  arxiv_id: string;
  title: string;
  authors: string[];
  year: string;
  category: string;
  summary: string;
  score: number;
  weak: boolean;
  url: string;
}

export interface FinderResponse {
  terms: { phrase: string; synonyms: string[] }[];
  rounds: { terms: string[]; results: number; new: number }[];
  papers: FinderPaper[];
  in_library: {
    arxiv_id: string;
    title: string;
    paper_id: string;
    score: number;
  }[];
  close_matches: number;
  note: string;
  open_licence_only: boolean;
  max_per_load: number;
}

export interface LicenceInfo {
  arxiv_id: string;
  licence: string;
  redistributable: boolean;
}

export interface LoadResult {
  arxiv_id: string;
  status: "loaded" | "exists" | "skipped" | "failed";
  detail: string;
  paper_id: string | null;
  licence: string;
}

export function findOnArxiv(text: string): Promise<FinderResponse> {
  return requestJson<FinderResponse>("/api/v1/arxiv/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: text }),
  });
}

export function getArxivLicence(arxivId: string): Promise<LicenceInfo> {
  return requestJson<LicenceInfo>(`/api/v1/arxiv/licence/${arxivId}`);
}

export async function loadFromArxiv(arxivIds: string[]): Promise<LoadResult[]> {
  const body = await requestJson<{ results: LoadResult[] }>(
    "/api/v1/arxiv/load",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ arxiv_ids: arxivIds }),
    },
  );
  return body.results;
}
