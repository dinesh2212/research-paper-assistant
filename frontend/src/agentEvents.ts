import type { AgentEvent } from "./api";

const MODE_LABEL: Record<string, string> = {
  agent: "deep comparison",
  single_pass: "quick answer",
};

export function paperName(key: unknown, titles: string[]): string {
  if (typeof key !== "string") return "a paper";
  const index = Number(key.replace(/^p/i, "")) - 1;
  return titles[index] ?? key;
}

export function papersLabel(keys: unknown, titles: string[]): string {
  if (!Array.isArray(keys) || keys.length === 0) return "all selected papers";
  return keys.map((key) => paperName(key, titles)).join(", ");
}

/** One human-readable progress line per event, or null to skip it. */
export function describeEvent(
  event: AgentEvent,
  titles: string[],
): string | null {
  switch (event.type) {
    case "route":
      return `Routed to ${MODE_LABEL[event.data.route] ?? event.data.route}: ${event.data.reason}`;
    case "plan":
      return event.data.round > 1
        ? `Round ${String(event.data.round)}: re-planned to find support for unverified claims (${String(event.data.steps.length)} steps)`
        : `Planned ${String(event.data.steps.length)} steps; table columns: ${event.data.aspects.join(", ")}`;
    case "tool_call": {
      const args = event.data.args;
      const suffix = event.data.valid
        ? ""
        : " (invalid call, sent back to the model)";
      if (event.data.name === "search_papers")
        return `Searched ${papersLabel(args.papers, titles)} for “${String(args.query)}”${suffix}`;
      if (event.data.name === "get_page")
        return `Read page ${String(args.page)} of ${paperName(args.paper, titles)}${suffix}`;
      if (event.data.name === "get_metadata")
        return `Read the details of ${paperName(args.paper, titles)}${suffix}`;
      if (event.data.name === "list_papers")
        return `Listed the selected papers${suffix}`;
      return `Called ${event.data.name}${suffix}`;
    }
    case "tool_result":
      if (event.data.fallback)
        return `Searched ${paperName(event.data.paper, titles)} directly: ${String(event.data.evidence.length)} passages`;
      if (event.data.error) return `Tool error: ${event.data.error}`;
      // Only searches and page reads return passages worth reporting.
      if (event.data.name !== "search_papers" && event.data.name !== "get_page")
        return null;
      return `Found ${String(event.data.evidence.length)} ${event.data.evidence.length === 1 ? "passage" : "passages"}`;
    case "findings":
      return `Extracted findings for ${String(Object.keys(event.data.findings).length)} papers`;
    case "synthesis":
      return event.data.insufficient_evidence
        ? "Draft answer: the model judged the evidence insufficient; checking findings"
        : `Wrote ${String(event.data.statements.length)} statements`;
    case "verification":
      return `Checked claims (round ${String(event.data.round)}): ${String(event.data.supported)} of ${String(event.data.claims)} verified${event.data.replan ? ", searching again for the rest" : ""}`;
    default:
      return null;
  }
}
