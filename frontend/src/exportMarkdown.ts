/**
 * Save an answer, with its citations and source passages, as a Markdown file.
 */

import type { ComparisonTable } from "./api";

export interface ExportableAnswer {
  question: string;
  answer: string;
  insufficient_evidence: boolean;
  sources: {
    source_id: number;
    paper_title: string;
    page_number: number;
    excerpt: string;
  }[];
  unverified?: string[];
  comparison?: ComparisonTable | null;
  /** e.g. "Quick answer" or "Agent answer (partial)". */
  kind: string;
}

function cell(text: string): string {
  return text
    .replace(/\|/g, "\\|")
    .replace(/\s*\n\s*/g, " ")
    .trim();
}

function quote(text: string): string {
  return text
    .trim()
    .split("\n")
    .map((line) => `> ${line}`.trimEnd())
    .join("\n");
}

export function answerToMarkdown(item: ExportableAnswer, saved: Date): string {
  const lines = [
    `# ${item.question.trim()}`,
    "",
    `${item.kind} from Research Paper Assistant, saved ${saved.toISOString().slice(0, 10)}.`,
    "Numbers in brackets refer to the sources at the end.",
    "",
    "## Answer",
    "",
    item.answer.trim(),
  ];
  const table = item.comparison;
  if (table && table.rows.length > 0) {
    lines.push(
      "",
      "## Comparison",
      "",
      `| Paper | ${table.columns.map(cell).join(" | ")} |`,
      `| --- | ${table.columns.map(() => "---").join(" | ")} |`,
      ...table.rows.map((row) => {
        const cells = row.cells.map((value) =>
          value.verified && value.text
            ? cell(
                `${value.text} ${value.source_ids.map((id) => `[${String(id)}]`).join(" ")}`,
              )
            : "not found",
        );
        return `| ${cell(row.paper_title)} | ${cells.join(" | ")} |`;
      }),
    );
  }
  if (item.unverified && item.unverified.length > 0) {
    lines.push(
      "",
      "## Not verified",
      "",
      "These statements were drafted but could not be verified against their cited passages.",
      "",
      ...item.unverified.map((text) => `- ${cell(text)}`),
    );
  }
  if (item.sources.length > 0) {
    lines.push("", "## Sources");
    for (const source of item.sources) {
      lines.push(
        "",
        `**[${String(source.source_id)}] ${source.paper_title}**, page ${String(source.page_number)}`,
        "",
        quote(source.excerpt),
      );
    }
  }
  return lines.join("\n") + "\n";
}

export function markdownFileName(question: string, saved: Date): string {
  const words = question
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[^a-z0-9]+/g, " ")
    .trim()
    .split(" ")
    .filter(Boolean)
    .slice(0, 8)
    .join("-");
  return `${words || "answer"}-${saved.toISOString().slice(0, 10)}.md`;
}

export function downloadMarkdown(item: ExportableAnswer): void {
  const saved = new Date();
  const blob = new Blob([answerToMarkdown(item, saved)], {
    type: "text/markdown;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = markdownFileName(item.question, saved);
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}
