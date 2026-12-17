import { afterEach, describe, expect, it, vi } from "vitest";

import {
  answerToMarkdown,
  downloadMarkdown,
  markdownFileName,
} from "./exportMarkdown";

const saved = new Date("2026-12-15T10:00:00Z");
const answer = {
  question: "What changed in the cells?",
  answer: "Capacity fell by 10%. [1]\n\nThe cells were tested at 25 °C. [2]",
  insufficient_evidence: false,
  kind: "Quick answer",
  unverified: ["The cells lasted 2,000 cycles."],
  sources: [
    {
      source_id: 1,
      paper_title: "Battery study",
      page_number: 3,
      excerpt: "Capacity decreased\nby ten percent.",
    },
    {
      source_id: 2,
      paper_title: "Battery study",
      page_number: 4,
      excerpt: "All tests ran at 25 °C.",
    },
  ],
};

afterEach(() => vi.restoreAllMocks());

describe("answerToMarkdown", () => {
  it("writes the question, answer, unverified statements and quoted sources", () => {
    const text = answerToMarkdown(answer, saved);
    expect(text).toContain("# What changed in the cells?\n");
    expect(text).toContain(
      "Quick answer from Research Paper Assistant, saved 2026-12-15.",
    );
    expect(text).toContain(
      "## Answer\n\nCapacity fell by 10%. [1]\n\nThe cells",
    );
    expect(text).toContain("## Not verified");
    expect(text).toContain("- The cells lasted 2,000 cycles.");
    expect(text).toContain(
      "**[1] Battery study**, page 3\n\n> Capacity decreased\n> by ten percent.",
    );
  });

  it("adds a comparison table and escapes table text", () => {
    const text = answerToMarkdown(
      {
        ...answer,
        unverified: [],
        kind: "Agent answer",
        comparison: {
          columns: ["Method", "Result"],
          rows: [
            {
              paper_id: "a",
              paper_title: "Paper A",
              cells: [
                { text: "Dense | sparse", source_ids: [1], verified: true },
                { text: null, source_ids: [], verified: false },
              ],
            },
          ],
        },
      },
      saved,
    );
    expect(text).toContain("| Paper | Method | Result |");
    expect(text).toContain("| Paper A | Dense \\| sparse [1] | not found |");
    expect(text).not.toContain("## Not verified");
  });
});

describe("downloads", () => {
  it("names the file after the question and date", () => {
    expect(markdownFileName("What changed in the cells?", saved)).toBe(
      "what-changed-in-the-cells-2026-12-15.md",
    );
    expect(markdownFileName("???", saved)).toBe("answer-2026-12-15.md");
  });

  it("saves the Markdown through a temporary link", () => {
    const create = vi.fn(() => "blob:answer");
    URL.createObjectURL = create;
    URL.revokeObjectURL = vi.fn();
    const click = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {});
    downloadMarkdown(answer);
    expect(click).toHaveBeenCalledOnce();
    expect(create).toHaveBeenCalledOnce();
    expect(document.querySelector("a[download]")).toBeNull();
  });
});
