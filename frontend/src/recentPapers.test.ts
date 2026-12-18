import { afterEach, describe, expect, it } from "vitest";

import type { PaperSummary } from "./api";
import { loadRecent, markUsed, visiblePapers } from "./recentPapers";

const papers: PaperSummary[] = Array.from({ length: 14 }, (_, index) => ({
  id: `p${String(index)}`,
  title:
    index === 13
      ? "Ragas: automated evaluation of RAG"
      : `Paper ${String(index)}`,
  status: "ready",
}));
const ids = (list: PaperSummary[]) => list.map((paper) => paper.id);

afterEach(() => localStorage.clear());

describe("visiblePapers", () => {
  it("shows ticked papers, then recently used, topped up with the newest uploads", () => {
    const shown = visiblePapers(papers, ["p12"], ["p9", "p3"], "");
    expect(ids(shown)).toEqual([
      "p12",
      "p9",
      "p3",
      "p0",
      "p1",
      "p2",
      "p4",
      "p5",
      "p6",
      "p7",
    ]);
  });

  it("never hides a ticked paper, even past ten", () => {
    const ticked = ids(papers).slice(0, 12);
    expect(visiblePapers(papers, ticked, [], "")).toHaveLength(12);
  });

  it("searches every paper by title words, in any order and case", () => {
    expect(ids(visiblePapers(papers, [], [], "rag RAGAS"))).toEqual(["p13"]);
    expect(visiblePapers(papers, [], [], "nothing like this")).toEqual([]);
  });

  it("ignores remembered papers that were deleted", () => {
    expect(
      ids(visiblePapers(papers.slice(0, 2), [], ["gone", "p1"], "")),
    ).toEqual(["p1", "p0"]);
  });
});

describe("recently used", () => {
  it("moves used papers to the front and remembers them in the browser", () => {
    const first = markUsed([], ["a", "b"]);
    const second = markUsed(first, ["c", "a"]);
    expect(second).toEqual(["c", "a", "b"]);
    expect(loadRecent()).toEqual(["c", "a", "b"]);
  });

  it("starts empty when nothing or nonsense is stored", () => {
    expect(loadRecent()).toEqual([]);
    localStorage.setItem("rpa.recentPapers", "{not json");
    expect(loadRecent()).toEqual([]);
  });
});
