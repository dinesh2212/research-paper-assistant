import { describe, expect, it } from "vitest";

import { highlightedPieces } from "./highlight";

const passage =
  "Faithfulness refers to the idea that the answer should be grounded in the given context.";

describe("highlightedPieces", () => {
  it("marks the pieces that carry the passage, not the rest of the page", () => {
    const pieces = [
      { str: "Answer Relevance refers to the idea that", hasEOL: true },
      {
        str: "First, Faithfulness refers to the idea that the an-",
        hasEOL: true,
      },
      { str: "swer should be grounded in the given context.", hasEOL: true },
      { str: "This is important to avoid hallucinations.", hasEOL: true },
    ];
    // The backend keeps the hyphen; the passage it returned reads "an- swer".
    const extracted = passage.replace("answer", "an- swer");
    expect([...highlightedPieces(pieces, extracted)]).toEqual([1, 2]);
  });

  it("copes with pieces that split words and columns read in another order", () => {
    const first =
      "Faithfulness refers to the idea that the answer should be grounded in the given context.";
    const second =
      "Answer relevance means the generated answer should address the actual question.";
    const pieces = [
      { str: "Answer relevance means the gen" },
      {
        str: "erated answer should address the actual question.",
        hasEOL: true,
      },
      { str: "Faith" },
      {
        str: "fulness refers to the idea that the answer should be",
        hasEOL: true,
      },
      { str: "grounded in the given context.", hasEOL: true },
      {
        str: "Unrelated closing remarks about something else entirely.",
        hasEOL: true,
      },
    ];
    expect(highlightedPieces(pieces, `${first} ${second}`)).toEqual(
      new Set([0, 1, 2, 3, 4]),
    );
  });

  it("finds nothing when the passage is not on the page", () => {
    const pieces = [
      { str: "Capacity decreased by ten percent.", hasEOL: true },
    ];
    expect(highlightedPieces(pieces, passage).size).toBe(0);
    expect(highlightedPieces(pieces, "").size).toBe(0);
  });

  it("matches very short passages", () => {
    const pieces = [
      { str: "Table 2", hasEOL: true },
      { str: "Results", hasEOL: true },
    ];
    expect([...highlightedPieces(pieces, "Table 2")]).toEqual([0]);
  });
});
