/**
 * Find which text pieces of a PDF page belong to a cited passage.
 *
 * The passage comes from the backend's own extraction, which may order a two-column
 * page differently from the PDF's text pieces. Matching runs of three words in any
 * order copes with that, and with pieces that split a word or a line.
 */

export interface TextPiece {
  str: string;
  hasEOL?: boolean;
}

const WORD = /[\p{L}\p{N}]+/gu;
const RUN = 3;
// Shared stock phrases ("refers to the idea that") are shorter than this.
const STRETCH = 8;

function words(text: string): string[] {
  return (text.normalize("NFKC").toLowerCase().match(WORD) ?? []) as string[];
}

/** Indexes of the pieces mostly covered by the passage's three-word runs. */
export function highlightedPieces(
  pieces: TextPiece[],
  passage: string,
): Set<number> {
  const target = words(passage);
  const run = Math.min(RUN, target.length);
  const found = new Set<number>();
  if (run === 0) return found;
  const runs = new Set<string>();
  for (let i = 0; i + run <= target.length; i += 1)
    runs.add(target.slice(i, i + run).join(" "));

  // Join the pieces as the page reads, remembering which piece owns each character.
  let page = "";
  const owner: number[] = [];
  pieces.forEach((piece, index) => {
    const text = piece.str.normalize("NFKC").toLowerCase();
    page += text;
    for (let c = 0; c < text.length; c += 1) owner.push(index);
    if (piece.hasEOL) {
      page += " ";
      owner.push(-1);
    }
  });

  const spans = [...page.matchAll(WORD)].map((match) => ({
    word: match[0],
    start: match.index,
    end: match.index + match[0].length,
  }));
  const matched = new Array<boolean>(spans.length).fill(false);
  for (let i = 0; i + run <= spans.length; i += 1) {
    const key = spans
      .slice(i, i + run)
      .map((span) => span.word)
      .join(" ");
    if (runs.has(key)) matched.fill(true, i, i + run);
  }
  // Keep only long stretches of matched words, so a phrase the passage shares with
  // another part of the page does not light that part up.
  const stretch = Math.min(STRETCH, target.length);
  const covered = new Array<boolean>(page.length).fill(false);
  for (let i = 0; i < spans.length;) {
    if (!matched[i]) {
      i += 1;
      continue;
    }
    let j = i;
    while (j < spans.length && matched[j]) j += 1;
    if (j - i >= stretch)
      for (const span of spans.slice(i, j))
        covered.fill(true, span.start, span.end);
    i = j;
  }

  // A piece is highlighted when most of its letters and digits are covered.
  const letters = new Map<number, [number, number]>();
  for (let c = 0; c < page.length; c += 1) {
    const index = owner[c] ?? -1;
    if (index < 0 || !/[\p{L}\p{N}]/u.test(page.charAt(c))) continue;
    const [hit, total] = letters.get(index) ?? [0, 0];
    letters.set(index, [hit + (covered[c] ? 1 : 0), total + 1]);
  }
  for (const [index, [hit, total]] of letters)
    if (hit * 2 >= total && hit > 0) found.add(index);
  return found;
}
