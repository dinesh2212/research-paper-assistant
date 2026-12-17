/**
 * Keep the library list short: the papers ticked most recently, plus any ticked now.
 *
 * "Recently used" is remembered in this browser only, newest first. A paper counts as
 * used when it is ticked for a question or uploaded. Every other paper is one search away.
 */

import type { PaperSummary as Paper } from "./api";

const KEY = "rpa.recentPapers";
const REMEMBERED = 50;
export const RECENT_SHOWN = 10;

export function loadRecent(): string[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(value)
      ? value.filter((item): item is string => typeof item === "string")
      : [];
  } catch {
    return [];
  }
}

/** Move ``ids`` to the front of the remembered list and save it. */
export function markUsed(recent: string[], ids: string[]): string[] {
  const next = [...ids, ...recent.filter((id) => !ids.includes(id))].slice(
    0,
    REMEMBERED,
  );
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // Private browsing or a full store: the list still works for this visit.
  }
  return next;
}

function words(text: string): string[] {
  return text.toLowerCase().split(/\s+/).filter(Boolean);
}

/**
 * The papers to list. With a search, every paper whose title has all the search words.
 * Without one: ticked papers first, then the most recently used, topped up with the
 * newest uploads, up to ``RECENT_SHOWN`` (more only when more are ticked).
 */
export function visiblePapers(
  papers: Paper[],
  selected: string[],
  recent: string[],
  query: string,
): Paper[] {
  const terms = words(query);
  if (terms.length > 0)
    return papers.filter((paper) => {
      const title = paper.title.toLowerCase();
      return terms.every((term) => title.includes(term));
    });

  const byId = new Map(papers.map((paper) => [paper.id, paper]));
  const order = [
    ...selected,
    ...recent,
    // The server lists papers newest first.
    ...papers.map((paper) => paper.id),
  ];
  const shown: Paper[] = [];
  const seen = new Set<string>();
  for (const id of order) {
    const paper = byId.get(id);
    if (!paper || seen.has(id)) continue;
    if (shown.length >= Math.max(RECENT_SHOWN, selected.length)) break;
    seen.add(id);
    shown.push(paper);
  }
  return shown;
}
