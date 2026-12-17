import { useEffect, useState } from "react";

import {
  getArxivLicence,
  type FinderPaper,
  type FinderResponse,
  type LicenceInfo,
} from "./api";
import { authors, FIRST_SHOWN, licenceLabel } from "./arxivFormat";

interface Props {
  result: FinderResponse;
  busy: boolean;
  /** Papers already ticked in the library, which count towards the limit. */
  selectedCount: number;
  /** Papers one question may use. */
  maxSelected: number;
  onLoad: (arxivIds: string[], libraryIds: string[]) => void;
  onClose: () => void;
}

/** The arXiv papers a search found: tick the ones to add to the library. */
export default function ArxivFinder({
  result,
  busy,
  selectedCount,
  maxSelected,
  onLoad,
  onClose,
}: Props) {
  const [chosen, setChosen] = useState<string[]>([]);
  const [fromLibrary, setFromLibrary] = useState<string[]>([]);
  const [showAll, setShowAll] = useState(false);
  const [licences, setLicences] = useState<Record<string, LicenceInfo | null>>(
    {},
  );
  const shown = showAll ? result.papers : result.papers.slice(0, FIRST_SHOWN);
  const room = Math.min(
    result.max_per_load,
    maxSelected - selectedCount - fromLibrary.length,
  );

  // Licences are read from each paper's arXiv page, one at a time (arXiv asks for a
  // 3 s gap), so they fill in while the list is read.
  const missing = shown
    .map((paper) => paper.arxiv_id)
    .filter((id) => !(id in licences));
  const next = missing[0];
  useEffect(() => {
    if (next === undefined) return;
    let current = true;
    getArxivLicence(next)
      .then((info) => {
        if (current) setLicences((known) => ({ ...known, [next]: info }));
      })
      .catch(() => {
        if (current) setLicences((known) => ({ ...known, [next]: null }));
      });
    return () => {
      current = false;
    };
  }, [next]);

  const blocked = (paper: FinderPaper) => {
    const info = licences[paper.arxiv_id];
    return (
      result.open_licence_only && info !== undefined && !info?.redistributable
    );
  };

  const toggle = (id: string, on: boolean) =>
    setChosen((list) =>
      on ? [...list, id] : list.filter((item) => item !== id),
    );

  const rounds = result.rounds.length;
  const used = result.rounds[rounds - 1]?.terms ?? [];
  return (
    <section className="arxiv-finder" aria-label="Papers found on arXiv">
      <h3>Papers found on arXiv</h3>
      <p className="finder-terms">
        Searched for {used.map((term) => `“${term}”`).join(" + ")}
        {rounds > 1
          ? ` (${String(rounds)} searches, dropping the least important term each time)`
          : ""}
        . {result.close_matches} close{" "}
        {result.close_matches === 1 ? "match" : "matches"}.
      </p>
      {result.note && <p className="agent-note">{result.note}</p>}
      {result.open_licence_only && (
        <p className="finder-hint">
          This public demo loads only papers whose licence allows sharing, at
          most {result.max_per_load} at a time.
        </p>
      )}

      {result.in_library.length > 0 && (
        <div className="finder-library">
          <h4>Already in your library</h4>
          <ul>
            {result.in_library.map((item) => (
              <li key={item.arxiv_id}>
                <label>
                  <input
                    type="checkbox"
                    checked={fromLibrary.includes(item.paper_id)}
                    disabled={
                      busy ||
                      (!fromLibrary.includes(item.paper_id) &&
                        selectedCount + chosen.length + fromLibrary.length >=
                          maxSelected)
                    }
                    onChange={(event) =>
                      setFromLibrary((list) =>
                        event.target.checked
                          ? [...list, item.paper_id]
                          : list.filter((id) => id !== item.paper_id),
                      )
                    }
                  />
                  <span>{item.title}</span>
                </label>
              </li>
            ))}
          </ul>
        </div>
      )}

      {result.papers.length > 0 && (
        <ol className="finder-papers">
          {shown.map((paper) => {
            const info = licences[paper.arxiv_id];
            const isChosen = chosen.includes(paper.arxiv_id);
            return (
              <li key={paper.arxiv_id} className="finder-paper">
                <input
                  type="checkbox"
                  aria-label={paper.title}
                  checked={isChosen}
                  disabled={
                    busy ||
                    blocked(paper) ||
                    (!isChosen && chosen.length >= room)
                  }
                  onChange={(event) =>
                    toggle(paper.arxiv_id, event.target.checked)
                  }
                />
                <div>
                  <a href={paper.url} target="_blank" rel="noreferrer">
                    {paper.title}
                  </a>
                  <p className="finder-meta">
                    {authors(paper.authors)} · {paper.year} · {paper.category}
                    {" · "}
                    <strong>{Math.round(paper.score * 100)}% match</strong>
                    {paper.weak && (
                      <span className="weak-match">weak match</span>
                    )}
                  </p>
                  <p className="finder-summary">{paper.summary}</p>
                  <p className="finder-licence">
                    {info === undefined
                      ? "Licence: checking…"
                      : info === null
                        ? "Licence: could not be checked"
                        : `Licence: ${licenceLabel(info.licence)}${
                            blocked(paper)
                              ? " (cannot be loaded on the demo)"
                              : ""
                          }`}
                  </p>
                </div>
              </li>
            );
          })}
        </ol>
      )}
      {!showAll && result.papers.length > FIRST_SHOWN && (
        <button
          type="button"
          className="refresh-button"
          onClick={() => setShowAll(true)}
        >
          Show {result.papers.length - FIRST_SHOWN} more
        </button>
      )}

      <div className="query-actions">
        <button
          type="button"
          className="primary-button"
          disabled={busy || chosen.length + fromLibrary.length === 0}
          onClick={() => onLoad(chosen, fromLibrary)}
        >
          {chosen.length > 0
            ? `Load ${String(chosen.length)} ${chosen.length === 1 ? "paper" : "papers"}`
            : "Select these papers"}
        </button>
        <button
          type="button"
          className="refresh-button"
          disabled={busy}
          onClick={onClose}
        >
          Close the list
        </button>
        <span>
          {room > 0
            ? `${String(chosen.length)} of up to ${String(room)} chosen.`
            : `You already have ${String(maxSelected)} papers ticked. Untick some in the library to add others.`}
        </span>
      </div>
    </section>
  );
}
