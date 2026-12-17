import { Fragment, type ReactNode } from "react";

const CITATION = /(\[\d+\])/;

/**
 * Turn [n] markers that name a known source into links. Clicking one calls
 * ``onSelect``; the link target is the source in the list below, for no-script use.
 */
export function withCitations(
  text: string,
  sourceIds: Set<number>,
  onSelect: (id: number) => void,
  anchorPrefix = "source",
): ReactNode[] {
  return text.split(CITATION).map((part, index) => {
    const match = /^\[(\d+)\]$/.exec(part);
    const id = match ? Number(match[1]) : NaN;
    if (!match || !sourceIds.has(id))
      return <Fragment key={index}>{part}</Fragment>;
    return (
      <a
        key={index}
        className="citation-link"
        href={`#${anchorPrefix}-${String(id)}`}
        title={`Show source ${String(id)} on its page`}
        onClick={(event) => {
          event.preventDefault();
          onSelect(id);
        }}
      >
        {part}
      </a>
    );
  });
}
