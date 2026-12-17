import { useEffect, useRef, useState } from "react";

import { paperFileUrl, type ViewableSource } from "./api";
import { highlightedPieces } from "./highlight";
import { loadPaper, loadPdfJs } from "./pdfDocuments";

interface Mark {
  left: number;
  top: number;
  width: number;
  height: number;
}

type Status = "loading" | "ready" | "failed";

export function ViewPageButton({ onClick }: { onClick: () => void }) {
  return (
    <button type="button" className="view-page-button" onClick={onClick}>
      View on page
    </button>
  );
}

/**
 * A side panel showing the cited PDF page, with the cited passage highlighted.
 * Give it a key per source so each source starts from a fresh, loading state.
 */
export default function SourceViewer({
  source,
  onClose,
}: {
  source: ViewableSource;
  onClose: () => void;
}) {
  const frame = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const [status, setStatus] = useState<Status>("loading");
  const [marks, setMarks] = useState<Mark[]>([]);
  const [size, setSize] = useState({ width: 0, height: 0 });

  useEffect(() => {
    closeButton.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    let current = true;
    let cancelRender: (() => void) | undefined;

    const show = async () => {
      const [pdfjs, paper] = await Promise.all([
        loadPdfJs(),
        loadPaper(source.paper_id),
      ]);
      const page = await paper.getPage(source.page_number);
      if (!current || !canvas.current) return;
      const width = frame.current?.clientWidth || 560;
      const viewport = page.getViewport({
        scale: width / page.getViewport({ scale: 1 }).width,
      });
      const ratio = window.devicePixelRatio || 1;
      canvas.current.width = Math.floor(viewport.width * ratio);
      canvas.current.height = Math.floor(viewport.height * ratio);
      setSize({ width: viewport.width, height: viewport.height });
      const task = page.render({
        canvas: canvas.current,
        viewport,
        transform: ratio === 1 ? undefined : [ratio, 0, 0, ratio, 0, 0],
      });
      cancelRender = () => task.cancel();
      const [content] = await Promise.all([
        page.getTextContent(),
        task.promise,
      ]);
      if (!current) return;

      const pieces = content.items.filter((item) => "str" in item);
      const found = highlightedPieces(pieces, source.excerpt);
      setMarks(
        pieces
          .filter((_, index) => found.has(index))
          .map((piece) => {
            const [, , c = 0, d = 0, e = 0, f = 0] = pdfjs.Util.transform(
              viewport.transform,
              piece.transform,
            ) as number[];
            const height = Math.hypot(c, d);
            return {
              left: e,
              top: f - height,
              width: piece.width * viewport.scale,
              height,
            };
          }),
      );
      setStatus("ready");
    };

    show().catch(() => {
      if (current) setStatus("failed");
    });
    return () => {
      current = false;
      cancelRender?.();
    };
  }, [source]);

  // Bring the highlighted passage into view once the page is drawn.
  useEffect(() => {
    if (status === "ready" && marks.length > 0)
      frame.current
        ?.querySelector(".source-mark")
        ?.scrollIntoView?.({ block: "center" });
  }, [status, marks]);

  return (
    <aside
      className="source-viewer"
      role="dialog"
      aria-label={`Page ${String(source.page_number)} of ${source.paper_title}`}
    >
      <header className="source-viewer-header">
        <div>
          <strong>
            [{source.source_id}] {source.paper_title}
          </strong>
          <span>Page {source.page_number}</span>
        </div>
        <div className="source-viewer-actions">
          <a
            href={`${paperFileUrl(source.paper_id)}#page=${String(source.page_number)}`}
            target="_blank"
            rel="noreferrer"
          >
            Open full PDF
          </a>
          <button
            ref={closeButton}
            type="button"
            onClick={onClose}
            aria-label="Close page view"
          >
            ×
          </button>
        </div>
      </header>
      {status === "loading" && <p role="status">Loading the page…</p>}
      {status === "failed" && (
        <p role="alert" className="inline-error">
          The page could not be shown. The passage is below, and Open full PDF
          may still work.
        </p>
      )}
      {status === "ready" && marks.length === 0 && (
        <p className="agent-note">
          The passage could not be located on the page, so nothing is
          highlighted. It is shown below.
        </p>
      )}
      <div className="source-page" ref={frame} hidden={status === "failed"}>
        <canvas
          ref={canvas}
          aria-hidden="true"
          style={
            size.width ? { width: size.width, height: size.height } : undefined
          }
        />
        {marks.map((mark, index) => (
          <span
            key={index}
            className="source-mark"
            data-testid="source-mark"
            style={{
              left: mark.left,
              top: mark.top,
              width: mark.width,
              height: mark.height,
            }}
          />
        ))}
      </div>
      {(status !== "ready" || marks.length === 0) && (
        <blockquote className="source-viewer-excerpt">
          {source.excerpt}
        </blockquote>
      )}
    </aside>
  );
}
