/**
 * Load papers with PDF.js, only when the source viewer first opens.
 *
 * PDF.js and its worker are fetched on demand, so they add nothing to the first page
 * load. Each paper's PDF is downloaded once per visit and reused for later citations.
 */

import type { PDFDocumentProxy } from "pdfjs-dist";

import { paperFileUrl } from "./api";

type PdfJs = typeof import("pdfjs-dist");

let library: Promise<PdfJs> | null = null;
const documents = new Map<string, Promise<PDFDocumentProxy>>();

export function loadPdfJs(): Promise<PdfJs> {
  library ??= Promise.all([
    import("pdfjs-dist"),
    import("pdfjs-dist/build/pdf.worker.min.mjs?url"),
  ]).then(([pdfjs, worker]) => {
    pdfjs.GlobalWorkerOptions.workerSrc = worker.default;
    return pdfjs;
  });
  return library;
}

export function loadPaper(paperId: string): Promise<PDFDocumentProxy> {
  let document = documents.get(paperId);
  if (!document) {
    document = loadPdfJs().then(
      (pdfjs) => pdfjs.getDocument({ url: paperFileUrl(paperId) }).promise,
    );
    // Let a failed download be retried the next time the viewer opens.
    document.catch(() => documents.delete(paperId));
    documents.set(paperId, document);
  }
  return document;
}
