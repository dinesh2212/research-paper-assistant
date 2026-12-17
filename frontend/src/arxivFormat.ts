/** Display helpers for the arXiv finder (change request 2). */

export const FIRST_SHOWN = 10;

/** "creativecommons.org/licenses/by/4.0/" -> "CC BY 4.0". */
export function licenceLabel(licence: string): string {
  const cc = /creativecommons\.org\/licenses\/([a-z-]+)\/(\d\.\d)/.exec(
    licence,
  );
  if (cc) return `CC ${(cc[1] ?? "").toUpperCase()} ${cc[2] ?? ""}`.trim();
  if (licence.includes("publicdomain/zero")) return "CC0 1.0";
  if (licence.includes("arxiv.org/licenses")) return "arXiv licence";
  return licence ? licence : "No licence listed";
}

export function authors(list: string[]): string {
  return list.length > 3
    ? `${list.slice(0, 3).join(", ")} et al.`
    : list.join(", ");
}
