import type { CostSummary } from "./api";

export function usd(value: number): string {
  if (value === 0) return "$0";
  return value < 0.1 ? `$${value.toFixed(4)}` : `$${value.toFixed(2)}`;
}

/** "· 12,345 tokens · $0 (est. $0.0123 on gpt-4o-mini)" for the usage line. */
export function tokensAndCost(
  tokens: number | undefined,
  cost: CostSummary | null | undefined,
): string {
  const parts: string[] = [];
  if (tokens) parts.push(`${tokens.toLocaleString("en-US")} tokens`);
  if (cost) {
    const estimate =
      cost.estimated_usd !== null
        ? ` (est. ${usd(cost.estimated_usd)} on ${cost.estimate_label ?? "a hosted model"})`
        : "";
    parts.push(`${usd(cost.actual_usd)}${estimate}`);
  }
  return parts.map((part) => ` · ${part}`).join("");
}
