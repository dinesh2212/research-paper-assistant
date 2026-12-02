"""Pure metric functions. Relevance is binary at the (paper, page) level.

Rankings may repeat a page (several chunks from one page); each relevant page
counts once, at its first position.
"""

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass


def _require_relevant(relevant: set[Hashable]) -> None:
    if not relevant:
        raise ValueError("relevant set must not be empty")


def recall_at_k[T: Hashable](ranked: Sequence[T], relevant: set[T], k: int) -> float:
    """Share of relevant items that appear in the first k ranked positions."""

    _require_relevant(set(relevant))
    found = set(ranked[:k]) & relevant
    return len(found) / len(relevant)


def hit_at_k[T: Hashable](ranked: Sequence[T], relevant: set[T], k: int) -> float:
    """1.0 if any relevant item appears in the first k positions, else 0.0."""

    _require_relevant(set(relevant))
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def reciprocal_rank[T: Hashable](ranked: Sequence[T], relevant: set[T]) -> float:
    """1 / rank of the first relevant item (ranks start at 1); 0.0 if none."""

    _require_relevant(set(relevant))
    for position, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k[T: Hashable](ranked: Sequence[T], relevant: set[T], k: int) -> float:
    """Binary-relevance nDCG over distinct items in the first k positions."""

    _require_relevant(set(relevant))
    seen: set[T] = set()
    dcg = 0.0
    for position, item in enumerate(ranked[:k], start=1):
        if item in relevant and item not in seen:
            dcg += 1.0 / math.log2(position + 1)
        seen.add(item)
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


@dataclass(frozen=True)
class PrecisionRecall:
    precision: float | None
    recall: float | None


def citation_precision_recall[T: Hashable](cited: set[T], relevant: set[T]) -> PrecisionRecall:
    """Precision and recall of cited pages against gold pages.

    Gold pages may be incomplete, so precision is a lower bound on true precision.
    """

    overlap = len(cited & relevant)
    precision = overlap / len(cited) if cited else None
    recall = overlap / len(relevant) if relevant else None
    return PrecisionRecall(precision=precision, recall=recall)


@dataclass(frozen=True)
class AbstentionMetrics:
    precision: float | None
    recall: float | None
    false_refusal_rate: float | None
    answerable: int
    unanswerable: int


def abstention_metrics(outcomes: Sequence[tuple[bool, bool]]) -> AbstentionMetrics:
    """Score abstention from (question_is_answerable, assistant_abstained) pairs.

    Precision: share of abstentions that were on unanswerable questions.
    Recall: share of unanswerable questions the assistant abstained on.
    False-refusal rate: share of answerable questions it wrongly abstained on.
    """

    answerable = sum(1 for is_answerable, _ in outcomes if is_answerable)
    unanswerable = len(outcomes) - answerable
    correct_abstain = sum(1 for is_answerable, abst in outcomes if abst and not is_answerable)
    wrong_abstain = sum(1 for is_answerable, abst in outcomes if abst and is_answerable)
    abstained = correct_abstain + wrong_abstain
    return AbstentionMetrics(
        precision=correct_abstain / abstained if abstained else None,
        recall=correct_abstain / unanswerable if unanswerable else None,
        false_refusal_rate=wrong_abstain / answerable if answerable else None,
        answerable=answerable,
        unanswerable=unanswerable,
    )


def mean(values: Sequence[float | None]) -> float | None:
    """Mean of the non-missing values, or None when there are none."""

    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile, q in [0, 100]; None for no values."""

    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def cohen_kappa[T: Hashable](first: Sequence[T], second: Sequence[T]) -> float | None:
    """Cohen's kappa between two raters' labels for the same items.

    Returns None when there are no items or when chance agreement is total.
    """

    if len(first) != len(second):
        raise ValueError("both raters must label the same items")
    total = len(first)
    if total == 0:
        return None
    observed = sum(1 for a, b in zip(first, second, strict=True) if a == b) / total
    first_counts = Counter(first)
    second_counts = Counter(second)
    expected = sum(
        (first_counts[label] / total) * (second_counts[label] / total)
        for label in set(first_counts) | set(second_counts)
    )
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)
