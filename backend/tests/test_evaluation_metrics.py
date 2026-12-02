import math

import pytest
from research_paper_assistant.evaluation.answers import AnswerFormatError, parse_answer
from research_paper_assistant.evaluation.metrics import (
    abstention_metrics,
    citation_precision_recall,
    cohen_kappa,
    hit_at_k,
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)

RELEVANT = {("a", 2), ("a", 5)}


def test_recall_and_hit_respect_cutoff() -> None:
    ranked = [("a", 1), ("a", 2), ("b", 3), ("a", 5)]
    assert recall_at_k(ranked, RELEVANT, 2) == 0.5
    assert recall_at_k(ranked, RELEVANT, 4) == 1.0
    assert hit_at_k(ranked, RELEVANT, 1) == 0.0
    assert hit_at_k(ranked, RELEVANT, 2) == 1.0


def test_reciprocal_rank_preserves_original_positions() -> None:
    ranked = [("a", 1), ("a", 1), ("a", 5)]
    assert reciprocal_rank(ranked, RELEVANT) == pytest.approx(1 / 3)
    assert reciprocal_rank([("b", 1)], RELEVANT) == 0.0


def test_ndcg_is_one_for_ideal_ranking_and_counts_each_page_once() -> None:
    assert ndcg_at_k([("a", 2), ("a", 5), ("b", 1)], RELEVANT, 3) == 1.0
    single = ndcg_at_k([("b", 1), ("a", 2), ("a", 2)], RELEVANT, 3)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert single == pytest.approx(expected)


def test_ranking_metrics_reject_empty_relevant_set() -> None:
    with pytest.raises(ValueError):
        recall_at_k([("a", 1)], set(), 5)


def test_duplicate_pages_do_not_promote_later_relevant_results() -> None:
    ranked = [("b", 1), ("b", 1), ("a", 2)]
    expected = (1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, RELEVANT, 3) == pytest.approx(expected)


def test_citation_precision_recall() -> None:
    scores = citation_precision_recall({("a", 2), ("a", 9)}, RELEVANT)
    assert scores.precision == 0.5
    assert scores.recall == 0.5
    assert citation_precision_recall(set(), RELEVANT).precision is None


def test_abstention_metrics() -> None:
    outcomes = [(True, False), (True, True), (False, True), (False, False)]
    result = abstention_metrics(outcomes)
    assert result.precision == 0.5
    assert result.recall == 0.5
    assert result.false_refusal_rate == 0.5
    assert abstention_metrics([(True, False)]).recall is None


def test_mean_and_percentile() -> None:
    assert mean([1.0, None, 3.0]) == 2.0
    assert mean([None]) is None
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([5.0], 95) == 5.0
    assert percentile([], 50) is None


def test_cohen_kappa() -> None:
    assert cohen_kappa(["x", "y", "x", "y"], ["x", "y", "x", "y"]) == 1.0
    assert cohen_kappa(["x", "x", "y", "y"], ["x", "y", "x", "y"]) == 0.0
    assert cohen_kappa(["x", "x"], ["x", "x"]) is None
    assert cohen_kappa([], []) is None


def test_parse_answer_splits_statements_and_citations() -> None:
    answer = "Model X reaches 91% accuracy. [1] [3]\n\nIt uses 12 layers (see Table 2). [2]"
    parsed = parse_answer(answer)
    assert [item.source_ids for item in parsed] == [(1, 3), (2,)]
    assert parsed[1].text == "It uses 12 layers (see Table 2)."


def test_parse_answer_rejects_uncited_paragraph() -> None:
    with pytest.raises(AnswerFormatError):
        parse_answer("Supported claim. [1]\n\nUncited claim.")
