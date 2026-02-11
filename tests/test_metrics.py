"""Tests for the metrics analysis module."""

from unittest.mock import MagicMock

from src.analysis.metrics import compute_summary, get_failing_queries


def _make_result(passing: bool, score: float = None):
    """Create a mock EvaluationResult."""
    result = MagicMock()
    result.passing = passing
    result.score = score
    result.invalid_result = False
    result.query = "test query"
    result.response = "test response"
    result.feedback = "test feedback"
    return result


def test_compute_summary_empty():
    """compute_summary handles empty results."""
    summary = compute_summary({"faithfulness": []})
    assert summary["faithfulness"]["num_queries"] == 0
    assert summary["faithfulness"]["pass_rate"] == 0.0


def test_compute_summary_all_passing():
    """compute_summary computes correct pass rate when all pass."""
    results = {
        "faithfulness": [_make_result(True, 1.0) for _ in range(5)]
    }
    summary = compute_summary(results)
    assert summary["faithfulness"]["pass_rate"] == 1.0
    assert summary["faithfulness"]["mean_score"] == 1.0
    assert summary["faithfulness"]["num_passing"] == 5


def test_compute_summary_mixed():
    """compute_summary computes correct stats for mixed results."""
    results = {
        "relevancy": [
            _make_result(True, 1.0),
            _make_result(False, 0.0),
            _make_result(True, 1.0),
        ]
    }
    summary = compute_summary(results)
    assert summary["relevancy"]["pass_rate"] == pytest.approx(2 / 3)
    assert summary["relevancy"]["num_passing"] == 2
    assert summary["relevancy"]["num_failing"] == 1


def test_get_failing_queries():
    """get_failing_queries returns only failures."""
    results = {
        "faithfulness": [
            _make_result(True, 1.0),
            _make_result(False, 0.0),
        ]
    }
    queries = ["q1", "q2"]
    failures = get_failing_queries(results, queries)
    assert "faithfulness" in failures
    assert len(failures["faithfulness"]) == 1
    assert failures["faithfulness"][0]["query"] == "q2"


def test_get_failing_queries_specific_metric():
    """get_failing_queries filters by metric name."""
    results = {
        "faithfulness": [_make_result(False, 0.0)],
        "relevancy": [_make_result(False, 0.0)],
    }
    queries = ["q1"]
    failures = get_failing_queries(results, queries, metric="relevancy")
    assert "relevancy" in failures
    assert "faithfulness" not in failures


# Allow running with pytest
import pytest
