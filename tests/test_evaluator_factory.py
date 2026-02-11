"""Tests for the evaluator factory module."""

import pytest
from unittest.mock import MagicMock, patch

from src.evaluators.factory import create_evaluators, list_available_metrics


def test_list_available_metrics():
    """list_available_metrics returns all registered metric names."""
    metrics = list_available_metrics()
    assert "faithfulness" in metrics
    assert "relevancy" in metrics
    assert "correctness" in metrics


def test_create_evaluators_unknown_metric():
    """create_evaluators raises ValueError for unknown metrics."""
    with pytest.raises(ValueError, match="Unknown metric"):
        create_evaluators(metrics=["nonexistent"])


@patch("src.evaluators.factory.Settings")
def test_create_evaluators_default_metrics(mock_settings):
    """create_evaluators with defaults creates faithfulness and relevancy."""
    mock_settings.llm = MagicMock()
    evaluators = create_evaluators()
    assert "faithfulness" in evaluators
    assert "relevancy" in evaluators
    assert "correctness" not in evaluators


@patch("src.evaluators.factory.Settings")
def test_create_evaluators_with_correctness(mock_settings):
    """create_evaluators with correctness applies score threshold."""
    mock_settings.llm = MagicMock()
    evaluators = create_evaluators(
        metrics=["correctness"],
        correctness_threshold=3.5,
    )
    assert "correctness" in evaluators
