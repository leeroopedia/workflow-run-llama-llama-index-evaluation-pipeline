"""Compute aggregate metrics from evaluation results.

Provides functions to summarize evaluation results into pass rates, mean
scores, and per-query breakdowns suitable for comparison and reporting.

Usage:
    from src.analysis.metrics import compute_summary

    summary = compute_summary(results)
    print(summary["faithfulness"]["pass_rate"])
"""

import logging
from typing import Any, Dict, List, Optional

from llama_index.core.evaluation import EvaluationResult

logger = logging.getLogger(__name__)


def compute_summary(
    results: Dict[str, List[EvaluationResult]],
) -> Dict[str, Dict[str, Any]]:
    """Compute aggregate metrics for each evaluator.

    Args:
        results: Dictionary mapping evaluator names to lists of
            EvaluationResult objects, as returned by BatchEvalRunner.

    Returns:
        Dictionary mapping each evaluator name to a summary dict containing:
            - pass_rate: Fraction of evaluations that passed (0.0 to 1.0).
            - mean_score: Mean score across all evaluations (if scores exist).
            - num_queries: Total number of queries evaluated.
            - num_passing: Number of queries that passed.
            - num_failing: Number of queries that failed.
            - num_invalid: Number of invalid results (evaluation errors).
    """
    summary: Dict[str, Dict[str, Any]] = {}

    for metric_name, result_list in results.items():
        n = len(result_list)
        if n == 0:
            summary[metric_name] = {
                "pass_rate": 0.0,
                "mean_score": 0.0,
                "num_queries": 0,
                "num_passing": 0,
                "num_failing": 0,
                "num_invalid": 0,
            }
            continue

        num_passing = sum(1 for r in result_list if r.passing)
        num_invalid = sum(1 for r in result_list if r.invalid_result)

        scores = [r.score for r in result_list if r.score is not None]
        mean_score = sum(scores) / len(scores) if scores else 0.0

        summary[metric_name] = {
            "pass_rate": num_passing / n,
            "mean_score": round(mean_score, 4),
            "num_queries": n,
            "num_passing": num_passing,
            "num_failing": n - num_passing - num_invalid,
            "num_invalid": num_invalid,
        }

        logger.info(
            "%s: pass_rate=%.2f, mean_score=%.4f (%d/%d passing)",
            metric_name,
            summary[metric_name]["pass_rate"],
            mean_score,
            num_passing,
            n,
        )

    return summary


def get_failing_queries(
    results: Dict[str, List[EvaluationResult]],
    queries: List[str],
    metric: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract failing queries with feedback for debugging.

    Args:
        results: Evaluation results from BatchEvalRunner.
        queries: Original list of queries (must match result order).
        metric: If provided, only return failures for this metric.
            Otherwise returns failures across all metrics.

    Returns:
        Dictionary mapping metric names to lists of failure records, each
        containing: query, response, score, feedback.
    """
    failures: Dict[str, List[Dict[str, Any]]] = {}
    metrics_to_check = [metric] if metric else list(results.keys())

    for metric_name in metrics_to_check:
        if metric_name not in results:
            continue

        metric_failures: List[Dict[str, Any]] = []
        for i, result in enumerate(results[metric_name]):
            if not result.passing:
                query_text = queries[i] if i < len(queries) else f"query_{i}"
                metric_failures.append({
                    "query": query_text,
                    "response": result.response,
                    "score": result.score,
                    "feedback": result.feedback,
                })

        if metric_failures:
            failures[metric_name] = metric_failures

    return failures


def results_to_dataframe(
    results: Dict[str, List[EvaluationResult]],
    queries: Optional[List[str]] = None,
) -> "pd.DataFrame":
    """Convert evaluation results to a pandas DataFrame.

    Each row represents a query, with columns for each metric's score
    and passing status.

    Args:
        results: Evaluation results from BatchEvalRunner.
        queries: Optional list of query strings for labeling rows.

    Returns:
        pandas DataFrame with per-query evaluation data.

    Raises:
        ImportError: If pandas is not installed.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError(
            "pandas is required for DataFrame conversion. "
            "Install it with: pip install pandas"
        )

    data: Dict[str, List[Any]] = {}

    # Determine number of rows from first metric
    first_key = next(iter(results))
    n = len(results[first_key])

    if queries is not None:
        data["query"] = queries[:n]

    for metric_name, result_list in results.items():
        data[f"{metric_name}_score"] = [
            r.score for r in result_list
        ]
        data[f"{metric_name}_passing"] = [
            r.passing for r in result_list
        ]

    return pd.DataFrame(data)
