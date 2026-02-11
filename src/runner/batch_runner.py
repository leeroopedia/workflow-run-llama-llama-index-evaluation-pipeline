"""Batch evaluation runner with parallel execution and retry logic.

Wraps LlamaIndex's BatchEvalRunner with convenience functions for running
evaluations in different modes: from query strings, from Response objects,
or end-to-end through a query engine.

Usage:
    from src.runner.batch_runner import run_evaluation

    results = run_evaluation(
        evaluators=evaluators,
        query_engine=query_engine,
        queries=questions,
        workers=4,
    )
"""

import logging
from typing import Any, Dict, List, Optional

from llama_index.core.base.base_query_engine import BaseQueryEngine
from llama_index.core.base.response.schema import Response
from llama_index.core.evaluation import BatchEvalRunner, EvaluationResult
from llama_index.core.evaluation.base import BaseEvaluator

logger = logging.getLogger(__name__)


def run_evaluation(
    evaluators: Dict[str, BaseEvaluator],
    queries: List[str],
    query_engine: Optional[BaseQueryEngine] = None,
    responses: Optional[List[Response]] = None,
    response_strs: Optional[List[str]] = None,
    workers: int = 2,
    show_progress: bool = True,
    reference_answers: Optional[List[str]] = None,
) -> Dict[str, List[EvaluationResult]]:
    """Run batch evaluation across multiple metrics and queries.

    Automatically selects the appropriate evaluation method based on
    the provided inputs:
    - If query_engine is provided: uses evaluate_queries() for end-to-end eval.
    - If responses (Response objects) are provided: uses evaluate_responses().
    - If response_strs (plain strings) are provided: uses evaluate_response_strs().

    Args:
        evaluators: Dictionary of metric_name -> evaluator instance.
        queries: List of evaluation queries.
        query_engine: Optional query engine for end-to-end evaluation.
        responses: Optional list of Response objects with source nodes.
        response_strs: Optional list of response strings.
        workers: Maximum number of concurrent evaluation workers.
        show_progress: Whether to show progress bars.
        reference_answers: Optional list of reference answers for correctness
            evaluation. Must be the same length as queries.

    Returns:
        Dictionary mapping evaluator names to lists of EvaluationResult objects.

    Raises:
        ValueError: If no valid evaluation input is provided.
    """
    runner = BatchEvalRunner(
        evaluators=evaluators,
        workers=workers,
        show_progress=show_progress,
    )

    logger.info(
        "Starting batch evaluation: %d queries, %d metrics, %d workers",
        len(queries),
        len(evaluators),
        workers,
    )

    # Build per-evaluator kwargs if reference answers are provided
    eval_kwargs: Optional[Dict[str, Any]] = None
    if reference_answers is not None:
        eval_kwargs = _build_correctness_kwargs(evaluators, reference_answers)

    if query_engine is not None:
        logger.info("Running end-to-end evaluation through query engine")
        results = runner.evaluate_queries(
            query_engine=query_engine,
            queries=queries,
            **({"eval_kwargs_lists": eval_kwargs} if eval_kwargs else {}),
        )
    elif responses is not None:
        logger.info("Running evaluation on %d Response objects", len(responses))
        results = runner.evaluate_responses(
            queries=queries,
            responses=responses,
            **({"eval_kwargs_lists": eval_kwargs} if eval_kwargs else {}),
        )
    elif response_strs is not None:
        logger.info("Running evaluation on %d response strings", len(response_strs))
        results = runner.evaluate_response_strs(
            queries=queries,
            response_strs=response_strs,
            **({"eval_kwargs_lists": eval_kwargs} if eval_kwargs else {}),
        )
    else:
        raise ValueError(
            "Must provide one of: query_engine, responses, or response_strs"
        )

    # Log summary
    for metric_name, result_list in results.items():
        passing = sum(1 for r in result_list if r.passing)
        logger.info(
            "  %s: %d/%d passing (%.1f%%)",
            metric_name,
            passing,
            len(result_list),
            100.0 * passing / max(len(result_list), 1),
        )

    return results


def _build_correctness_kwargs(
    evaluators: Dict[str, BaseEvaluator],
    reference_answers: List[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """Build per-evaluator kwargs lists for correctness evaluation.

    Only the 'correctness' evaluator receives reference answers; other
    evaluators receive empty kwargs.
    """
    n = len(reference_answers)
    kwargs: Dict[str, List[Dict[str, Any]]] = {}
    for name in evaluators:
        if name == "correctness":
            kwargs[name] = [{"reference": ref} for ref in reference_answers]
        else:
            kwargs[name] = [{} for _ in range(n)]
    return kwargs
