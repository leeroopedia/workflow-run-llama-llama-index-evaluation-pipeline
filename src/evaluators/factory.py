"""Factory for creating and configuring LLM-based evaluators.

Provides a convenient interface for instantiating evaluator combinations
based on a configuration dictionary or simple metric name list.

Usage:
    from src.evaluators.factory import create_evaluators

    evaluators = create_evaluators(
        metrics=["faithfulness", "relevancy", "correctness"],
        llm=eval_llm,
    )
"""

import logging
from typing import Dict, List, Optional, Union

from llama_index.core.evaluation import (
    CorrectnessEvaluator,
    FaithfulnessEvaluator,
    RelevancyEvaluator,
)
from llama_index.core.evaluation.base import BaseEvaluator
from llama_index.core.llms import LLM
from llama_index.core import Settings

logger = logging.getLogger(__name__)

# Registry of available evaluator classes
EVALUATOR_REGISTRY: Dict[str, type] = {
    "faithfulness": FaithfulnessEvaluator,
    "relevancy": RelevancyEvaluator,
    "correctness": CorrectnessEvaluator,
}


def create_evaluators(
    metrics: Optional[List[str]] = None,
    llm: Optional[LLM] = None,
    correctness_threshold: float = 4.0,
) -> Dict[str, BaseEvaluator]:
    """Create a dictionary of evaluator instances for the specified metrics.

    Args:
        metrics: List of metric names to create evaluators for.
            Supported: "faithfulness", "relevancy", "correctness".
            Defaults to ["faithfulness", "relevancy"].
        llm: LLM to use as the evaluation judge. Defaults to Settings.llm.
        correctness_threshold: Score threshold for the correctness evaluator
            (1-5 scale, default 4.0).

    Returns:
        Dictionary mapping metric names to evaluator instances, suitable for
        passing directly to BatchEvalRunner.

    Raises:
        ValueError: If an unknown metric name is provided.

    Example:
        >>> evaluators = create_evaluators(
        ...     metrics=["faithfulness", "relevancy"],
        ...     llm=OpenAI(model="gpt-4o"),
        ... )
        >>> print(list(evaluators.keys()))
        ['faithfulness', 'relevancy']
    """
    if metrics is None:
        metrics = ["faithfulness", "relevancy"]

    llm = llm or Settings.llm

    evaluators: Dict[str, BaseEvaluator] = {}
    for metric in metrics:
        metric_lower = metric.lower().strip()
        if metric_lower not in EVALUATOR_REGISTRY:
            available = ", ".join(sorted(EVALUATOR_REGISTRY.keys()))
            raise ValueError(
                f"Unknown metric: '{metric}'. Available metrics: {available}"
            )

        evaluator_cls = EVALUATOR_REGISTRY[metric_lower]
        if metric_lower == "correctness":
            evaluators[metric_lower] = evaluator_cls(
                llm=llm, score_threshold=correctness_threshold
            )
        else:
            evaluators[metric_lower] = evaluator_cls(llm=llm)

        logger.info("Created %s evaluator (judge LLM: %s)", metric_lower, type(llm).__name__)

    logger.info("Configured %d evaluators: %s", len(evaluators), list(evaluators.keys()))
    return evaluators


def list_available_metrics() -> List[str]:
    """Return a list of all available metric names.

    Returns:
        Sorted list of metric names that can be passed to create_evaluators.
    """
    return sorted(EVALUATOR_REGISTRY.keys())
