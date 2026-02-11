#!/usr/bin/env python3
"""Evaluate pre-computed query-response pairs without a live query engine.

Use this script when you already have responses (e.g., from a batch inference
job) and want to evaluate their quality against evaluation metrics.

Usage:
    python scripts/evaluate_responses.py --dataset eval_dataset.json --metrics faithfulness relevancy
    python scripts/evaluate_responses.py --dataset eval_dataset.json --output results.json
"""

import argparse
import logging
import sys
from pathlib import Path

from llama_index.llms.openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset.loader import load_eval_dataset
from src.evaluators.factory import create_evaluators
from src.runner.batch_runner import run_evaluation
from src.analysis.metrics import compute_summary
from src.analysis.report import print_report, save_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to evaluation dataset (JSON or CSV with query/response columns)",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["faithfulness", "relevancy"],
        help="Evaluation metrics to run",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gpt-4o",
        help="OpenAI model to use as the evaluation judge",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of concurrent evaluation workers",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save evaluation report JSON",
    )
    parser.add_argument(
        "--show-failures",
        action="store_true",
        help="Show details of failing evaluations",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Loading dataset from %s", args.dataset)
    dataset = load_eval_dataset(args.dataset)

    queries = [q for q, _ in dataset.qr_pairs]
    responses = [r for _, r in dataset.qr_pairs]

    if not queries:
        logger.error("Dataset is empty")
        sys.exit(1)

    logger.info("Loaded %d query-response pairs", len(queries))

    judge_llm = OpenAI(model=args.judge_model, temperature=0.0)

    evaluators = create_evaluators(
        metrics=args.metrics,
        llm=judge_llm,
    )

    # Determine reference answers for correctness
    reference_answers = responses if "correctness" in args.metrics else None

    results = run_evaluation(
        evaluators=evaluators,
        queries=queries,
        response_strs=responses,
        workers=args.workers,
        reference_answers=reference_answers,
    )

    summary = compute_summary(results)
    print_report(
        summary,
        results=results,
        show_failures=args.show_failures,
        queries=queries,
    )

    if args.output:
        save_report(summary, args.output, results=results)

    logger.info("Evaluation complete")


if __name__ == "__main__":
    main()
