#!/usr/bin/env python3
"""Run end-to-end RAG evaluation pipeline.

This is the main entry point for evaluating a RAG pipeline. It loads
documents, builds a query engine, generates evaluation questions,
runs multiple evaluators, and produces a summary report.

Usage:
    python scripts/run_evaluation.py --config config/default.yaml
    python scripts/run_evaluation.py --data-dir ./my_docs --metrics faithfulness relevancy
    python scripts/run_evaluation.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.llms.openai import OpenAI

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset.generator import generate_eval_dataset
from src.dataset.loader import load_eval_dataset, save_eval_dataset
from src.evaluators.factory import create_evaluators
from src.runner.batch_runner import run_evaluation
from src.analysis.metrics import compute_summary, get_failing_queries
from src.analysis.report import print_report, save_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (overrides other arguments)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Directory containing documents to evaluate against",
    )
    parser.add_argument(
        "--eval-dataset",
        type=str,
        default=None,
        help="Path to a pre-existing evaluation dataset (JSON or CSV)",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["faithfulness", "relevancy"],
        help="Evaluation metrics to run (default: faithfulness relevancy)",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gpt-4o",
        help="OpenAI model to use as the evaluation judge",
    )
    parser.add_argument(
        "--query-model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model for the RAG query engine",
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=3,
        help="Number of questions to generate per document chunk",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Chunk size for document splitting",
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
        "--save-dataset",
        type=str,
        default=None,
        help="Path to save the generated evaluation dataset",
    )
    parser.add_argument(
        "--show-failures",
        action="store_true",
        help="Show details of failing evaluations in the report",
    )
    parser.add_argument(
        "--correctness-threshold",
        type=float,
        default=4.0,
        help="Score threshold for correctness evaluator (1-5 scale)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config file if provided, merging with CLI defaults
    if args.config:
        config = load_config(args.config)
        for key, value in config.items():
            key_underscore = key.replace("-", "_")
            if hasattr(args, key_underscore) and value is not None:
                setattr(args, key_underscore, value)

    logger.info("Starting RAG Evaluation Pipeline")
    logger.info("Metrics: %s", args.metrics)

    # ── Step 1: Configure LLMs ──────────────────────────────────────
    judge_llm = OpenAI(model=args.judge_model, temperature=0.0)
    query_llm = OpenAI(model=args.query_model, temperature=0.1)

    Settings.llm = query_llm
    logger.info("Judge LLM: %s, Query LLM: %s", args.judge_model, args.query_model)

    # ── Step 2: Load documents and build query engine ───────────────
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error("Data directory not found: %s", data_dir)
        logger.info(
            "Create a 'data/' directory with your documents, or use --data-dir"
        )
        sys.exit(1)

    logger.info("Loading documents from %s", data_dir)
    documents = SimpleDirectoryReader(str(data_dir)).load_data()
    logger.info("Loaded %d documents", len(documents))

    index = VectorStoreIndex.from_documents(documents, chunk_size=args.chunk_size)
    query_engine = index.as_query_engine(llm=query_llm)

    # ── Step 3: Get or generate evaluation dataset ──────────────────
    if args.eval_dataset:
        logger.info("Loading evaluation dataset from %s", args.eval_dataset)
        dataset = load_eval_dataset(args.eval_dataset)
    else:
        logger.info("Generating evaluation dataset")
        dataset = generate_eval_dataset(
            documents=documents,
            num_questions_per_chunk=args.num_questions,
            llm=judge_llm,
            chunk_size=args.chunk_size,
        )

    if args.save_dataset:
        save_eval_dataset(dataset, args.save_dataset)

    queries = [q for q, _ in dataset.qr_pairs]
    reference_answers = [a for _, a in dataset.qr_pairs] if dataset.qr_pairs else None

    # Filter out empty reference answers
    if reference_answers and all(a == "" for a in reference_answers):
        reference_answers = None

    logger.info("Evaluation dataset: %d queries", len(queries))

    # ── Step 4: Configure evaluators ────────────────────────────────
    evaluators = create_evaluators(
        metrics=args.metrics,
        llm=judge_llm,
        correctness_threshold=args.correctness_threshold,
    )

    # ── Step 5: Run batch evaluation ────────────────────────────────
    results = run_evaluation(
        evaluators=evaluators,
        queries=queries,
        query_engine=query_engine,
        workers=args.workers,
        reference_answers=reference_answers,
    )

    # ── Step 6: Analyze and report ──────────────────────────────────
    summary = compute_summary(results)
    print_report(
        summary,
        results=results,
        show_failures=args.show_failures,
        queries=queries,
    )

    if args.output:
        save_report(summary, args.output, results=results)

    logger.info("Evaluation pipeline completed successfully")


if __name__ == "__main__":
    main()
