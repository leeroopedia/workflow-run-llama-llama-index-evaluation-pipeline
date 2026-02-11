#!/usr/bin/env python3
"""Generate an evaluation dataset from a document corpus.

Standalone script for creating evaluation question-answer pairs without
running the full evaluation pipeline. Useful for curating datasets
separately from evaluation.

Usage:
    python scripts/generate_dataset.py --data-dir ./data --output eval_dataset.json
    python scripts/generate_dataset.py --data-dir ./data --num-questions 5 --no-answers
"""

import argparse
import logging
import sys
from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.llms.openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset.generator import generate_eval_dataset
from src.dataset.loader import save_eval_dataset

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
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing source documents",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval_dataset.json",
        help="Output path for the generated dataset (default: eval_dataset.json)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="OpenAI model for question generation",
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=3,
        help="Number of questions per document chunk",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Chunk size for document splitting",
    )
    parser.add_argument(
        "--no-answers",
        action="store_true",
        help="Generate questions only (skip reference answer generation)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error("Data directory not found: %s", data_dir)
        sys.exit(1)

    logger.info("Loading documents from %s", data_dir)
    documents = SimpleDirectoryReader(str(data_dir)).load_data()
    logger.info("Loaded %d documents", len(documents))

    llm = OpenAI(model=args.model, temperature=0.0)

    dataset = generate_eval_dataset(
        documents=documents,
        num_questions_per_chunk=args.num_questions,
        llm=llm,
        chunk_size=args.chunk_size,
        include_answers=not args.no_answers,
    )

    save_eval_dataset(dataset, args.output)

    logger.info("Dataset generation complete: %d pairs", len(dataset.qr_pairs))
    logger.info("Saved to %s", args.output)


if __name__ == "__main__":
    main()
