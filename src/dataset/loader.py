"""Load and save evaluation datasets to/from disk.

Supports JSON serialization of QueryResponseDataset objects and loading
from CSV files for manually curated datasets.

Usage:
    from src.dataset.loader import load_eval_dataset, save_eval_dataset

    dataset = load_eval_dataset("data/eval_dataset.json")
    save_eval_dataset(dataset, "data/eval_dataset.json")
"""

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from llama_index.core.evaluation import QueryResponseDataset

logger = logging.getLogger(__name__)


def load_eval_dataset(path: str) -> QueryResponseDataset:
    """Load an evaluation dataset from a JSON or CSV file.

    JSON files should follow the QueryResponseDataset serialization format.
    CSV files should have columns: query, response (optional).

    Args:
        path: Path to the dataset file (.json or .csv).

    Returns:
        QueryResponseDataset with loaded question-answer pairs.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file format is not supported.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    suffix = file_path.suffix.lower()

    if suffix == ".json":
        logger.info("Loading evaluation dataset from JSON: %s", path)
        return QueryResponseDataset.from_json(path)

    elif suffix == ".csv":
        logger.info("Loading evaluation dataset from CSV: %s", path)
        return _load_from_csv(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {suffix}. Use .json or .csv"
        )


def save_eval_dataset(dataset: QueryResponseDataset, path: str) -> None:
    """Save an evaluation dataset to a JSON file.

    Args:
        dataset: The dataset to save.
        path: Output file path (should end in .json).
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_json(str(file_path))
    logger.info(
        "Saved evaluation dataset (%d pairs) to %s",
        len(dataset.qr_pairs),
        path,
    )


def create_dataset_from_pairs(
    qr_pairs: List[Tuple[str, str]],
) -> QueryResponseDataset:
    """Create a QueryResponseDataset from a list of (query, response) tuples.

    Args:
        qr_pairs: List of (query, response) tuples.

    Returns:
        QueryResponseDataset containing the provided pairs.
    """
    return QueryResponseDataset.from_qr_pairs(qr_pairs)


def _load_from_csv(file_path: Path) -> QueryResponseDataset:
    """Load a dataset from a CSV file with 'query' and optional 'response' columns."""
    qr_pairs: List[Tuple[str, str]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            query = row.get("query", "").strip()
            response = row.get("response", "").strip()
            if query:
                qr_pairs.append((query, response))

    logger.info("Loaded %d query-response pairs from CSV", len(qr_pairs))
    return QueryResponseDataset.from_qr_pairs(qr_pairs)
