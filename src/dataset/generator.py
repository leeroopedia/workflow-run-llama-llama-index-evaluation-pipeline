"""Generate evaluation datasets from document corpora.

Uses LlamaIndex's DatasetGenerator or RagDatasetGenerator to automatically
create evaluation question-answer pairs from a set of documents. Also supports
loading manually curated datasets.

Usage:
    from src.dataset.generator import generate_eval_dataset

    dataset = generate_eval_dataset(
        documents=documents,
        num_questions_per_chunk=3,
        llm=eval_llm,
    )
"""

import logging
from typing import List, Optional

from llama_index.core import Document, Settings
from llama_index.core.evaluation import DatasetGenerator, QueryResponseDataset
from llama_index.core.llms import LLM
from llama_index.core.node_parser import SentenceSplitter

logger = logging.getLogger(__name__)


def generate_eval_dataset(
    documents: List[Document],
    num_questions_per_chunk: int = 3,
    llm: Optional[LLM] = None,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    show_progress: bool = True,
    include_answers: bool = True,
) -> QueryResponseDataset:
    """Generate an evaluation dataset from a list of documents.

    Creates question-answer pairs by chunking documents and using an LLM to
    generate relevant questions for each chunk. Optionally generates reference
    answers for correctness evaluation.

    Args:
        documents: Source documents to generate questions from.
        num_questions_per_chunk: Number of questions to generate per text chunk.
        llm: LLM to use for question generation. Defaults to Settings.llm.
        chunk_size: Size of text chunks for splitting documents.
        chunk_overlap: Overlap between consecutive chunks.
        show_progress: Whether to display a progress bar.
        include_answers: Whether to also generate reference answers.

    Returns:
        QueryResponseDataset containing generated question-answer pairs.
    """
    llm = llm or Settings.llm

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    logger.info(
        "Generating evaluation dataset from %d documents "
        "(num_questions_per_chunk=%d, chunk_size=%d)",
        len(documents),
        num_questions_per_chunk,
        chunk_size,
    )

    generator = DatasetGenerator.from_documents(
        documents=documents,
        llm=llm,
        transformations=[splitter],
        num_questions_per_chunk=num_questions_per_chunk,
        show_progress=show_progress,
    )

    if include_answers:
        dataset = generator.generate_dataset_from_nodes()
        logger.info(
            "Generated %d question-answer pairs", len(dataset.qr_pairs)
        )
    else:
        questions = generator.generate_questions_from_nodes()
        # Wrap questions in QueryResponseDataset with empty responses
        qr_pairs = [(q, "") for q in questions]
        dataset = QueryResponseDataset.from_qr_pairs(qr_pairs)
        logger.info("Generated %d questions (no reference answers)", len(questions))

    return dataset
