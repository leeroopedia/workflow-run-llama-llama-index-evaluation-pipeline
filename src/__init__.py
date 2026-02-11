"""LlamaIndex RAG Evaluation Pipeline.

Provides a systematic framework for evaluating RAG pipeline quality using
LLM-based metrics including faithfulness, relevancy, and correctness.
"""

from src.evaluators.factory import create_evaluators
from src.runner.batch_runner import run_evaluation
from src.analysis.metrics import compute_summary

__all__ = ["create_evaluators", "run_evaluation", "compute_summary"]
