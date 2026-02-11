"""Generate human-readable evaluation reports.

Formats evaluation summaries as console output or saves them to files for
review and comparison.

Usage:
    from src.analysis.report import print_report

    print_report(summary, results)
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from llama_index.core.evaluation import EvaluationResult

logger = logging.getLogger(__name__)


def print_report(
    summary: Dict[str, Dict[str, Any]],
    results: Optional[Dict[str, List[EvaluationResult]]] = None,
    show_failures: bool = False,
    queries: Optional[List[str]] = None,
) -> None:
    """Print a formatted evaluation report to the console.

    Args:
        summary: Summary metrics from compute_summary().
        results: Optional raw results for detailed failure analysis.
        show_failures: Whether to print details of failing queries.
        queries: Original queries (needed if show_failures=True).
    """
    print("\n" + "=" * 60)
    print("  RAG Evaluation Report")
    print("=" * 60)

    for metric_name, stats in summary.items():
        pass_pct = stats["pass_rate"] * 100
        print(f"\n  {metric_name.upper()}")
        print(f"  {'─' * 40}")
        print(f"  Pass Rate:   {pass_pct:6.1f}%  ({stats['num_passing']}/{stats['num_queries']})")
        print(f"  Mean Score:  {stats['mean_score']:6.4f}")

        if stats["num_invalid"] > 0:
            print(f"  Invalid:     {stats['num_invalid']}")

    # Overall summary
    all_pass_rates = [s["pass_rate"] for s in summary.values()]
    if all_pass_rates:
        avg_pass = sum(all_pass_rates) / len(all_pass_rates)
        print(f"\n  {'─' * 40}")
        print(f"  OVERALL AVG PASS RATE: {avg_pass * 100:.1f}%")

    print("=" * 60 + "\n")

    # Optionally show failures
    if show_failures and results and queries:
        _print_failures(results, queries)


def save_report(
    summary: Dict[str, Dict[str, Any]],
    output_path: str,
    results: Optional[Dict[str, List[EvaluationResult]]] = None,
) -> None:
    """Save evaluation results to a JSON file.

    Args:
        summary: Summary metrics from compute_summary().
        output_path: Path to write the JSON report.
        results: Optional raw results for per-query details.
    """
    report: Dict[str, Any] = {"summary": summary}

    if results:
        per_query: Dict[str, List[Dict[str, Any]]] = {}
        for metric_name, result_list in results.items():
            per_query[metric_name] = [
                {
                    "query": r.query,
                    "response": r.response,
                    "score": r.score,
                    "passing": r.passing,
                    "feedback": r.feedback,
                }
                for r in result_list
            ]
        report["per_query"] = per_query

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("Saved evaluation report to %s", output_path)


def _print_failures(
    results: Dict[str, List[EvaluationResult]],
    queries: List[str],
) -> None:
    """Print details of failing evaluations."""
    has_failures = False
    for metric_name, result_list in results.items():
        failures = [
            (i, r) for i, r in enumerate(result_list) if not r.passing
        ]
        if not failures:
            continue

        if not has_failures:
            print("  FAILING QUERIES")
            print("  " + "─" * 40)
            has_failures = True

        print(f"\n  [{metric_name}] {len(failures)} failure(s):")
        for idx, result in failures[:5]:  # Limit to first 5
            query_text = queries[idx] if idx < len(queries) else f"query_{idx}"
            print(f"    Q: {query_text[:80]}...")
            if result.feedback:
                print(f"    Feedback: {result.feedback[:120]}...")
            print()

        if len(failures) > 5:
            print(f"    ... and {len(failures) - 5} more failures")
