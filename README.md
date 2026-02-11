# LlamaIndex RAG Evaluation Pipeline

> Systematically evaluate RAG pipeline quality using LLM-based metrics for faithfulness, relevancy, and correctness.

## Overview

### What is this?

A ready-to-use evaluation framework that measures how well your LlamaIndex RAG (Retrieval-Augmented Generation) pipeline answers questions. It uses LLM judges to score responses on multiple dimensions and produces an aggregate quality report — giving you concrete numbers instead of subjective "it seems okay."

### Why use this?

Without systematic evaluation, RAG pipeline quality is assessed by manually reading outputs and guessing whether they're good enough. This workflow replaces that with repeatable, quantitative metrics. When you change your chunk size, swap embedding models, or try a different retrieval strategy, you can compare the before-and-after scores to know if the change actually helped.

### When to use this?

- **Before deploying** a RAG pipeline to production, to verify it meets quality thresholds
- **After changing configurations** (models, chunk sizes, retrieval strategies) to measure impact
- **During development** to catch regressions early
- **When comparing approaches** to make data-driven decisions about pipeline architecture

**Example use cases:**
- Evaluate whether switching from GPT-4o-mini to GPT-4o improves answer quality
- Measure the effect of different chunk sizes on faithfulness scores
- Validate that fine-tuned embeddings actually improve retrieval-grounded answers
- Run nightly evaluation checks on a production RAG system

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (set as `OPENAI_API_KEY` environment variable)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-run-llama-llama-index-evaluation-pipeline.git
cd workflow-run-llama-llama-index-evaluation-pipeline
pip install -r requirements.txt
```

### Basic Usage

1. Place your documents in the `data/` directory.

2. Set your API key:

```bash
export OPENAI_API_KEY="sk-..."
```

3. Run the evaluation:

```bash
python scripts/run_evaluation.py --data-dir ./data --metrics faithfulness relevancy
```

This will:
- Load your documents and build a vector index
- Generate evaluation questions from the document content
- Run each question through the RAG pipeline
- Score the responses using LLM-based evaluators
- Print a summary report

---

## Project Structure

```
workflow-run-llama-llama-index-evaluation-pipeline/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml            # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── dataset/                # Evaluation dataset generation & I/O
│   │   ├── __init__.py
│   │   ├── generator.py        # LLM-based question generation from documents
│   │   └── loader.py           # Load/save datasets (JSON, CSV)
│   ├── evaluators/             # LLM-based metric evaluators
│   │   ├── __init__.py
│   │   └── factory.py          # Create evaluator instances by metric name
│   ├── runner/                 # Batch execution with concurrency control
│   │   ├── __init__.py
│   │   └── batch_runner.py     # Parallel evaluation orchestration
│   └── analysis/               # Result aggregation and reporting
│       ├── __init__.py
│       ├── metrics.py          # Compute pass rates, mean scores, failures
│       └── report.py           # Console and JSON report generation
├── scripts/                    # CLI entry points
│   ├── run_evaluation.py       # Full end-to-end pipeline
│   ├── generate_dataset.py     # Dataset generation only
│   └── evaluate_responses.py   # Evaluate pre-computed responses
├── tests/
│   ├── __init__.py
│   ├── test_evaluator_factory.py
│   └── test_metrics.py
└── data/                       # Place your documents here
    └── .gitkeep
```

**Why this structure?** Evaluation pipelines have four distinct stages — data preparation, metric configuration, execution, and analysis — and the directory layout mirrors those stages. Separating `scripts/` from `src/` keeps entry points clean while allowing internal modules to be imported and composed independently.

---

## Configuration

### Using a Config File

```bash
python scripts/run_evaluation.py --config config/default.yaml
```

All settings can also be overridden via CLI flags, which take precedence over the config file.

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| `judge_model` | `--judge-model` | LLM used for evaluation judgments | `gpt-4o` |
| `query_model` | `--query-model` | LLM used by the RAG query engine | `gpt-4o-mini` |
| `metrics` | `--metrics` | Evaluation metrics to run | `faithfulness relevancy` |
| `num_questions` | `--num-questions` | Questions generated per chunk | `3` |
| `chunk_size` | `--chunk-size` | Document chunk size in tokens | `512` |
| `workers` | `--workers` | Concurrent evaluation workers | `2` |
| `correctness_threshold` | `--correctness-threshold` | Pass threshold (1-5 scale) | `4.0` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Your Documents

Place documents (PDF, TXT, Markdown, etc.) in the `data/` directory. LlamaIndex's `SimpleDirectoryReader` will load them automatically.

#### 2. Generate an Evaluation Dataset (Optional)

Generate questions separately if you want to reuse the same dataset across runs:

```bash
python scripts/generate_dataset.py \
    --data-dir ./data \
    --output eval_dataset.json \
    --num-questions 5
```

#### 3. Run Evaluation

**End-to-end** (generates questions, queries pipeline, evaluates):

```bash
python scripts/run_evaluation.py --data-dir ./data --metrics faithfulness relevancy correctness
```

**With a pre-generated dataset:**

```bash
python scripts/run_evaluation.py --data-dir ./data --eval-dataset eval_dataset.json
```

**Evaluate pre-computed responses** (no live query engine needed):

```bash
python scripts/evaluate_responses.py --dataset eval_dataset.json --metrics faithfulness
```

#### 4. Save and Compare Results

```bash
python scripts/run_evaluation.py --data-dir ./data --output results/baseline.json
# ... make changes to your pipeline ...
python scripts/run_evaluation.py --data-dir ./data --output results/improved.json
```

### Available Metrics

| Metric | What It Measures | Requires |
|--------|-----------------|----------|
| `faithfulness` | Is the answer grounded in the retrieved context? | Query + Response + Context |
| `relevancy` | Does the answer address the query given the context? | Query + Response + Context |
| `correctness` | Does the answer match a reference answer? (1-5 scale) | Query + Response + Reference |

### Advanced Options

```bash
# More concurrent workers for faster evaluation (watch API rate limits)
python scripts/run_evaluation.py --data-dir ./data --workers 8

# Show details of failing evaluations
python scripts/run_evaluation.py --data-dir ./data --show-failures

# Use a different judge model
python scripts/run_evaluation.py --data-dir ./data --judge-model gpt-4-turbo

# Lower the correctness threshold
python scripts/run_evaluation.py --data-dir ./data --metrics correctness --correctness-threshold 3.0
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all function signatures.

---

## References

- [LlamaIndex Documentation — Evaluation](https://docs.llamaindex.ai/en/stable/module_guides/evaluating/)
- [LlamaIndex GitHub Repository](https://github.com/run-llama/llama_index)
- [BatchEvalRunner API Reference](https://docs.llamaindex.ai/en/stable/api_reference/evaluation/)

---

## License

MIT
