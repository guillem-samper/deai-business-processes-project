# Responsible AI (`deai-business-processes-project`)

Evaluation of a machine learning pipeline (UCI Adult Income dataset) across sustainability, fairness, privacy, explainability, and confidence-based deferral.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then clone and sync dependencies:

```bash
git clone https://github.com/guillem-samper/deai-business-processes-project.git
cd deai-business-processes-project
uv sync
```

## Run Individual Modules

```bash
uv run python scripts/download_experiment_assets.py
uv run python -m responsible_ai.baseline
uv run python -m responsible_ai.sustainability
uv run python -m responsible_ai.fairness
uv run python -m responsible_ai.private
uv run python -m responsible_ai.fairness_private
uv run python -m responsible_ai.explainability
uv run python -m responsible_ai.llm_explainability
uv run python -m responsible_ai.exploration
```
