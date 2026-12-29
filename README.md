# Beyond Global Averages

Support code and reproducible research material for the article:

Beyond Global Averages: Per-Series Conditional Permutation Importance for Explaining Heterogeneous Effects in Global Forecasting Models

## Purpose

This repository is intentionally designed as article support material.
It provides a compact, reproducible implementation of a global forecasting pipeline and a per-series conditional feature-importance workflow.

The goal is to help readers:

- understand the implementation choices behind the article
- reproduce core experiments and figures
- adapt the methodology to their own multi-series datasets

## Methodological Focus

The implementation follows a modern global forecasting setup:

- one global model over many time series using skforecast
- LightGBM as the predictive backbone
- per-series conditional permutation feature importance with xeries

## Notebooks

All supporting experiments live in `notebooks/`:

- `01_exogenous_features.ipynb`: Synthetic multi-series benchmark with Optuna tuning, per-series importance, and OOD distribution shift analysis.
- `01_analysis.ipynb`: 20-seed robustness sweep (Optuna-retuned pipeline) evaluating gap stability across random seeds.
- `02_analysis_fixed_model.ipynb`: Fixed-model evaluation across multiple synthetic test seeds.
- `03_m5_exog.ipynb`: Real-world M5 State × Category retail benchmark with SNAP and holiday features.
- `04_baseline_comparison_and_uncertainty.ipynb`: Four-method baseline comparison (pooled global PFI, global permutation scored per series, per-series conditional PFI via `xeries`, and exact TreeSHAP), exact loss-decomposition checks, 20-seed bootstrap CIs / Wilcoxon / sign tests, fixed-hyperparameter variance diagnosis, M5 comparison, and publication-grade large-font figures (Figures 1–6).

Set `M5_RAW_DIR` if your M5 CSV files (`calendar.csv`, `sales_train_validation.csv`) are stored outside `data/raw/m5-forecasting-accuracy/`, or download them with `download_m5.py`.

This repository emphasizes transparency and reproducibility over production deployment.

<!-- 
## Scope

Included:

- data loading utilities for wide and long formats
- train and split helpers for global multi-series forecasting
- evaluation utilities for per-series metrics
- xeries-based explainability wrapper for conditional permutation importance
- minimal notebooks for training and explainability workflows
- smoke and unit tests for baseline correctness

Not included:

- production serving APIs
- MLOps deployment pipelines
- model registry or online monitoring components

## Quick Start

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ty check src tests
uv run jupyter notebook
```

## Repository Layout

- src/cms_forecasting/data: data loading and split logic
- src/cms_forecasting/models: global model creation and training helpers
- src/cms_forecasting/evaluation: forecasting metrics
- src/cms_forecasting/explainability: per-series conditional importance workflows
- notebooks: article support notebooks
- tests: unit and integration smoke tests

## Reproducibility Notes

- Python 3.11 is the target runtime.
- Dependency resolution is managed with uv and locked in uv.lock.
- Type checking uses ty.
- All examples are intended to run in a local research workflow.

## Citation and Usage

If you use this code as a baseline or reference, cite the associated article and clearly state any modifications to data, model configuration, or explainability settings.

 -->
