"""
common.py: scaffolding shared by train_sklearn.py and train_pytorch.py.

Holds the split-name list, the artefact directory, CLI construction, and
MLflow setup so the two training entrypoints cannot drift apart.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import mlflow

from src.config import AppConfig

log = logging.getLogger(__name__)

# The three evaluation splits built by gold/splits.py.
ALL_SPLITS: list[str] = ["within_sim", "cross_softening", "cross_z_ini"]

# Saved model artefacts (joblib bundles and .pt bundles).
MODELS_DIR = Path("models")

# Random state for model internals (tree building, weight initialisation).
# Separate from the data split seed in config.yaml.
MODEL_RANDOM_STATE: int = 55667788


def setup_mlflow(cfg: AppConfig) -> None:
    """Point MLflow at the configured tracking store and experiment."""
    MODELS_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    _ = mlflow.set_experiment(cfg.mlflow.experiment)


def build_arg_parser(description: str, model_choices: list[str]) -> argparse.ArgumentParser:
    """CLI shared by both trainers: --model, --split, --feature-set."""
    parser = argparse.ArgumentParser(description=description)
    _ = parser.add_argument(
        "--model",
        choices=[*model_choices, "all"],
        default="all",
        help="Model to train. 'all' trains every registered model.",
    )
    _ = parser.add_argument(
        "--split",
        choices=[*ALL_SPLITS, "all"],
        default="all",
        help="Split to train on. 'all' trains on all three splits.",
    )
    _ = parser.add_argument(
        "--feature-set",
        choices=["full", "no_mass"],
        default="full",
        help="Feature subset to train on. 'no_mass' drops all mass-family features.",
    )
    return parser


def resolve_selection(arg: str, all_names: list[str]) -> list[str]:
    """Expand 'all' into the full name list; otherwise wrap the single name."""
    return all_names if arg == "all" else [arg]


def log_final_metrics(run_name: str, metrics: dict[str, float]) -> None:
    """One consistent post-run summary line for both trainers."""
    log.info(
        "  [%s] avg_precision=%.4f  roc_auc=%.4f  f1=%.4f  (>=100-particle: AP=%.4f)",
        run_name,
        metrics["test_average_precision"],
        metrics["test_roc_auc"],
        metrics["test_f1"],
        metrics.get("test100_average_precision", float("nan")),
    )
