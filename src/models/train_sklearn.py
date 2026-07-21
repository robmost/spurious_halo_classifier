"""
train_sklearn.py: training entrypoint for scikit-learn models.

Invoked by `make train` or directly:

    python -m src.models.train_sklearn --model all --split all
    python -m src.models.train_sklearn --model rf --split cross_z_ini
    python -m src.models.train_sklearn --model rf --feature-set no_mass

For each (model, split) combination:
  1. Load features and labels from gold tables.
  2. Run GridSearchCV with PredefinedSplit (explicit val set, in-distribution).
  3. Fit the best pipeline on train only and tune the decision threshold on
     val (max F1), so differently class-weighted models are compared at
     their own operating point.
  4. Refit on the combined train+val set and evaluate on the test set:
     whole-sample metrics, the >=100-particle regime, and mass-binned AUC.
  5. Log parameters, metrics, and the fitted pipeline to MLflow.
  6. Save a bundle (pipeline + feature contract + threshold) to models/.

If lr, rf, and gbm are all trained in the same invocation, a soft-voting
ensemble is evaluated by averaging their refit pipelines (no extra fits).

GridSearchCV scoring: average_precision (PR-AUC). Chosen over accuracy and
F1 because it summarises the precision-recall tradeoff across all thresholds,
which is most informative for imbalanced classification (~81% spurious).
"""

from __future__ import annotations

import logging
import warnings
from typing import cast

import duckdb
import joblib
import mlflow
import numpy as np
import sklearn
from mlflow.sklearn import log_model as mlflow_sklearn_log_model
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline

from src.config import AppConfig, configure_logging, load_config
from src.db import get_connection
from src.gold.features import FEATURE_COLS, FEATURE_SETS
from src.models.common import (
    ALL_SPLITS,
    MODELS_DIR,
    build_arg_parser,
    log_final_metrics,
    resolve_selection,
    setup_mlflow,
)
from src.models.data import SplitArrays, load_split_data
from src.models.evaluate import compute_test_metrics, tune_threshold_max_f1
from src.models.sklearn_models import (
    ENSEMBLE_BASE_NAMES,
    MODEL_REGISTRY,
    ModelSpec,
    PrefitSoftVoting,
)

configure_logging()
log = logging.getLogger(__name__)

# Suppress sklearn parallel warning
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")

# mlflow.sklearn logs a generic warning that pickle/cloudpickle can execute
# arbitrary code on load and suggests the skops format. That risk is about
# loading untrusted artefacts; here every model is produced and consumed
# locally, so silence this specific logger to keep the training output clean.
logging.getLogger("mlflow.sklearn").setLevel(logging.ERROR)

_MASS_IDX = FEATURE_COLS.index("log10_m200")
_NPART_IDX = FEATURE_COLS.index("log10_npart")


class SplitData(SplitArrays):
    """SplitArrays extended with the PredefinedSplit fold array for GridSearchCV."""

    test_fold: np.ndarray


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def train_sklearn(
    cfg: AppConfig,
    model_names: list[str],
    split_names: list[str],
    feature_set: str = "full",
) -> None:
    """
    Train and evaluate scikit-learn models for the given models and splits.

    Parameters
    ----------
    cfg:
        Loaded application configuration.
    model_names:
        Model names to train (subset of MODEL_REGISTRY keys).
    split_names:
        Split names to train on (e.g. ['within_sim', 'cross_z_ini']).
    feature_set:
        Named feature subset from FEATURE_SETS. 'no_mass' is the ablation
        without mass-family features; the mass baseline requires 'full'.
    """
    feature_cols = FEATURE_SETS[feature_set]
    if "mass" in model_names and feature_set != "full":
        raise ValueError("The mass baseline needs the full feature set.")
    feature_idx = [FEATURE_COLS.index(c) for c in feature_cols]

    setup_mlflow(cfg)

    conn = get_connection(cfg.database_path)
    try:
        for split_name in split_names:
            log.info("=== Split: %s (feature set: %s) ===", split_name, feature_set)
            data = _load_split_data(conn, split_name)
            log.info(
                "  train=%d  val=%d  test=%d",
                len(data["y_train"]),
                len(data["y_val"]),
                len(data["y_test"]),
            )

            # Train base models, collecting refit pipelines for the ensemble.
            trained_base: dict[str, Pipeline] = {}
            for model_name in model_names:
                spec = MODEL_REGISTRY[model_name]()
                pipeline = _train_single_model(
                    spec, data, split_name, feature_set, feature_idx, feature_cols
                )
                trained_base[model_name] = pipeline

            # Evaluate the soft-voting ensemble if all base models are present.
            if all(name in trained_base for name in ENSEMBLE_BASE_NAMES):
                _evaluate_ensemble(
                    trained_base, data, split_name, feature_set, feature_idx, feature_cols
                )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Data loading (private)
# ---------------------------------------------------------------------------


def _load_split_data(conn: duckdb.DuckDBPyConnection, split_name: str) -> SplitData:
    """Load split arrays and add the PredefinedSplit fold array for GridSearchCV."""
    base = load_split_data(conn, split_name)
    # PredefinedSplit fold array: -1 = train, 0 = val.
    test_fold = np.concatenate(
        [
            np.full(len(base["y_train"]), -1),
            np.zeros(len(base["y_val"]), dtype=int),
        ]
    )
    return {**base, "test_fold": test_fold}


def _run_name(model_name: str, split_name: str, feature_set: str) -> str:
    suffix = "" if feature_set == "full" else f"_{feature_set}"
    return f"{model_name}{suffix}_{split_name}"


# ---------------------------------------------------------------------------
# Training helpers (private)
# ---------------------------------------------------------------------------


def _worker_init() -> None:
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module="sklearn.utils.parallel",
    )


def _train_single_model(
    spec: ModelSpec,
    data: SplitData,
    split_name: str,
    feature_set: str,
    feature_idx: list[int],
    feature_cols: list[str],
) -> Pipeline:
    """Grid search, threshold tuning on val, refit on train+val, evaluate on test."""
    run_name = _run_name(spec.name, split_name, feature_set)
    log.info("Training %s ...", run_name)

    # The mass baseline sees only log10_m200; everything else the feature set.
    model_idx = [_MASS_IDX] if spec.name == "mass" else feature_idx
    used_cols = ["log10_m200"] if spec.name == "mass" else feature_cols

    X_trainval = data["X_trainval"][:, model_idx]
    X_train = data["X_train"][:, model_idx]
    X_val = data["X_val"][:, model_idx]
    X_test = data["X_test"][:, model_idx]

    if spec.param_grid:
        grid_search = GridSearchCV(
            estimator=spec.pipeline,
            param_grid=spec.param_grid,
            scoring="average_precision",
            cv=PredefinedSplit(data["test_fold"]),
            refit=False,  # we refit manually on train+val below
            n_jobs=-1,
            verbose=1,
        )
        with joblib.parallel_config(backend="loky", initializer=_worker_init):
            _ = grid_search.fit(X_trainval, data["y_trainval"])
        best_params: dict[str, object] = grid_search.best_params_
        log.info("  Best params: %s", best_params)
        log.info("  Best val average_precision: %.4f", grid_search.best_score_)
    else:
        best_params = {}

    # Tune the decision threshold on val with a train-only fit, so the
    # threshold is chosen on data the model has not seen.
    train_only = cast(Pipeline, clone(spec.pipeline)).set_params(**best_params)
    _ = train_only.fit(X_train, data["y_train"])
    threshold = tune_threshold_max_f1(
        data["y_val"], train_only.predict_proba(X_val)[:, 1]
    )
    log.info("  Val-tuned threshold: %.3f", threshold)

    # Refit on full train+val with best hyperparameters. Let the forest use
    # all cores here — the grid search parallelised across candidates instead.
    # Only RF benefits: LogisticRegression also exposes n_jobs but deprecated
    # it in scikit-learn 1.8, so setting it there just emits a warning.
    best_pipeline = cast(Pipeline, clone(spec.pipeline)).set_params(**best_params)
    if spec.name == "rf":
        _ = best_pipeline.set_params(classifier__n_jobs=-1)
    _ = best_pipeline.fit(X_trainval, data["y_trainval"])

    metrics = _test_metrics(best_pipeline, data, X_test, threshold)

    _log_mlflow_run(
        run_name=run_name,
        params={
            **best_params,
            "split_name": split_name,
            "model": spec.name,
            "feature_set": "mass_only" if spec.name == "mass" else feature_set,
        },
        metrics=metrics,
        pipeline=best_pipeline,
    )

    _save_bundle(run_name, best_pipeline, used_cols, threshold, spec.name, split_name)
    return best_pipeline


def _evaluate_ensemble(
    trained_base: dict[str, Pipeline],
    data: SplitData,
    split_name: str,
    feature_set: str,
    feature_idx: list[int],
    feature_cols: list[str],
) -> None:
    """Average the refit base pipelines (soft voting) — no additional fits."""
    run_name = _run_name("ensemble", split_name, feature_set)
    log.info("Evaluating %s ...", run_name)

    ensemble = PrefitSoftVoting(
        [(name, trained_base[name]) for name in ENSEMBLE_BASE_NAMES]
    )

    X_test = data["X_test"][:, feature_idx]
    # The ensemble's threshold: tuned on val like the base models.
    X_val = data["X_val"][:, feature_idx]
    threshold = tune_threshold_max_f1(
        data["y_val"], ensemble.predict_proba(X_val)[:, 1]
    )
    metrics = _test_metrics(ensemble, data, X_test, threshold)

    with mlflow.start_run(run_name=run_name):
        _ = mlflow.log_params(
            {"split_name": split_name, "model": "ensemble", "voting": "soft"}
        )
        _ = mlflow.log_metrics(metrics)

    _save_bundle(run_name, ensemble, feature_cols, threshold, "ensemble", split_name)
    log_final_metrics(run_name, metrics)


def _test_metrics(
    model: Pipeline | PrefitSoftVoting,
    data: SplitData,
    X_test: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Full metric suite; mass columns come from the unsliced feature arrays."""
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    return compute_test_metrics(
        data["y_test"],
        y_pred_proba,
        log10_m200=data["X_test"][:, _MASS_IDX],
        log10_npart=data["X_test"][:, _NPART_IDX],
        threshold=threshold,
    )


# ---------------------------------------------------------------------------
# Persistence and logging
# ---------------------------------------------------------------------------


def _save_bundle(
    run_name: str,
    model: Pipeline | PrefitSoftVoting,
    feature_cols: list[str],
    threshold: float,
    model_name: str,
    split_name: str,
) -> None:
    """Persist the fitted model with its feature contract and threshold."""
    bundle = {
        "pipeline": model,
        "feature_cols": feature_cols,
        "threshold": threshold,
        "model": model_name,
        "split_name": split_name,
    }
    artefact_path = MODELS_DIR / f"{run_name}.joblib"
    _ = joblib.dump(bundle, artefact_path)
    log.info("  Saved to %s", artefact_path)


def _log_mlflow_run(
    run_name: str,
    params: dict[str, object],
    metrics: dict[str, float],
    pipeline: Pipeline,
) -> None:
    with mlflow.start_run(run_name=run_name):
        _ = mlflow.log_params(params)
        _ = mlflow.log_metrics(metrics)
        # Explicit requirements: mlflow's automatic inference can hit pip
        # resolution conflicts and is not needed for a local tracking store.
        _ = mlflow_sklearn_log_model(
            pipeline,
            name="model",
            pip_requirements=[f"scikit-learn=={sklearn.__version__}"],
        )

    log_final_metrics(run_name, metrics)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = build_arg_parser(
        "Train scikit-learn models for the spurious halo classifier.",
        list(MODEL_REGISTRY),
    )
    args = parser.parse_args()

    model_names = resolve_selection(cast(str, args.model), list(MODEL_REGISTRY))
    split_names = resolve_selection(cast(str, args.split), ALL_SPLITS)
    feature_set = cast(str, args.feature_set)
    if feature_set != "full":
        model_names = [m for m in model_names if m != "mass"]

    cfg = load_config()
    log.info("Database: %s", cfg.database_path)
    log.info("Models: %s", model_names)
    log.info("Splits: %s", split_names)
    log.info("Feature set: %s", feature_set)

    train_sklearn(cfg, model_names, split_names, feature_set)
    log.info("Training complete.")


if __name__ == "__main__":
    main()
