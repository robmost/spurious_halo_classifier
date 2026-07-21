"""
sklearn_models.py: model definitions for the spurious halo classifier.

Each factory function returns a ModelSpec containing a configured sklearn
Pipeline and its hyperparameter grid for GridSearchCV. No training logic
lives here.

Registered models:

  - mass:  Mass-only baseline. Logistic regression on log10_m200 alone.
           Every other model's metrics should be read as the improvement
           over this zero-effort reference.

  - lr:    Logistic regression (elastic net). Interpretable baseline.
           Requires imputation and scaling because protohalo features are
           nullable and LR is sensitive to feature scale.

  - rf:    Random Forest. Fast to tune, provides Gini feature importances.
           Requires imputation; tree-based models are scale-invariant.

  - gbm:   HistGradientBoostingClassifier. Best expected performance on tabular
           data. Handles NaN natively, so no imputer is needed.

The soft-voting ensemble is assembled in train_sklearn.py from the already
refit base pipelines (PrefitSoftVoting below); it is not fit again.

Preprocessing is bundled into each Pipeline so that imputation and scaling
are never fit on val or test data - GridSearchCV refits the full pipeline
on the training fold only.

Nullable features (protohalo): sphericity_s, log10_m_hmm, a_hmm (see
NULLABLE_FEATURES in gold/features.py). All other features are guaranteed
non-null by the gold pipeline.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.models.common import MODEL_RANDOM_STATE


@dataclass
class ModelSpec:
    """
    Container for a model name, its pipeline, and its hyperparameter grid.

    Attributes
    ----------
    name:
        Short identifier used in MLflow run names and saved artefact filenames.
    pipeline:
        Fully configured sklearn Pipeline. Preprocessing (imputation, scaling)
        is included where required by the estimator.
    param_grid:
        Hyperparameter grid for GridSearchCV. Keys must match pipeline step
        names using the double-underscore convention (e.g. 'classifier__C').
    """

    name: str
    pipeline: Pipeline
    param_grid: Mapping[str, Sequence[object]]


# ---------------------------------------------------------------------------
# Model factory functions
# ---------------------------------------------------------------------------


def _select_first_column(X: np.ndarray) -> np.ndarray:
    """Reduce the input to its first column (module-level so joblib can pickle it)."""
    return X[:, [0]]


def mass_baseline() -> ModelSpec:
    """
    Mass-only reference model: logistic regression on a single feature.

    The training script feeds this model X sliced to log10_m200 only (the
    selector guards against wider input). No grid - the point is a fixed,
    zero-effort baseline that all other models are compared against.
    """
    pipeline = Pipeline(
        [
            ("select_mass", FunctionTransformer(_select_first_column)),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=MODEL_RANDOM_STATE)),
        ]
    )
    return ModelSpec(name="mass", pipeline=pipeline, param_grid={})


def logistic_regression() -> ModelSpec:
    """
    Logistic regression pipeline with imputation, scaling, and elastic net.

    The saga solver plus an explicit l1_ratio gives elastic net: l1_ratio=0.0
    is pure L2, 1.0 is pure L1, values between mix sparsity and shrinkage.
    (In scikit-learn >= 1.8 l1_ratio alone selects the penalty; the old
    penalty='elasticnet' argument is deprecated and no longer passed.)

    Imputation uses the column mean, which is appropriate for protohalo features
    whose missingness is not random (halos with no protohalo record are
    structurally different), so mean imputation is a deliberate simplification
    that keeps the model comparable to RF and GBM. SHAP analysis will reveal
    whether imputed features drive predictions.
    """
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    solver="saga",
                    l1_ratio=0.5,
                    max_iter=2000,
                    random_state=MODEL_RANDOM_STATE,
                ),
            ),
        ]
    )

    param_grid = {
        "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "classifier__l1_ratio": [0.0, 0.1, 0.5, 0.9, 1.0],
        "classifier__class_weight": [None, "balanced"],
    }

    return ModelSpec(name="lr", pipeline=pipeline, param_grid=param_grid)


def random_forest() -> ModelSpec:
    """
    Random Forest pipeline with mean imputation.

    No scaling needed, as tree-based models are scale-invariant. Imputation
    is required because RandomForestClassifier does not handle NaN natively.
    Cost-complexity pruning (ccp_alpha) is included in the grid to prevent
    individual trees from overfitting, particularly on the minority class.

    n_estimators is fixed at 500 rather than swept: performance is flat in
    tree count at this data size, and sweeping it tripled the search cost.
    The grid runs single-threaded per fit; the search parallelises across
    candidates instead (n_jobs=-1 on GridSearchCV in train_sklearn.py).
    """
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=500,
                    random_state=MODEL_RANDOM_STATE,
                ),
            ),
        ]
    )

    param_grid = {
        "classifier__max_depth": [None, 10, 20],
        "classifier__min_samples_leaf": [1, 5, 20],
        "classifier__max_features": ["sqrt", 0.5],
        "classifier__class_weight": [None, "balanced", "balanced_subsample"],
        "classifier__ccp_alpha": [0.0, 0.001, 0.01],
    }

    return ModelSpec(name="rf", pipeline=pipeline, param_grid=param_grid)


def gradient_boosted_trees() -> ModelSpec:
    """
    HistGradientBoostingClassifier pipeline.

    Handles NaN natively, so no imputer is needed. Faster and more memory-efficient
    than GradientBoostingClassifier at this dataset size.
    """
    pipeline = Pipeline(
        [
            (
                "classifier",
                HistGradientBoostingClassifier(
                    random_state=MODEL_RANDOM_STATE,
                ),
            ),
        ]
    )

    param_grid = {
        "classifier__max_iter": [100, 300],
        "classifier__max_depth": [None, 5, 10],
        "classifier__learning_rate": [0.05, 0.1, 0.2],
        "classifier__min_samples_leaf": [20, 50],
        "classifier__class_weight": [None, "balanced"],
    }

    return ModelSpec(name="gbm", pipeline=pipeline, param_grid=param_grid)


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------


class PrefitSoftVoting:
    """
    Soft-voting ensemble over already-fitted pipelines.

    VotingClassifier refits every base estimator, which would train each base
    model a third time for identical results. Soft voting is just the mean of
    predict_proba, so this wrapper averages the refit pipelines directly.
    Picklable via joblib like any fitted estimator.
    """

    def __init__(self, estimators: list[tuple[str, Pipeline]]) -> None:
        self.estimators: list[tuple[str, Pipeline]] = estimators

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probas = [pipeline.predict_proba(X) for _, pipeline in self.estimators]
        return np.mean(probas, axis=0)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# Maps CLI model names to factory functions. Order is training order; the
# ensemble additionally requires lr, rf, and gbm in the same invocation.
MODEL_REGISTRY: dict[str, Callable[[], ModelSpec]] = {
    "mass": mass_baseline,
    "lr": logistic_regression,
    "rf": random_forest,
    "gbm": gradient_boosted_trees,
}

# Base models combined into the soft-voting ensemble.
ENSEMBLE_BASE_NAMES: list[str] = ["lr", "rf", "gbm"]
