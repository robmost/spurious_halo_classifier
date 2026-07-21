"""
evaluate.py: shared evaluation utilities for the spurious halo classifier.

Provides metric computation and plotting functions used by both train_sklearn.py
and train_pytorch.py, and imported directly by notebooks for post-hoc analysis.

Plotting functions follow the ax=None pattern: if an Axes is supplied the plot
is drawn onto it (for multi-panel notebook figures); if not, a new figure is
created and returned.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.gold.features import NULLABLE_FEATURES
from src.models.mlp import MLP, MLPPredictor
from src.models.sklearn_models import PrefitSoftVoting
from src.utils.plotting import apply_style

log = logging.getLogger(__name__)

# Class labels used on plot axes and confusion matrix displays.
_CLASS_LABELS: list[str] = ["Genuine", "Spurious"]


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def compute_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    Compute classification metrics at a given probability threshold.

    Reports metrics for both the spurious class (positive label = 1) and the
    genuine class (positive label = 0).

    NOTE: Genuine-class metrics matter most here: with ~81% spurious,
    a lazy classifier can score well on spurious metrics
    while completely ignoring the minority genuine class.

    Parameters
    ----------
    y_true:
        True binary labels (0 = genuine, 1 = spurious).
    y_pred_proba:
        Predicted probabilities for the spurious class (label 1).
    threshold:
        Decision threshold applied to y_pred_proba to obtain binary predictions.

    Returns
    -------
    dict[str, float]
        Metric names and values. Keys:
        test_average_precision, test_roc_auc,
        test_f1, test_precision, test_recall,
        test_f1_genuine, test_precision_genuine, test_recall_genuine.
    """
    y_pred = (y_pred_proba >= threshold).astype(int)

    return {
        "test_average_precision": float(average_precision_score(y_true, y_pred_proba)),
        "test_roc_auc": float(roc_auc_score(y_true, y_pred_proba)),
        "test_f1": float(f1_score(y_true, y_pred, zero_division=0)),  # pyright: ignore[reportArgumentType]
        "test_precision": float(precision_score(y_true, y_pred, zero_division=0)),  # pyright: ignore[reportArgumentType]
        "test_recall": float(recall_score(y_true, y_pred, zero_division=0)),  # pyright: ignore[reportArgumentType]
        "test_f1_genuine": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),  # pyright: ignore[reportArgumentType]
        "test_precision_genuine": float(
            precision_score(y_true, y_pred, pos_label=0, zero_division=0)  # pyright: ignore[reportArgumentType]
        ),
        "test_recall_genuine": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),  # pyright: ignore[reportArgumentType]
    }


def tune_threshold_max_f1(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    """
    Return the decision threshold that maximises spurious-class F1.

    Tuned on validation predictions so that different class_weight choices
    across models are compared at their own best operating point rather than
    a fixed 0.5.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    # precision/recall have one more entry than thresholds; drop the last.
    p, r = precision[:-1], recall[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return float(thresholds[int(np.argmax(f1))])


# Mass-bin edges (log10 M / h^-1 Msun) for the fixed-mass evaluation. The
# lowest bins are dominated by sub-100-particle haloes; the highest by the
# genuine population.
MASS_BIN_EDGES: np.ndarray = np.arange(8.0, 11.0, 0.5)

# log10(100): haloes below 100 particles are noise-dominated in AHF
# properties and ~97% spurious; metrics are reported separately above this.
_LOG10_NPART_FLOOR: float = 2.0


def mass_binned_auc(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    log10_m200: np.ndarray,
    edges: np.ndarray = MASS_BIN_EDGES,
    min_count: int = 50,
) -> dict[str, float]:
    """
    ROC-AUC within fixed mass bins — the mass-controlled view of performance.

    Within a narrow bin, mass carries almost no ranking information, so any
    AUC above 0.5 here measures signal beyond mass. Bins with fewer than
    min_count haloes or a single class are skipped.
    """
    out: dict[str, float] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (log10_m200 >= lo) & (log10_m200 < hi)
        if int(mask.sum()) < min_count or len(np.unique(y_true[mask])) < 2:
            continue
        out[f"test_auc_mass_{lo:.1f}-{hi:.1f}"] = float(
            roc_auc_score(y_true[mask], y_pred_proba[mask])
        )
    return out


def compute_test_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    log10_m200: np.ndarray,
    log10_npart: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """
    Full test-set metric suite logged for every model:

      - test_*: whole test set at the val-tuned threshold
      - test100_*: restricted to haloes with >= 100 particles, where AHF
        properties are trustworthy and the class balance is non-trivial
      - test_auc_mass_*: mass-binned AUC (signal beyond mass)
    """
    metrics = compute_metrics(y_true, y_pred_proba, threshold=threshold)
    metrics["val_tuned_threshold"] = threshold

    mask = log10_npart >= _LOG10_NPART_FLOOR
    if len(np.unique(y_true[mask])) == 2:
        regime = compute_metrics(y_true[mask], y_pred_proba[mask], threshold=threshold)
        metrics.update({f"test100_{k.removeprefix('test_')}": v for k, v in regime.items()})
        metrics["test100_prevalence"] = float(y_true[mask].mean())
        metrics["test100_n"] = float(mask.sum())

    metrics.update(mass_binned_auc(y_true, y_pred_proba, log10_m200))
    return metrics


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_pr_curve(
    y_true: np.ndarray,
    results: dict[str, np.ndarray],
    ax: Axes | None = None,
) -> Axes:
    """
    Plot precision-recall curves for one or more models on a single axes.

    Parameters
    ----------
    y_true:
        True binary labels (0 = genuine, 1 = spurious).
    results:
        Mapping of model name to predicted probabilities for the spurious class.
        Multiple models are overlaid using the project colour cycle.
    ax:
        Axes to draw on. If None, a new figure and axes are created.

    Returns
    -------
    Axes
        The axes containing the plot.
    """
    apply_style()
    if ax is None:
        _, ax = plt.subplots()

    # Baseline: a random classifier achieves precision = class prevalence.
    prevalence = float(y_true.mean())
    _ = ax.axhline(
        prevalence,
        linestyle="--",
        color="grey",
        linewidth=1.0,
        label=f"Random (AP = {prevalence:.2f})",
    )

    for model_name, y_pred_proba in results.items():
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        ap = average_precision_score(y_true, y_pred_proba)
        _ = ax.plot(recall, precision, label=f"{model_name} (AP = {ap:.3f})")

    _ = ax.set_xlabel("Recall")
    _ = ax.set_ylabel("Precision")
    _ = ax.set_xlim(0.0, 1.0)
    _ = ax.set_ylim(0.0, 1.05)
    _ = ax.legend()

    return ax


def plot_roc_curve(
    y_true: np.ndarray,
    results: dict[str, np.ndarray],
    ax: Axes | None = None,
) -> Axes:
    """
    Plot ROC curves for one or more models on a single axes.

    Parameters
    ----------
    y_true:
        True binary labels (0 = genuine, 1 = spurious).
    results:
        Mapping of model name to predicted probabilities for the spurious class.
        Multiple models are overlaid using the project colour cycle.
    ax:
        Axes to draw on. If None, a new figure and axes are created.

    Returns
    -------
    Axes
        The axes containing the plot.
    """
    apply_style()
    if ax is None:
        _, ax = plt.subplots()

    # Diagonal baseline: random classifier.
    _ = ax.plot(
        [0, 1], [0, 1], linestyle="--", color="grey", linewidth=1.0, label="Random (AUC = 0.50)"
    )

    for model_name, y_pred_proba in results.items():
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc = roc_auc_score(y_true, y_pred_proba)
        _ = ax.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.3f})")

    _ = ax.set_xlabel("False Positive Rate")
    _ = ax.set_ylabel("True Positive Rate")
    _ = ax.set_xlim(0.0, 1.0)
    _ = ax.set_ylim(0.0, 1.05)
    _ = ax.legend()

    return ax


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    ax: Axes | None = None,
) -> Axes:
    """
    Plot a normalised confusion matrix for a single model.

    Displays both raw counts and row-normalised percentages so absolute
    numbers and relative rates are visible simultaneously.

    Parameters
    ----------
    y_true:
        True binary labels (0 = genuine, 1 = spurious).
    y_pred:
        Predicted binary labels at the chosen threshold.
    model_name:
        Used as the axes title.
    ax:
        Axes to draw on. If None, a new figure and axes are created.

    Returns
    -------
    Axes
        The axes containing the plot.
    """
    apply_style()
    if ax is None:
        _, ax = plt.subplots()

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = confusion_matrix(y_true, y_pred, normalize="true")

    # Build annotation strings combining raw count and row-normalised percentage.
    # With text.usetex=True, '%' starts a TeX comment and must be escaped.
    percent_symbol = r"\%" if plt.rcParams.get("text.usetex", False) else "%"
    annotations: np.ndarray = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = 100.0 * cm_norm[i, j]
            annotations[i, j] = f"{cm[i, j]:,}\n({pct:.0f}{percent_symbol})"

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm_norm,
        display_labels=_CLASS_LABELS,
    )
    _ = disp.plot(ax=ax, colorbar=False, cmap="Blues", values_format="")

    # Overwrite the default cell text with the combined annotation.
    # disp.text_ is populated by disp.plot() above.
    # The None guard satisfies the type checker since
    # text_ is ndarray | None before plot() is called.
    if disp.text_ is not None:
        for text, annotation in zip(disp.text_.ravel(), annotations.ravel()):
            _ = text.set_text(annotation)

    _ = ax.set_title(model_name)

    return ax


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


@dataclass
class SklearnBundle:
    """A fitted sklearn model with its feature contract and tuned threshold."""

    pipeline: Pipeline | PrefitSoftVoting
    feature_cols: list[str]
    threshold: float
    model: str
    split_name: str

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities; X columns must match feature_cols."""
        if X.shape[1] != len(self.feature_cols):
            raise ValueError(
                f"Expected {len(self.feature_cols)} feature columns "
                + f"({self.feature_cols}), got {X.shape[1]}"
            )
        return self.pipeline.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Binary predictions at the val-tuned threshold."""
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def load_model(path: str | Path) -> SklearnBundle:
    """
    Load a saved sklearn model bundle from disk.

    Bundles are written by train_sklearn.py and contain the fitted pipeline,
    the feature columns it was trained on, and the val-tuned threshold.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    TypeError
        If the file is a legacy bare-pipeline artefact (retrain to fix).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: '{path}'")
    raw = joblib.load(path)
    if not isinstance(raw, dict) or "pipeline" not in raw:
        raise TypeError(
            f"'{path}' is a legacy artefact without a feature contract; "
            + "re-run `make train` to regenerate bundles."
        )
    bundle = SklearnBundle(**raw)
    log.info("Loaded model bundle from '%s'", path)
    return bundle


def load_mlp_model(
    path: str | Path,
    device: torch.device | None = None,
) -> MLPPredictor:
    """
    Load a saved MLP bundle and return a ready-to-use predictor.

    The bundle (written by train_pytorch.py) carries the architecture,
    weights, scaler statistics, feature contract, and tuned threshold, so
    the returned MLPPredictor accepts raw feature arrays directly.

    Raises
    ------
    FileNotFoundError
        If the bundle file does not exist.
    TypeError
        If the file is a legacy bare state dict (retrain to fix).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"MLP bundle not found: '{path}'")

    if device is None:
        device = torch.device("cpu")

    # Always unpickle onto CPU, then move only the network to the requested
    # device: the scaler statistics stay CPU-side (they are consumed as numpy
    # by the preprocessing), so nothing calls .numpy() on an accelerator tensor.
    # weights_only=True stays on — the bundle holds tensors plus primitives
    # (str/list/float/bool), all of which the safe unpickler supports.
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if "feature_cols" not in bundle:
        raise TypeError(
            f"'{path}' is a legacy state dict without a preprocessing contract; "
            + "re-run `make train` to regenerate bundles."
        )

    model = MLP(
        input_dim=len(bundle["feature_cols"])
        + (len(NULLABLE_FEATURES) if bundle["use_mask"] else 0),
        hidden_dims=bundle["hidden_dims"],
        dropout=bundle["dropout"],
    )
    _ = model.load_state_dict(bundle["state_dict"])
    _ = model.to(device)

    predictor = MLPPredictor(
        model=model,
        feature_cols=bundle["feature_cols"],
        scaler_mean=bundle["scaler_mean"].detach().cpu().numpy(),
        scaler_std=bundle["scaler_std"].detach().cpu().numpy(),
        use_mask=bundle["use_mask"],
        threshold=bundle["threshold"],
    )
    log.info("Loaded MLP bundle '%s' from '%s'", bundle.get("model", "?"), path)
    return predictor
