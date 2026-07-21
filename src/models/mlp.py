"""
mlp.py: PyTorch MLP model definitions for the spurious halo classifier.

Both variants standardise inputs with training-set statistics and impute
missing protohalo features at the training mean (zero after standardisation):

  - mlp_impute:     Standardised, mean-imputed features. Input dimension matches
                    FEATURE_COLS exactly.

  - mlp_mask:       As mlp_impute, plus one binary indicator column per nullable
                    protohalo feature (sphericity_s, log10_m_hmm, a_hmm) flagging
                    where the value was imputed. Tests whether explicit
                    missingness signals improve genuine-class performance.

Architecture per hidden layer: Linear -> BatchNorm -> ReLU -> Dropout.
BatchNorm precedes ReLU (pre-activation normalisation) for training stability.
Output layer: single logit (no sigmoid) for use with BCEWithLogitsLoss.

MLPPredictor packages a trained network with its preprocessing statistics so
inference callers (notebooks, evaluate.load_mlp_model) never re-derive them.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import override

import numpy as np
import torch
import torch.nn as nn

# NULLABLE_FEATURES is re-exported here for existing importers; its canonical
# home is gold/features.py alongside the rest of the feature contract.
from src.gold.features import FEATURE_COLS, NULLABLE_FEATURES
from src.models.common import MODEL_RANDOM_STATE

log = logging.getLogger(__name__)

# Default hidden layer sizes. Applied to both variants.
_HIDDEN_DIMS: list[int] = [64, 32, 16]

# Default dropout probability applied after each hidden layer.
_DROPOUT: float = 0.3


# ---------------------------------------------------------------------------
# MLPSpec
# ---------------------------------------------------------------------------


@dataclass
class MLPSpec:
    """
    Container for an MLP variant name, architecture, and preprocessing flag.
    """

    name: str
    hidden_dims: list[int]
    dropout: float
    use_mask: bool  # if True, binary missingness indicators are appended to input

    def input_dim(self, n_features: int) -> int:
        """Network input width for a given number of raw feature columns."""
        return n_features + (len(NULLABLE_FEATURES) if self.use_mask else 0)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def standardise_and_fill(
    X: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    use_mask: bool,
    nullable_idx: list[int] | None = None,
) -> np.ndarray:
    """
    Standardise with the given (training-set) statistics, impute missing
    values at the training mean (zero after standardisation), and optionally
    append binary missingness indicators for the nullable protohalo features.

    The same function is used at train and inference time so the two can
    never drift.
    """
    if nullable_idx is None:
        nullable_idx = [FEATURE_COLS.index(f) for f in NULLABLE_FEATURES]

    isnan = np.isnan(X)
    X_std = ((X - mean) / std).astype(np.float32)
    X_std = np.where(isnan, 0.0, X_std)
    if use_mask:
        indicators = isnan[:, nullable_idx].astype(np.float32)
        return np.hstack([X_std, indicators])
    return X_std


def compute_scaler_stats(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NaN-aware column mean and standard deviation from the training set."""
    mean = np.nanmean(X_train, axis=0).astype(np.float32)
    std = np.nanstd(X_train, axis=0).astype(np.float32)
    std[std == 0.0] = 1.0
    return mean, std


# ---------------------------------------------------------------------------
# MLP network
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    """
    Fully connected MLP for binary spurious halo classification.

    Each hidden layer follows the pattern:
        Linear -> BatchNorm -> ReLU -> Dropout

    The output layer is a single linear unit with no activation.
    Use BCEWithLogitsLoss during training, which applies sigmoid internally
    for numerical stability.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        dropout: float = _DROPOUT,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        in_dim = input_dim

        for out_dim in hidden_dims:
            layers += [
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Dropout(p=dropout),
            ]
            in_dim = out_dim

        # Single logit output, with no sigmoid, as BCEWithLogitsLoss applies it.
        layers.append(nn.Linear(in_dim, 1))

        self.network: nn.Sequential = nn.Sequential(*layers)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ---------------------------------------------------------------------------
# Inference wrapper
# ---------------------------------------------------------------------------


class MLPPredictor:
    """
    A trained MLP bundled with its preprocessing contract.

    predict_proba accepts raw (unscaled, NaN-bearing) feature arrays in
    feature_cols order and applies the exact training-time preprocessing.
    """

    def __init__(
        self,
        model: MLP,
        feature_cols: list[str],
        scaler_mean: np.ndarray,
        scaler_std: np.ndarray,
        use_mask: bool,
        threshold: float = 0.5,
    ) -> None:
        self.model: MLP = model
        self.feature_cols: list[str] = feature_cols
        self.scaler_mean: np.ndarray = scaler_mean
        self.scaler_std: np.ndarray = scaler_std
        self.use_mask: bool = use_mask
        self.threshold: float = threshold
        self._nullable_idx: list[int] = [feature_cols.index(f) for f in NULLABLE_FEATURES]
        _ = self.model.eval()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Spurious-class probability for raw feature rows."""
        X_prep = standardise_and_fill(
            X, self.scaler_mean, self.scaler_std, self.use_mask, self._nullable_idx
        )
        # Follow the network onto whichever device it was loaded on (MPS/CUDA/
        # CPU), and always hand back CPU numpy: .numpy() fails on accelerators.
        device = next(self.model.parameters()).device
        with torch.no_grad():
            logits = self.model(torch.from_numpy(X_prep).to(device))
        return torch.sigmoid(logits).cpu().numpy().ravel()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def mlp_impute() -> MLPSpec:
    """Return MLPSpec for the plain mean-imputation variant (use_mask=False)."""
    return MLPSpec(
        name="mlp_impute",
        hidden_dims=_HIDDEN_DIMS,
        dropout=_DROPOUT,
        use_mask=False,
    )


def mlp_mask() -> MLPSpec:
    """Return MLPSpec for the missingness-indicator variant (use_mask=True)."""
    return MLPSpec(
        name="mlp_mask",
        hidden_dims=_HIDDEN_DIMS,
        dropout=_DROPOUT,
        use_mask=True,
    )


# Maps CLI model names to factory functions.
MLP_REGISTRY: dict[str, Callable[[], MLPSpec]] = {
    "mlp_impute": mlp_impute,
    "mlp_mask": mlp_mask,
}

# All registered MLP variant names. Imported by train_pytorch.py for CLI.
ALL_MLP_NAMES: list[str] = list(MLP_REGISTRY)


def get_mlp(name: str) -> MLPSpec:
    """Instantiate an MLPSpec by name; raises ValueError for unknown names."""
    if name not in MLP_REGISTRY:
        raise ValueError(f"Unknown MLP variant '{name}'. Valid options: {list(MLP_REGISTRY)}")
    return MLP_REGISTRY[name]()


def build_model(
    spec: MLPSpec, n_features: int, seed: int = MODEL_RANDOM_STATE
) -> MLP:
    """
    Instantiate and initialise an MLP from an MLPSpec.

    Weights are initialised with Kaiming uniform initialisation (He init),
    appropriate for ReLU activations. The seed is set before initialisation
    for reproducibility.
    """
    _ = torch.manual_seed(seed)
    model = MLP(
        input_dim=spec.input_dim(n_features),
        hidden_dims=spec.hidden_dims,
        dropout=spec.dropout,
    )
    # Apply Kaiming uniform init to all linear layers, zeros for biases.
    for module in model.modules():
        if isinstance(module, nn.Linear):
            _ = nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
            if module.bias is not None:  # pyright: ignore[reportUnnecessaryComparison]
                _ = nn.init.zeros_(module.bias)
    log.info(
        "Built MLP '%s': input_dim=%d, hidden_dims=%s, dropout=%.2f",
        spec.name,
        spec.input_dim(n_features),
        spec.hidden_dims,
        spec.dropout,
    )
    return model
