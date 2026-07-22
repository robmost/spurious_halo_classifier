"""
train_pytorch.py: training entrypoint for PyTorch MLP models.

Invoked by `make train` or directly:

    python -m src.models.train_pytorch --model all --split all
    python -m src.models.train_pytorch --model mlp_mask --split cross_z_ini

For each (model, split) combination:
  1. Load features and labels from gold tables.
  2. Standardise with training-set statistics and impute missing protohalo
     features at the training mean (zero after standardisation); mlp_mask
     additionally appends binary missingness indicators.
  3. Phase 1: train on the train split with BCEWithLogitsLoss, pos_weight for
     class imbalance, Adam, ReduceLROnPlateau, and early stopping on val
     loss. The best state (kept in memory) tunes the decision threshold on
     val (max F1).
  4. Phase 2: refit from scratch on train+val for the best epoch count
     (mirroring the sklearn refit), then evaluate on test: whole-sample
     metrics, the >=100-particle regime, and mass-binned AUC.
  5. Log parameters, metrics, and the model to MLflow.
  6. Save a bundle (state dict + scaler stats + feature contract +
     threshold) to models/, consumed by evaluate.load_mlp_model.

The full training set is ~1 MB, so all tensors live on the device and
batches are drawn by index - no DataLoader, no per-batch host-to-device
copies.

Device priority: MPS (Apple Silicon) -> CUDA -> CPU.
"""

from __future__ import annotations

import logging
from typing import TypedDict, cast

import mlflow
import numpy as np
import torch
import torch.nn as nn
from mlflow.pytorch import log_model as mlflow_pytorch_log_model

from src.config import AppConfig, configure_logging, load_config
from src.db import get_connection
from src.gold.features import FEATURE_COLS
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
from src.models.mlp import (
    ALL_MLP_NAMES,
    MLP,
    MLP_REGISTRY,
    MLPSpec,
    build_model,
    compute_scaler_stats,
    standardise_and_fill,
)

configure_logging(force=True)  # mlflow.pytorch configures the root logger on import
log = logging.getLogger(__name__)

# Silence mlflow.pytorch's pickle-safety notice: it warns about loading
# untrusted artefacts, but every model here is produced and loaded locally.
# (The .pt bundle we load for inference is saved separately, not via mlflow.)
logging.getLogger("mlflow.pytorch").setLevel(logging.ERROR)

# Training hyperparameters.
_LEARNING_RATE: float = 1e-3
_BATCH_SIZE: int = 256
_MAX_EPOCHS: int = 400
_PATIENCE: int = 30  # early stopping patience in epochs
_LR_PATIENCE: int = 15  # ReduceLROnPlateau patience in epochs
_LR_FACTOR: float = 0.5  # LR reduction factor on plateau

_MASS_IDX = FEATURE_COLS.index("log10_m200")
_NPART_IDX = FEATURE_COLS.index("log10_npart")


class TorchSplitData(TypedDict):
    """
    Preprocessed tensors ready for model training.

    Phase-1 tensors (X_train/X_val) are standardised with train-only
    statistics; phase-2 tensors (X_trainval/X_test) with train+val
    statistics, mirroring the sklearn pipelines whose imputer/scaler are
    refit on train+val. The bundle stores the train+val statistics.
    """

    X_train: torch.Tensor
    y_train: torch.Tensor
    X_val: torch.Tensor
    y_val: torch.Tensor
    X_trainval: torch.Tensor
    y_trainval: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor
    scaler_mean: np.ndarray  # train+val column means
    scaler_std: np.ndarray  # train+val column standard deviations


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def train_pytorch(
    cfg: AppConfig,
    model_names: list[str],
    split_names: list[str],
) -> None:
    """
    Train and evaluate PyTorch MLP models for the given models and splits.

    Parameters
    ----------
    cfg:
        Loaded application configuration.
    model_names:
        List of model names to train (e.g. ['mlp_impute', 'mlp_mask']).
    split_names:
        List of split names to train on (e.g. ['within_sim', 'cross_z_ini']).
    """
    setup_mlflow(cfg)

    device = _get_device()
    log.info("Device: %s", device)

    conn = get_connection(cfg.database_path)
    try:
        for split_name in split_names:
            log.info("=== Split: %s ===", split_name)
            numpy_data = load_split_data(conn, split_name)
            log.info(
                "  train=%d  val=%d  test=%d",
                len(numpy_data["y_train"]),
                len(numpy_data["y_val"]),
                len(numpy_data["y_test"]),
            )
            for model_name in model_names:
                spec = MLP_REGISTRY[model_name]()
                torch_data = _preprocess(numpy_data, spec, device)
                _train_single_model(spec, torch_data, numpy_data, split_name, device)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Preprocessing (private)
# ---------------------------------------------------------------------------


def _preprocess(data: SplitArrays, spec: MLPSpec, device: torch.device) -> TorchSplitData:
    """Standardise, impute, optionally mask; move everything to device once."""
    train_mean, train_std = compute_scaler_stats(data["X_train"])
    tv_mean, tv_std = compute_scaler_stats(data["X_trainval"])

    def _x(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(
            standardise_and_fill(X, mean, std, spec.use_mask)
        ).to(device)

    def _label(arr: np.ndarray) -> torch.Tensor:
        # BCEWithLogitsLoss requires float; y arrives as int8 from load_split_data.
        return torch.from_numpy(arr.astype(np.float32)).unsqueeze(1).to(device)

    return {
        "X_train": _x(data["X_train"], train_mean, train_std),
        "y_train": _label(data["y_train"]),
        "X_val": _x(data["X_val"], train_mean, train_std),
        "y_val": _label(data["y_val"]),
        "X_trainval": _x(data["X_trainval"], tv_mean, tv_std),
        "y_trainval": _label(data["y_trainval"]),
        "X_test": _x(data["X_test"], tv_mean, tv_std),
        "y_test": _label(data["y_test"]),
        "scaler_mean": tv_mean,
        "scaler_std": tv_std,
    }


# ---------------------------------------------------------------------------
# Training helpers (private)
# ---------------------------------------------------------------------------


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _compute_pos_weight(y_train: torch.Tensor) -> torch.Tensor:
    # pos_weight = n_genuine / n_spurious; equivalent to class_weight='balanced' in sklearn.
    n_spurious = float(y_train.sum())
    n_genuine = float(len(y_train) - n_spurious)
    return torch.tensor([n_genuine / n_spurious], dtype=torch.float32)


def _train_epoch(
    model: MLP,
    X: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.BCEWithLogitsLoss,
    optimiser: torch.optim.Adam,
) -> float:
    """One epoch over device-resident tensors in shuffled batches; mean loss."""
    _ = model.train()
    n = len(X)
    perm = torch.randperm(n, device=X.device)
    total_loss = 0.0
    for start in range(0, n, _BATCH_SIZE):
        idx = perm[start : start + _BATCH_SIZE]
        optimiser.zero_grad()
        loss = criterion(model(X[idx]), y[idx])
        loss.backward()
        _ = optimiser.step()
        total_loss += float(loss.item()) * len(idx)
    return total_loss / n


def _evaluate(
    model: MLP,
    X: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.BCEWithLogitsLoss,
) -> tuple[float, np.ndarray]:
    """Return (loss, y_pred_proba) without computing gradients."""
    _ = model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = float(criterion(logits, y).item())
        proba = torch.sigmoid(logits).cpu().numpy().ravel()
    return loss, proba


def _train_single_model(
    spec: MLPSpec,
    data: TorchSplitData,
    numpy_data: SplitArrays,
    split_name: str,
    device: torch.device,
) -> None:
    """Train one MLP variant, tune the threshold, refit, evaluate, and log."""
    run_name = f"{spec.name}_{split_name}"
    log.info("Training %s ...", run_name)
    n_features = len(FEATURE_COLS)

    # Phase 1: train on train split with early stopping to find best epoch.
    model = build_model(spec, n_features).to(device)
    pos_weight = _compute_pos_weight(data["y_train"]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.Adam(model.parameters(), lr=_LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, factor=_LR_FACTOR, patience=_LR_PATIENCE
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}
    patience_counter = 0

    for epoch in range(1, _MAX_EPOCHS + 1):
        train_loss = _train_epoch(model, data["X_train"], data["y_train"], criterion, optimiser)
        val_loss, _ = _evaluate(model, data["X_val"], data["y_val"], criterion)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            log.info(
                "  epoch %3d  train_loss=%.4f  val_loss=%.4f  best_epoch=%d",
                epoch,
                train_loss,
                val_loss,
                best_epoch,
            )

        if patience_counter >= _PATIENCE:
            log.info("  Early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
            break

    log.info("  Best val loss: %.4f at epoch %d", best_val_loss, best_epoch)

    # Tune the decision threshold on val predictions of the best phase-1 state.
    _ = model.load_state_dict(best_state)
    _, val_proba = _evaluate(model, data["X_val"], data["y_val"], criterion)
    threshold = tune_threshold_max_f1(numpy_data["y_val"], val_proba)
    log.info("  Val-tuned threshold: %.3f", threshold)

    # Phase 2: refit on train+val for best_epoch epochs, then evaluate on test.
    model_final = build_model(spec, n_features).to(device)
    pos_weight_tv = _compute_pos_weight(data["y_trainval"]).to(device)
    criterion_tv = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tv)
    optimiser_tv = torch.optim.Adam(model_final.parameters(), lr=_LEARNING_RATE)

    for _epoch in range(best_epoch):
        _ = _train_epoch(
            model_final, data["X_trainval"], data["y_trainval"], criterion_tv, optimiser_tv
        )

    _, y_pred_proba = _evaluate(model_final, data["X_test"], data["y_test"], criterion_tv)
    metrics = compute_test_metrics(
        numpy_data["y_test"],
        y_pred_proba,
        log10_m200=numpy_data["X_test"][:, _MASS_IDX],
        log10_npart=numpy_data["X_test"][:, _NPART_IDX],
        threshold=threshold,
    )

    params: dict[str, object] = {
        "split_name": split_name,
        "model": spec.name,
        "use_mask": spec.use_mask,
        "input_dim": spec.input_dim(n_features),
        "hidden_dims": str(spec.hidden_dims),
        "dropout": spec.dropout,
        "best_epoch": best_epoch,
        "lr": _LEARNING_RATE,
        "batch_size": _BATCH_SIZE,
    }
    with mlflow.start_run(run_name=run_name):
        _ = mlflow.log_params(params)
        _ = mlflow.log_metrics(metrics)
        # Explicit requirements: mlflow's automatic inference can hit pip
        # resolution conflicts and is not needed for a local tracking store.
        _ = mlflow_pytorch_log_model(
            model_final,
            name="model",
            pip_requirements=[f"torch=={torch.__version__}"],
        )

    _save_bundle(run_name, model_final, spec, data, threshold, split_name)
    log_final_metrics(run_name, metrics)


def _save_bundle(
    run_name: str,
    model_final: MLP,
    spec: MLPSpec,
    data: TorchSplitData,
    threshold: float,
    split_name: str,
) -> None:
    """Persist weights together with the preprocessing contract."""
    artefact_path = MODELS_DIR / f"{run_name}.pt"
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model_final.state_dict().items()},
            "feature_cols": FEATURE_COLS,
            "hidden_dims": spec.hidden_dims,
            "dropout": spec.dropout,
            "use_mask": spec.use_mask,
            "scaler_mean": torch.from_numpy(data["scaler_mean"]),
            "scaler_std": torch.from_numpy(data["scaler_std"]),
            "threshold": threshold,
            "model": spec.name,
            "split_name": split_name,
        },
        artefact_path,
    )
    log.info("  Saved to %s", artefact_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = build_arg_parser(
        "Train PyTorch MLP models for the spurious halo classifier.",
        ALL_MLP_NAMES,
    )
    args = parser.parse_args()

    if cast(str, args.feature_set) != "full":
        raise SystemExit("Feature-set ablations are implemented for the sklearn models only.")

    model_names = resolve_selection(cast(str, args.model), ALL_MLP_NAMES)
    split_names = resolve_selection(cast(str, args.split), ALL_SPLITS)

    cfg = load_config()
    log.info("Database: %s", cfg.database_path)
    log.info("Models:   %s", model_names)
    log.info("Splits:   %s", split_names)

    train_pytorch(cfg, model_names, split_names)
    log.info("Training complete.")


if __name__ == "__main__":
    main()
