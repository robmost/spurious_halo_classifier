"""
Tests for src/models/evaluate.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.models.evaluate import (
    compute_metrics,
    compute_test_metrics,
    load_mlp_model,
    load_model,
    mass_binned_auc,
    tune_threshold_max_f1,
)


class TestComputeMetrics:
    def _binary_data(self) -> tuple[np.ndarray, np.ndarray]:
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.8, 0.9])
        return y_true, y_proba

    def test_returns_all_eight_keys(self) -> None:
        metrics = compute_metrics(*self._binary_data())
        assert set(metrics.keys()) == {
            "test_average_precision",
            "test_roc_auc",
            "test_f1",
            "test_precision",
            "test_recall",
            "test_f1_genuine",
            "test_precision_genuine",
            "test_recall_genuine",
        }

    def test_all_values_are_floats(self) -> None:
        for v in compute_metrics(*self._binary_data()).values():
            assert isinstance(v, float)

    def test_perfect_classifier_has_roc_auc_one(self) -> None:
        metrics = compute_metrics(*self._binary_data())
        assert metrics["test_roc_auc"] == pytest.approx(1.0)

    def test_roc_auc_within_unit_interval(self) -> None:
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=100)
        y_proba = rng.random(100)
        metrics = compute_metrics(y_true, y_proba)
        assert 0.0 <= metrics["test_roc_auc"] <= 1.0

    def test_threshold_controls_binary_predictions(self) -> None:
        # All spurious haloes have proba=0.4
        y_true = np.array([0, 1, 1, 1])
        y_proba = np.array([0.1, 0.4, 0.4, 0.4])
        # High threshold -> all predicted genuine -> spurious recall = 0
        metrics_high = compute_metrics(y_true, y_proba, threshold=0.5)
        # Low threshold -> all predicted spurious -> spurious recall = 1
        metrics_low = compute_metrics(y_true, y_proba, threshold=0.3)
        assert metrics_high["test_recall"] == pytest.approx(0.0)
        assert metrics_low["test_recall"] == pytest.approx(1.0)

    def test_genuine_metrics_use_pos_label_zero(self) -> None:
        # Perfect classifier for genuine class
        y_true = np.array([0, 0, 0, 1])
        y_proba = np.array([0.1, 0.1, 0.1, 0.9])
        metrics = compute_metrics(y_true, y_proba, threshold=0.5)
        assert metrics["test_recall_genuine"] == pytest.approx(1.0)
        assert metrics["test_precision_genuine"] == pytest.approx(1.0)


class TestTuneThreshold:
    def test_separable_data_gives_separating_threshold(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.8, 0.9])
        thr = tune_threshold_max_f1(y_true, y_proba)
        assert 0.2 < thr <= 0.8

    def test_returns_float(self) -> None:
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=200)
        y_proba = rng.random(200)
        assert isinstance(tune_threshold_max_f1(y_true, y_proba), float)


class TestMassBinnedAuc:
    def test_skips_sparse_and_single_class_bins(self) -> None:
        rng = np.random.default_rng(1)
        n = 200
        # All haloes in [9.0, 9.5); other bins empty.
        log10_m200 = rng.uniform(9.0, 9.5, size=n)
        y_true = rng.integers(0, 2, size=n)
        y_proba = rng.random(n)
        out = mass_binned_auc(y_true, y_proba, log10_m200)
        assert list(out.keys()) == ["test_auc_mass_9.0-9.5"]

    def test_perfect_in_bin_auc(self) -> None:
        n = 100
        log10_m200 = np.full(n, 8.2)
        y_true = np.array([0, 1] * (n // 2))
        y_proba = y_true.astype(float)
        out = mass_binned_auc(y_true, y_proba, log10_m200)
        assert out["test_auc_mass_8.0-8.5"] == pytest.approx(1.0)


class TestComputeTestMetrics:
    def test_regime_keys_present_when_both_classes_above_floor(self) -> None:
        rng = np.random.default_rng(2)
        n = 300
        y_true = rng.integers(0, 2, size=n)
        y_proba = rng.random(n)
        log10_m200 = rng.uniform(8.0, 10.5, size=n)
        log10_npart = log10_m200 - 7.0
        metrics = compute_test_metrics(y_true, y_proba, log10_m200, log10_npart, threshold=0.5)
        assert "test100_average_precision" in metrics
        assert "test100_prevalence" in metrics
        assert metrics["val_tuned_threshold"] == pytest.approx(0.5)

    def test_no_regime_keys_when_floor_leaves_one_class(self) -> None:
        n = 100
        y_true = np.concatenate([np.zeros(50, dtype=int), np.ones(50, dtype=int)])
        y_proba = np.linspace(0, 1, n)
        # Only spurious haloes above the 100-particle floor.
        log10_npart = np.where(y_true == 1, 2.5, 1.5)
        log10_m200 = log10_npart + 7.0
        metrics = compute_test_metrics(y_true, y_proba, log10_m200, log10_npart, threshold=0.5)
        assert "test100_average_precision" not in metrics


class TestLoadModel:
    def test_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            _ = load_model(tmp_path / "missing.joblib")


class TestLoadMlpModel:
    def test_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            _ = load_mlp_model(tmp_path / "missing.pt")


class TestBundleRoundTrips:
    def test_sklearn_bundle_round_trip(self, tmp_path: Path) -> None:
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        rng = np.random.default_rng(3)
        X = rng.random((50, 2))
        y = (X[:, 0] > 0.5).astype(int)
        pipeline = Pipeline([("clf", LogisticRegression())])
        _ = pipeline.fit(X, y)

        path = tmp_path / "toy.joblib"
        _ = joblib.dump(
            {
                "pipeline": pipeline,
                "feature_cols": ["a", "b"],
                "threshold": 0.4,
                "model": "toy",
                "split_name": "within_sim",
            },
            path,
        )
        bundle = load_model(path)
        assert bundle.feature_cols == ["a", "b"]
        assert bundle.threshold == pytest.approx(0.4)
        assert bundle.predict_proba(X).shape == (50, 2)
        with pytest.raises(ValueError, match="feature columns"):
            _ = bundle.predict_proba(X[:, :1])

    def test_legacy_sklearn_artefact_raises(self, tmp_path: Path) -> None:
        import joblib
        from sklearn.linear_model import LogisticRegression

        path = tmp_path / "legacy.joblib"
        _ = joblib.dump(LogisticRegression(), path)
        with pytest.raises(TypeError, match="legacy"):
            _ = load_model(path)

    def test_mlp_bundle_round_trip(self, tmp_path: Path) -> None:
        import torch

        from src.gold.features import FEATURE_COLS, NULLABLE_FEATURES
        from src.models.mlp import build_model, get_mlp

        n_features = len(FEATURE_COLS)
        spec = get_mlp("mlp_mask")
        model = build_model(spec, n_features)

        path = tmp_path / "toy.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "feature_cols": FEATURE_COLS,
                "hidden_dims": spec.hidden_dims,
                "dropout": spec.dropout,
                "use_mask": spec.use_mask,
                "scaler_mean": torch.zeros(n_features),
                "scaler_std": torch.ones(n_features),
                "threshold": 0.6,
                "model": spec.name,
                "split_name": "within_sim",
            },
            path,
        )
        predictor = load_mlp_model(path)
        assert predictor.threshold == pytest.approx(0.6)

        # Raw rows with NaN in a nullable feature must predict without error.
        rng = np.random.default_rng(4)
        X = rng.random((8, n_features))
        X[0, FEATURE_COLS.index(NULLABLE_FEATURES[0])] = np.nan
        proba = predictor.predict_proba(X)
        assert proba.shape == (8,)
        assert np.all((proba >= 0) & (proba <= 1))

    def test_mlp_bundle_predicts_on_accelerator(self, tmp_path: Path) -> None:
        """
        A bundle loaded onto an accelerator must still accept numpy input and
        return CPU numpy. Exercises MPS/CUDA where available; on CPU-only
        machines (including CI) this degrades to a second CPU round trip.
        """
        import torch

        from src.gold.features import FEATURE_COLS
        from src.models.mlp import build_model, get_mlp

        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        n_features = len(FEATURE_COLS)
        spec = get_mlp("mlp_impute")
        model = build_model(spec, n_features)

        path = tmp_path / "toy_device.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "feature_cols": FEATURE_COLS,
                "hidden_dims": spec.hidden_dims,
                "dropout": spec.dropout,
                "use_mask": spec.use_mask,
                "scaler_mean": torch.zeros(n_features),
                "scaler_std": torch.ones(n_features),
                "threshold": 0.5,
                "model": spec.name,
                "split_name": "within_sim",
            },
            path,
        )

        predictor = load_mlp_model(path, device=device)
        assert next(predictor.model.parameters()).device.type == device.type
        # Scaler stats must be CPU numpy regardless of the network's device.
        assert isinstance(predictor.scaler_mean, np.ndarray)

        rng = np.random.default_rng(5)
        proba = predictor.predict_proba(rng.random((4, n_features)))
        assert isinstance(proba, np.ndarray)
        assert proba.shape == (4,)
        assert np.all((proba >= 0) & (proba <= 1))
