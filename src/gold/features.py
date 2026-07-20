"""
gold/features.py: build gold.features from silver tables.

Computes all ML-facing features. Three sources:

  - AHF catalogue features:  derived algebraically from silver.halos columns.
  - Protohalo features:      sphericity_s, log10_m_hmm, a_hmm from silver.protohalos.
                             Use null where has_protohalo_data is False.
  - Spatial features:        nearest-neighbour distance and neighbour count, computed
                             per simulation using a periodic KD-tree (scipy.spatial.KDTree).

All haloes (WDM and CDM) are included. Label filtering happens at train time.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import polars as pl
from scipy.spatial import KDTree

from src.config import AppConfig
from src.db import write_table

log = logging.getLogger(__name__)

# Column groups written to gold.features. FEATURE_COLS is the model input
# contract: model code and notebooks import it, and saved artefacts record it.
_KEY_COLS = [
    "halo_id",
    "simulation_id",
    "cosmology",
    "softening",
    "z_ini",
    "n_part_per_side",
]

FEATURE_COLS = [
    "log10_m200",
    "log10_npart",
    "v_disp_sigv",
    "concentration_cNFW",
    "spin_bullock",
    "axis_ratio_b_over_a",
    "axis_ratio_c_over_a",
    "sphericity_s",
    "log10_m_hmm",
    "a_hmm",
    "dist_nearest_neighbour_mpc_h",
    "count_neighbours_within_radius_mpc_h",
]

# Absolute box positions are kept for EDA but are NOT model features: all
# simulations share initial-condition phases, so the cosmic web sits at the
# same location in every run and positions leak label information across the
# "independent" cross-simulation test sets (a position-only predictor
# transfers with AUC ~0.7). The relational spatial features above capture
# environment without that leak.
CONTEXT_COLS = [
    "x_norm",
    "y_norm",
    "z_norm",
]

# Protohalo-derived features; null where has_protohalo_data is False. All
# other features are guaranteed non-null by the gold pipeline.
NULLABLE_FEATURES = [
    "sphericity_s",
    "log10_m_hmm",
    "a_hmm",
]

# Mass-family features (log10_npart is exactly log10_m200 - 7 in these
# uniform-resolution runs; log10_m_hmm is strongly mass-correlated).
MASS_FEATURES = [
    "log10_m200",
    "log10_npart",
    "log10_m_hmm",
]

# Named feature subsets for training. 'no_mass' is the ablation that asks how
# far kinematics, shape, and environment go without any mass information.
FEATURE_SETS: dict[str, list[str]] = {
    "full": FEATURE_COLS,
    "no_mass": [c for c in FEATURE_COLS if c not in MASS_FEATURES],
}


def build_features(conn: duckdb.DuckDBPyConnection, cfg: AppConfig) -> None:
    """
    Build gold.features from silver.protohalos.

    Writes results to gold.features, replacing any existing table.

    Parameters
    ----------
    conn:
        Open DuckDB connection with silver schema populated.
    cfg:
        Loaded application configuration.
    """
    log.info("Building gold.features ...")

    # silver.protohalos contains all silver.halos columns plus protohalo
    # shape columns (null where has_protohalo_data is False).
    df: pl.DataFrame = conn.execute("SELECT * FROM silver.protohalos").pl()

    df = _compute_ahf_features(df)
    spatial = _compute_spatial_features(df, cfg.gold.spatial_features.neighbour_radius_mpc_h)
    df = df.join(spatial, on=["halo_id", "simulation_id"], how="left")

    features = df.select(_KEY_COLS + FEATURE_COLS + CONTEXT_COLS)

    write_table(conn, features, "gold.features")

    log.info(
        "gold.features: %d rows, %d feature columns",
        len(features),
        len(FEATURE_COLS),
    )
    n_null_sphericity = int(features["sphericity_s"].is_null().sum())
    log.info(
        "  sphericity_s null (no protohalo data): %d / %d (%.1f%%)",
        n_null_sphericity,
        len(features),
        100 * n_null_sphericity / len(features) if len(features) > 0 else 0.0,
    )


# ---------------------------------------------------------------------------
# Internal (private) helpers
# ---------------------------------------------------------------------------


def _compute_ahf_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        # Mass and particle count on log scale.
        pl.col("m_halo_msun_h").log(base=10).alias("log10_m200"),
        pl.col("n_particles").cast(pl.Float64).log(base=10).alias("log10_npart"),
        # Positions normalised by box size. Positions are in h^-1 kpc,
        # box_size_mpc_h is in h^-1 Mpc. Multiply by 1000 to match units.
        (pl.col("x_kpc_h") / (pl.col("box_size_mpc_h") * 1000)).alias("x_norm"),
        (pl.col("y_kpc_h") / (pl.col("box_size_mpc_h") * 1000)).alias("y_norm"),
        (pl.col("z_kpc_h") / (pl.col("box_size_mpc_h") * 1000)).alias("z_norm"),
        # Kinematic and structural properties. The column names match silver directly.
        pl.col("sigma_v_km_s").alias("v_disp_sigv"),
        pl.col("c_nfw").alias("concentration_cNFW"),
        pl.col("spin_bullock"),
        # Axis ratios are already b/a and c/a in silver.
        pl.col("axis_ratio_b").alias("axis_ratio_b_over_a"),
        pl.col("axis_ratio_c").alias("axis_ratio_c_over_a"),
        # Protohalo features: null where has_protohalo_data is False.
        pl.col("sphericity_s"),
        pl.col("m_hmm").log(base=10).alias("log10_m_hmm"),
        pl.col("a_hmm"),
    )


def _compute_spatial_features(
    df: pl.DataFrame,
    neighbour_radius_mpc_h: float,
) -> pl.DataFrame:
    """
    Compute nearest-neighbour distance and count using one periodic KD-tree per simulation.
    """
    results: list[pl.DataFrame] = []

    for (sim_id,), group in df.group_by(["simulation_id"], maintain_order=False):
        sim_id = str(sim_id)
        box_size: float = float(group["box_size_mpc_h"][0])

        # Convert positions from h^-1 kpc to h^-1 Mpc for the spatial computation.
        positions = np.column_stack(
            [
                group["x_kpc_h"].to_numpy() / 1000.0,
                group["y_kpc_h"].to_numpy() / 1000.0,
                group["z_kpc_h"].to_numpy() / 1000.0,
            ]
        )

        # boxsize enables periodic boundary conditions
        tree = KDTree(positions, boxsize=box_size)

        # k=2: as the first result is the point itself (distance 0), we take the second.
        dists, _ = tree.query(positions, k=2, workers=-1)
        dist_nn: np.ndarray = dists[:, 1]

        # return_length=True returns the count directly, avoiding large list allocation.
        # Subtract 1 to exclude the query point itself.
        counts_raw = tree.query_ball_point(
            positions,
            r=neighbour_radius_mpc_h,
            return_length=True,
            workers=-1,
        )
        count_within: np.ndarray = np.asarray(counts_raw) - 1

        results.append(
            pl.DataFrame(
                {
                    "halo_id": group["halo_id"],
                    "simulation_id": group["simulation_id"],
                    "dist_nearest_neighbour_mpc_h": dist_nn,
                    "count_neighbours_within_radius_mpc_h": count_within,
                }
            )
        )

        log.info("  Spatial features computed for simulation '%s': %d haloes", sim_id, len(group))

    return pl.concat(results, how="diagonal")
