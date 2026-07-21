"""
load_bronze.py: pipeline entrypoint for the bronze layer.

Invoked by `make bronze` as `python -m src.bronze.load_bronze`.

Loops over all simulations and crossmatch configs defined in config.yaml,
calls the three parsers (parse_ahf_halos, parse_matches, parse_protohalos), and writes the results
into the five bronze tables in the DuckDB database.

All tables are written through db.write_table.
"""

from __future__ import annotations

import logging

import duckdb
import polars as pl

from src.bronze.parse_ahf import parse_ahf_halos
from src.bronze.parse_matches import parse_matches
from src.bronze.parse_protohalos import parse_protohalos
from src.config import AppConfig, configure_logging, load_config
from src.db import get_connection, log_row_counts, write_table

configure_logging()
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def load_bronze(cfg: AppConfig) -> None:
    """
    Populate all five bronze tables from raw data files described in cfg.

    All tables are dropped and recreated on each run, bronze is idempotent
    (i.e. same output regardless of how many times it is run).

    Parameters
    ----------
    cfg:
        Loaded application configuration.
    """
    conn = get_connection(cfg.database_path)

    try:
        _load_simulations(conn, cfg)
        _load_ahf_halos(conn, cfg)
        _load_protohalo_shapes(conn, cfg)
        _load_wdm_cdm_matches(conn, cfg)
        _load_cdm_wdm_matches(conn, cfg)
        log_row_counts(conn, _BRONZE_TABLES, "Bronze")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Internal (private) loaders, one per bronze table
# ---------------------------------------------------------------------------


def _load_simulations(conn: duckdb.DuckDBPyConnection, cfg: AppConfig) -> None:
    """
    Build bronze.simulations from config metadata.
    """
    rows = [
        {
            "simulation_id": sim.id,
            "cosmology": sim.cosmology,
            "softening": sim.softening,
            "n_part_per_side": sim.n_part_per_side,
            "z_ini": sim.z_ini,
            "box_size_mpc_h": sim.box_size_mpc_h,
            "particle_mass_msun_h": sim.particle_mass_msun_h,
            "raw_file_path": str(sim.ahf_halos_dir),
        }
        for sim in cfg.simulations
    ]
    df = pl.DataFrame(
        rows,
        schema={
            "simulation_id": pl.String,
            "cosmology": pl.String,
            "softening": pl.String,
            "n_part_per_side": pl.Int32,
            "z_ini": pl.Float32,
            "box_size_mpc_h": pl.Float32,
            "particle_mass_msun_h": pl.Float32,
            "raw_file_path": pl.String,
        },
    )
    write_table(conn, df, "bronze.simulations")
    log.info("bronze.simulations: %d rows written", len(rows))


def _load_ahf_halos(conn: duckdb.DuckDBPyConnection, cfg: AppConfig) -> None:
    """
    Parse AHF halo catalogues for all simulations and write bronze.ahf_halos.
    """
    frames = []
    for sim in cfg.simulations:
        log.info("Parsing AHF halos for %s ...", sim.id)
        df = parse_ahf_halos(sim.ahf_halos_dir, sim.id)
        frames.append(df)
        log.info("  -> %d rows", len(df))
    combined = pl.concat(frames)
    write_table(conn, combined, "bronze.ahf_halos")


def _load_protohalo_shapes(conn: duckdb.DuckDBPyConnection, cfg: AppConfig) -> None:
    """
    Parse protohalo shape files for all simulations and write bronze.protohalo_shapes.
    """
    frames = []
    for sim in cfg.simulations:
        log.info("Parsing protohalo shapes for %s ...", sim.id)
        df = parse_protohalos(sim.sphericity_path, sim.id)
        frames.append(df)
        log.info("  -> %d rows", len(df))
    combined = pl.concat(frames)
    write_table(conn, combined, "bronze.protohalo_shapes")


def _load_wdm_cdm_matches(conn: duckdb.DuckDBPyConnection, cfg: AppConfig) -> None:
    """
    Parse WDM->CDM crossmatch files for all configs and write bronze.wdm_cdm_matches.
    """
    frames = []
    for cm in cfg.crossmatch:
        log.info("Parsing WDM->CDM crossmatch for %s ...", cm.id)
        df = parse_matches(cm.wdm_cdm_path, cm.id)
        frames.append(df)
        log.info("  -> %d rows", len(df))
    combined = pl.concat(frames)
    write_table(conn, combined, "bronze.wdm_cdm_matches")


def _load_cdm_wdm_matches(conn: duckdb.DuckDBPyConnection, cfg: AppConfig) -> None:
    """
    Parse CDM->WDM crossmatch files for all configs and write bronze.cdm_wdm_matches.

    In these files the primary halo is the CDM one, so the parser's generic
    primary/counterpart columns are swapped back to their physical meaning.
    """
    swap = {
        "wdm_halo_id": "cdm_halo_id",
        "wdm_npart": "cdm_npart",
        "cdm_halo_id": "wdm_halo_id",
        "cdm_npart": "wdm_npart",
    }
    frames = []
    for cm in cfg.crossmatch:
        log.info("Parsing CDM->WDM crossmatch for %s ...", cm.id)
        df = parse_matches(cm.cdm_wdm_path, cm.id).rename(swap)
        frames.append(df)
        log.info("  -> %d rows", len(df))
    combined = pl.concat(frames)
    write_table(conn, combined, "bronze.cdm_wdm_matches")


_BRONZE_TABLES = [
    "bronze.simulations",
    "bronze.ahf_halos",
    "bronze.protohalo_shapes",
    "bronze.wdm_cdm_matches",
    "bronze.cdm_wdm_matches",
]


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cfg = load_config()
    log.info("Database: %s", cfg.database_path)
    load_bronze(cfg)
    log.info("Bronze layer complete.")
