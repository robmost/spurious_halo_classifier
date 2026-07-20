"""
Tests for src/silver/filter_matches.py.
"""

from __future__ import annotations

import duckdb
import polars as pl

from src.db import write_table
from src.silver.filter_matches import filter_matches


def _setup_bronze_tables(conn: duckdb.DuckDBPyConnection) -> None:
    """
    WDM->CDM pairs:
        WDM 1 -> CDM 10 (merit 0.8) and CDM 11 (merit 0.3): best is 10
        WDM 2 -> CDM 12 (merit 0.05): below threshold -> unmatched
    CDM->WDM pairs:
        CDM 10 -> WDM 1 (merit 0.7): matched
    """
    wdm_cdm = pl.DataFrame(
        {
            "simulation_pair_id": ["z39_fixed"] * 3,
            "wdm_halo_id": [1, 1, 2],
            "wdm_npart": [500, 500, 200],
            "cdm_halo_id": [10, 11, 12],
            "cdm_npart": [520, 100, 210],
            "n_shared": [400, 50, 10],
            "merit": [0.8, 0.3, 0.05],
        }
    )
    write_table(conn, wdm_cdm, "bronze.wdm_cdm_matches")

    cdm_wdm = pl.DataFrame(
        {
            "simulation_pair_id": ["z39_fixed"],
            "cdm_halo_id": [10],
            "cdm_npart": [520],
            "wdm_halo_id": [1],
            "wdm_npart": [500],
            "n_shared": [400],
            "merit": [0.7],
        }
    )
    write_table(conn, cdm_wdm, "bronze.cdm_wdm_matches")


class TestFilterMatches:
    def test_one_row_per_wdm_halo_with_best_match(
        self, mem_conn: duckdb.DuckDBPyConnection
    ) -> None:
        _setup_bronze_tables(mem_conn)
        filter_matches(mem_conn, merit_threshold=0.1)
        df = mem_conn.execute(
            "SELECT * FROM silver.wdm_cdm_matches ORDER BY wdm_halo_id"
        ).pl()
        assert df["wdm_halo_id"].to_list() == [1, 2]
        assert df["best_cdm_halo_id"].to_list() == [10, None]
        assert df["has_cdm_counterpart"].to_list() == [True, False]

    def test_below_threshold_match_is_unmatched_with_null_best(
        self, mem_conn: duckdb.DuckDBPyConnection
    ) -> None:
        _setup_bronze_tables(mem_conn)
        filter_matches(mem_conn, merit_threshold=0.1)
        row = mem_conn.execute(
            "SELECT best_merit FROM silver.wdm_cdm_matches WHERE wdm_halo_id = 2"
        ).pl()
        assert row["best_merit"][0] is None

    def test_reverse_direction_table_built(self, mem_conn: duckdb.DuckDBPyConnection) -> None:
        _setup_bronze_tables(mem_conn)
        filter_matches(mem_conn, merit_threshold=0.1)
        df = mem_conn.execute("SELECT * FROM silver.cdm_wdm_matches").pl()
        assert df["cdm_halo_id"].to_list() == [10]
        assert df["best_wdm_halo_id"].to_list() == [1]
        assert df["has_wdm_counterpart"].to_list() == [True]

    def test_threshold_boundary_is_inclusive(self, mem_conn: duckdb.DuckDBPyConnection) -> None:
        _setup_bronze_tables(mem_conn)
        filter_matches(mem_conn, merit_threshold=0.05)
        row = mem_conn.execute(
            "SELECT has_cdm_counterpart FROM silver.wdm_cdm_matches WHERE wdm_halo_id = 2"
        ).pl()
        assert row["has_cdm_counterpart"][0] is True
