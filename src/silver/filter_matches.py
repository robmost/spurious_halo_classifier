"""
filter_matches.py: build best-match tables from the bronze crossmatch pairs.

Two tables are built, one per matching direction:

  - silver.wdm_cdm_matches: one row per WDM halo with its best CDM counterpart
    (by merit) above the threshold, and has_cdm_counterpart. Drives the primary
    is_spurious_cdm_match label.
  - silver.cdm_wdm_matches: the mirror image, one row per CDM halo with its
    best WDM counterpart. Used for the bijective (mutual best match) label
    diagnostic in gold.labels.

Haloes absent from bronze entirely (zero particle overlap with the other
cosmology) are not handled here; they appear as unmatched rows when
gold.labels left-joins against these tables.
"""

from __future__ import annotations

import logging

import duckdb

log = logging.getLogger(__name__)


def filter_matches(conn: duckdb.DuckDBPyConnection, merit_threshold: float) -> None:
    """
    Build silver.wdm_cdm_matches and silver.cdm_wdm_matches from bronze.

    Parameters
    ----------
    conn:
        Open DuckDB connection with bronze schema populated.
    merit_threshold:
        Minimum merit score for a counterpart to be considered a match.
        Sourced from config.yaml, not hardcoded here.
    """
    log.info("Building silver match tables (merit threshold: %.3f) ...", merit_threshold)

    _build_best_matches(
        conn,
        source="bronze.wdm_cdm_matches",
        target="silver.wdm_cdm_matches",
        primary="wdm_halo_id",
        counterpart="cdm_halo_id",
        flag="has_cdm_counterpart",
        merit_threshold=merit_threshold,
    )
    _build_best_matches(
        conn,
        source="bronze.cdm_wdm_matches",
        target="silver.cdm_wdm_matches",
        primary="cdm_halo_id",
        counterpart="wdm_halo_id",
        flag="has_wdm_counterpart",
        merit_threshold=merit_threshold,
    )


def _build_best_matches(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    target: str,
    primary: str,
    counterpart: str,
    flag: str,
    merit_threshold: float,
) -> None:
    """
    Reduce `source` to one row per primary halo: its best counterpart above
    the merit threshold (ties broken by counterpart id for determinism), or
    nulls with flag=FALSE when no counterpart clears the threshold.
    """
    _ = conn.execute(
        f"""
        CREATE OR REPLACE TABLE {target} AS
        WITH best AS (
            SELECT
                simulation_pair_id,
                {primary},
                {counterpart} AS best_{counterpart},
                merit AS best_merit,
                TRUE AS {flag}
            FROM {source}
            WHERE merit >= ?
            QUALIFY row_number() OVER (
                PARTITION BY simulation_pair_id, {primary}
                ORDER BY merit DESC, {counterpart}
            ) = 1
        )
        SELECT * FROM best
        UNION ALL
        SELECT
            a.simulation_pair_id,
            a.{primary},
            NULL::BIGINT AS best_{counterpart},
            NULL::DOUBLE AS best_merit,
            FALSE AS {flag}
        FROM (SELECT DISTINCT simulation_pair_id, {primary} FROM {source}) a
        LEFT JOIN best b USING (simulation_pair_id, {primary})
        WHERE b.{primary} IS NULL
        """,
        [merit_threshold],
    )

    row = conn.execute(
        f"SELECT COUNT(*), SUM(CASE WHEN {flag} THEN 1 ELSE 0 END) FROM {target}"
    ).fetchone()
    n_total, n_matched = (row[0], row[1] or 0) if row is not None else (0, 0)
    log.info(
        "%s: %d primary haloes (%d matched, %d unmatched)",
        target,
        n_total,
        n_matched,
        n_total - n_matched,
    )
