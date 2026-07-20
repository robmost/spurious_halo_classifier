"""
join_protohalos.py: build the silver.protohalos view over silver.halos and
bronze.protohalo_shapes.

Left-joins protohalo shape records onto the full halo catalogue. Halos with
no matching shape record (roughly 25 to 44% depending on simulation) are retained with
null shape columns and has_protohalo_data=False.

A view (not a table) because it adds only four columns to the largest table
in the database; materialising it would double the storage for no gain.

Coverage is limited by the extra requirements of a 10-snapshot minimum merger tree history
and the half-maximum-mass selection criteria applied when computing protohalo shapes
(see paper Section 3.2.2).
"""

from __future__ import annotations

import logging

import duckdb

log = logging.getLogger(__name__)


def join_protohalos(conn: duckdb.DuckDBPyConnection) -> None:
    """
    Create or replace the silver.protohalos view.

    Parameters
    ----------
    conn:
        Open DuckDB connection with bronze and silver.halos populated.
    """
    log.info("Building silver.protohalos view ...")

    # Databases built before this was a view have it as a table; drop that
    # so the view can take the name.
    _ = conn.execute("DROP TABLE IF EXISTS silver.protohalos")
    _ = conn.execute("""
        CREATE OR REPLACE VIEW silver.protohalos AS
        SELECT
            h.*,
            p.sphericity_s,
            p.a_hmm,
            p.m_hmm,
            p.sphericity_s IS NOT NULL AS has_protohalo_data
        FROM silver.halos h
        LEFT JOIN bronze.protohalo_shapes p
            ON h.halo_id = p.halo_id AND h.simulation_id = p.simulation_id
    """)

    row = conn.execute(
        "SELECT COUNT(*), SUM(CASE WHEN has_protohalo_data THEN 1 ELSE 0 END)"
        + " FROM silver.protohalos"
    ).fetchone()
    n_total, n_matched = (row[0], int(row[1] or 0)) if row is not None else (0, 0)
    log.info(
        "silver.protohalos: %d rows (%d with protohalo data, %d without, %.1f%% coverage)",
        n_total,
        n_matched,
        n_total - n_matched,
        100 * n_matched / n_total if n_total > 0 else 0.0,
    )
