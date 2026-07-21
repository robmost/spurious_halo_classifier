"""
db.py: DuckDB connection and schema initialisation.

All modules that need a database connection import get_connection() from here.
Note that no table definitions live here, those are instead described in sql/schema/.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import polars as pl

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema namespaces
# ---------------------------------------------------------------------------

_SCHEMAS = ("bronze", "silver", "gold")


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def get_connection(database_path: Path, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """
    Open a DuckDB connection and ensure all schema namespaces exist.

    Parameters
    ----------
    database_path:
        Path to the .duckdb file. The parent directory must already exist.
    read_only:
        Open the database in read-only mode. Schema creation is skipped.
        Useful in notebooks that should not accidentally modify the database.

    Returns
    -------
    duckdb.DuckDBPyConnection
        An open connection. The caller is responsible for closing it.

    Raises
    ------
    FileNotFoundError
        If the parent directory of database_path does not exist.
    """
    if not database_path.parent.exists():
        raise FileNotFoundError(
            f"Database directory does not exist: '{database_path.parent}'."
            + " Must be created before calling get_connection()."
        )

    conn = duckdb.connect(str(database_path), read_only=read_only)

    if not read_only:
        create_schemas(conn)

    return conn


def log_row_counts(conn: duckdb.DuckDBPyConnection, tables: list[str], layer: str) -> None:
    """Log the row count for each table, grouped under a layer header."""
    log.info("--- %s layer row counts ---", layer)
    for table in tables:
        row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        log.info("  %-35s %d", table, row[0] if row is not None else 0)


def write_table(conn: duckdb.DuckDBPyConnection, df: pl.DataFrame, table: str) -> None:
    """Replace `table` (e.g. 'silver.halos') with the contents of `df`."""
    view = f"_write_{table.replace('.', '_')}"
    _ = conn.register(view, df)
    _ = conn.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM {view}")
    _ = conn.unregister(view)


def create_schemas(conn: duckdb.DuckDBPyConnection) -> None:
    """Create the bronze/silver/gold schema namespaces if they do not exist."""
    for schema in _SCHEMAS:
        _ = conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging

    from src.config import configure_logging, load_config

    configure_logging()
    log = logging.getLogger(__name__)

    cfg = load_config()
    if cfg.database_path.exists():
        cfg.database_path.unlink()
        log.info("Deleted %s", cfg.database_path)
    else:
        log.info("Nothing to delete: %s did not exist", cfg.database_path)
    log.info("Database reset complete. Run 'make bronze' to repopulate.")
