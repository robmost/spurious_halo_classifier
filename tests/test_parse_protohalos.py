"""
Tests for src/bronze/parse_protohalos.py.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import src.bronze.parse_protohalos as pp


def _write_store(path: Path) -> None:
    """Write a minimal fixed-format sphericity store like the real files."""
    df = pd.DataFrame(
        {
            "sphericity_halfmaxmass": [0.5, 0.3],
            "halfmaxmass": ["snap_056-z0.000", "snap_040-z1.000"],
            "mhalo_halfmaxmass": [1e9, 2e9],
            "partid_parttype_halfmaxmass": [b"blob1", b"blob2"],
        },
        index=pd.Index([101, 102]),
    )
    df.to_hdf(path, key="sphericity", format="fixed")


@pytest.fixture
def store_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(pp, "_CACHE_DIR", tmp_path / "cache")
    path = tmp_path / "sphericity.hdf5"
    _write_store(path)
    return path


class TestParseProtohalos:
    def test_raises_when_file_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            _ = pp.parse_protohalos(tmp_path / "nope.hdf5", "sim")

    def test_parses_expected_columns_and_rows(self, store_path: Path) -> None:
        df = pp.parse_protohalos(store_path, "wdm_sim")
        assert df.columns == [
            "simulation_id",
            "halo_id",
            "sphericity_s",
            "snap_hmm",
            "a_hmm",
            "m_hmm",
        ]
        assert df["halo_id"].to_list() == [101, 102]

    def test_halfmaxmass_parsed_into_snap_and_scale_factor(self, store_path: Path) -> None:
        df = pp.parse_protohalos(store_path, "wdm_sim")
        assert df["snap_hmm"].to_list() == [56, 40]
        assert df["a_hmm"].to_list() == pytest.approx([1.0, 0.5])

    def test_cache_written_and_reused(self, store_path: Path) -> None:
        first = pp.parse_protohalos(store_path, "wdm_sim")
        cache = pp._CACHE_DIR / "wdm_sim.parquet"  # pyright: ignore[reportPrivateUsage]
        assert cache.exists()
        # Corrupt the source; a fresh (cached) read must still succeed identically.
        store_path.unlink()
        _write_store(store_path)  # recreate so mtime check passes against old cache
        cache.touch()  # cache newer than source -> reused
        second = pp.parse_protohalos(store_path, "wdm_sim")
        assert first.equals(second)

    def test_stale_cache_invalidated(self, store_path: Path) -> None:
        _ = pp.parse_protohalos(store_path, "wdm_sim")
        cache = pp._CACHE_DIR / "wdm_sim.parquet"  # pyright: ignore[reportPrivateUsage]
        import os
        import time

        # Make the source newer than the cache: cache must be rebuilt.
        old = time.time() - 1000
        os.utime(cache, (old, old))
        df = pp.parse_protohalos(store_path, "wdm_sim")
        assert cache.stat().st_mtime > old
        assert len(df) == 2
