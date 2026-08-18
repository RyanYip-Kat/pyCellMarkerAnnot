"""Tests for source resolution priority and parquet/TSV load dispatch."""

from __future__ import annotations

import shutil

import pytest

import cellmarkerannot.resources as resources
from cellmarkerannot._config import COLUMNS


def test_resolve_explicit_path(marker_tsv):
    assert resources.resolve_source("all_cell_marker", path=marker_tsv) == marker_tsv.resolve()


def test_resolve_explicit_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resources.resolve_source("all_cell_marker", path=tmp_path / "nope.txt")


def test_read_parquet_matches_tsv(marker_tsv, marker_parquet):
    from_tsv = resources.read_dataset("all_cell_marker", path=marker_tsv)
    from_parquet = resources.read_dataset("all_cell_marker", path=marker_parquet)
    assert list(from_tsv.columns) == list(COLUMNS)
    assert from_tsv.equals(from_parquet)


def test_resolve_env_override_parquet(marker_parquet, tmp_path, monkeypatch):
    dst = tmp_path / "mouse_cell_marker.parquet"
    shutil.copy(marker_parquet, dst)
    monkeypatch.setenv("CELLMARKERANNOT_DB_DIR", str(tmp_path))
    assert resources.resolve_source("mouse_cell_marker") == dst


def test_resolve_env_override_tsv(marker_tsv, tmp_path, monkeypatch):
    dst = tmp_path / "mouse_cell_marker.txt"
    shutil.copy(marker_tsv, dst)
    monkeypatch.setenv("CELLMARKERANNOT_DB_DIR", str(tmp_path))
    assert resources.resolve_source("mouse_cell_marker") == dst


def test_resolve_bundled_wins_over_project_db(tmp_path, monkeypatch):
    monkeypatch.delenv("CELLMARKERANNOT_DB_DIR", raising=False)
    parquet_dir = tmp_path / "bundled"
    tsv_dir = tmp_path / "project"
    for d in (parquet_dir, tsv_dir):
        d.mkdir()
    monkeypatch.setattr(resources._cfg, "DATA_DIR", parquet_dir)
    monkeypatch.setattr(resources._cfg, "DATABASE_DIR", tsv_dir)
    parquet_path = parquet_dir / "mouse_cell_marker.parquet"
    tsv_path = tsv_dir / "mouse_cell_marker.txt"
    parquet_path.touch()
    tsv_path.touch()
    assert resources.resolve_source("mouse_cell_marker") == parquet_path


def test_resolve_project_database_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("CELLMARKERANNOT_DB_DIR", raising=False)
    monkeypatch.setattr(resources._cfg, "DATA_DIR", tmp_path / "no_bundled")
    tsv_dir = tmp_path / "project"
    tsv_dir.mkdir()
    monkeypatch.setattr(resources._cfg, "DATABASE_DIR", tsv_dir)
    tsv_path = tsv_dir / "mouse_cell_marker.txt"
    tsv_path.touch()
    assert resources.resolve_source("mouse_cell_marker") == tsv_path


def test_resolve_missing_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("CELLMARKERANNOT_DB_DIR", raising=False)
    monkeypatch.setattr(resources._cfg, "DATA_DIR", tmp_path / "no_bundled")
    monkeypatch.setattr(resources._cfg, "DATABASE_DIR", tmp_path / "no_project")
    with pytest.raises(FileNotFoundError):
        resources.resolve_source("mouse_cell_marker")


def test_unknown_dataset_raises(marker_tsv):
    with pytest.raises(ValueError):
        resources.resolve_source("does_not_exist", path=marker_tsv)


def test_iter_sources_skips_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("CELLMARKERANNOT_DB_DIR", raising=False)
    monkeypatch.setattr(resources._cfg, "DATA_DIR", tmp_path / "no_bundled")
    monkeypatch.setattr(resources._cfg, "DATABASE_DIR", tmp_path / "no_project")
    assert list(resources.iter_sources()) == []
