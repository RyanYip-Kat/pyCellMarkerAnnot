"""Tests for the TSV -> Parquet conversion pipeline (small synthetic data only)."""

from __future__ import annotations

import json
import shutil

import pytest

from cellmarkerannot import resources
from cellmarkerannot._config import SCHEMA_VERSION
from cellmarkerannot.build_db import build_all
from cellmarkerannot.io import read_database


def _make_source_dir(tmp_path, marker_tsv) -> tuple:
    """Create a fake source dir containing ``all_cell_marker.txt``."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src = src_dir / "all_cell_marker.txt"
    shutil.copy(marker_tsv, src)
    return src_dir, src


def test_build_roundtrip_and_manifest(tmp_path, marker_tsv):
    src_dir, src = _make_source_dir(tmp_path, marker_tsv)
    out_dir = tmp_path / "out"

    results = build_all(src_dir=src_dir, out_dir=out_dir, datasets=["all_cell_marker"])

    dst = out_dir / "all_cell_marker.parquet"
    assert dst.is_file()
    rec = results["all_cell_marker"]
    assert rec["rows"] == 3
    assert not rec.get("skipped", False)
    assert rec["bytes"] == dst.stat().st_size

    # manifest.json carries schema version + per-dataset rows.
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["datasets"]["all_cell_marker"]["rows"] == 3

    # Round-trip: parquet equals the cleaned source TSV.
    assert resources.read_parquet(dst).equals(read_database(src))


def test_build_skip_existing_and_overwrite(tmp_path, marker_tsv):
    src_dir, _ = _make_source_dir(tmp_path, marker_tsv)
    out_dir = tmp_path / "out"

    first = build_all(src_dir=src_dir, out_dir=out_dir, datasets=["all_cell_marker"], write_manifest=False)
    assert first["all_cell_marker"]["rows"] == 3

    second = build_all(src_dir=src_dir, out_dir=out_dir, datasets=["all_cell_marker"], write_manifest=False)
    assert second["all_cell_marker"]["skipped"] is True

    third = build_all(
        src_dir=src_dir, out_dir=out_dir, datasets=["all_cell_marker"],
        overwrite=True, write_manifest=False,
    )
    assert third["all_cell_marker"].get("skipped") is not True
    assert third["all_cell_marker"]["rows"] == 3


def test_build_missing_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_all(
            src_dir=tmp_path / "missing",
            out_dir=tmp_path / "out",
            datasets=["all_cell_marker"],
        )
