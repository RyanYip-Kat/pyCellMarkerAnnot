"""Real behavior tests for the implemented TSV reading / cleaning layer."""

from __future__ import annotations

from cellmarkerannot._config import COLUMNS
from cellmarkerannot.io import normalize_whitespace, read_database, strip_float_suffix


def test_read_database_column_order(marker_tsv):
    df = read_database(marker_tsv)
    assert list(df.columns) == list(COLUMNS)
    assert len(df) == 3


def test_read_database_strips_float_ids_and_fills_na(marker_tsv):
    df = read_database(marker_tsv)
    # ".0" suffixes stripped from float-like IDs.
    assert df.loc[0, "gene_id"] == "915"
    assert df.loc[0, "pmid"] == "12345"
    assert df.loc[0, "year"] == "2020"
    # Empty cells are NaN -> "".
    assert df.loc[1, "cellontology_id"] == ""
    assert df.loc[1, "gene_name"] == ""
    # Empty string preserved, non-empty untouched.
    assert df.loc[0, "method_details"] == ""
    assert df.loc[2, "method_details"] == "CelliD"


def test_read_database_strips_edge_whitespace(marker_tsv):
    df = read_database(marker_tsv)
    assert df.loc[2, "title"] == "LMD title"  # leading space stripped


def test_strip_float_suffix_only_numeric(marker_tsv):
    df = read_database(marker_tsv)
    result = strip_float_suffix(df)
    assert result["gene_id"].tolist() == ["915", "12515", "5175"]
    assert result["pmid"].tolist() == ["12345", "12346", "40670619"]


def test_normalize_whitespace_collapse(marker_tsv):
    df = read_database(marker_tsv)
    # Default cleaning strips edges only, preserving internal double spaces.
    assert df.loc[0, "title"] == "A  title"
    collapsed = normalize_whitespace(df, collapse=True)
    assert collapsed.loc[0, "title"] == "A title"
    # Original frame is not mutated.
    assert df.loc[0, "title"] == "A  title"
