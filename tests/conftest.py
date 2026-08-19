"""Shared pytest fixtures: tiny synthetic CellMarker data (TSV + parquet) and lazy DB handles."""

from __future__ import annotations

import pandas as pd
import pytest

from cellmarkerannot._config import COLUMNS
from cellmarkerannot.db import CellMarkerDB

# Three 22-column rows exercising data-quality cases: float-like IDs (".0"),
# empty cells, and whitespace in titles (double internal space, leading space).
_RAW_ROWS: list[list[str]] = [
    # Human T cell: double internal space in title; empty method_details.
    ["Human", "Blood", "Blood", "UBERON_0000178", "Normal", "Lymphocyte", "T cell",
     "CL_0000084", "CD3D", "CD3D", "915.0", "protein_coding", "CD3d molecule",
     "P04234", "10x Genomics scRNA-seq", "Experiment", "12345.0", "A  title",
     "j", "2020.0", "GSE1", ""],
    # Mouse T cell: empty cellontology_id and gene_name.
    ["Mouse", "Blood", "Blood", "UBERON_0000178", "Normal", "Lymphocyte", "T cell",
     "", "Cd3d", "Cd3d", "12515.0", "protein_coding", "", "Q6YHK3", "scRNA-seq",
     "Experiment", "12346.0", "Another title", "j", "2021.0", "GSE2", ""],
    # Human endothelial cell: leading space in title; method_details filled.
    ["Human", "Adipose tissue", "Adipose tissue", "UBERON_0001013", "Normal",
     "Endothelial cell", "Endothelial cell", "CL_0000115", "PECAM1", "PECAM1",
     "5175.0", "protein_coding", "platelet and endothelial cell adhesion molecule 1",
     "P16284", "FACS", "Method", "40670619.0", " LMD title",
     "communications biology", "2025.0", "Figshare_40670619", "CelliD"],
]


@pytest.fixture
def marker_tsv(tmp_path):
    """A tiny CellMarker TSV (raw rows with ".0" / empties / whitespace)."""
    path = tmp_path / "tiny_cell_marker.txt"
    pd.DataFrame(_RAW_ROWS, columns=COLUMNS).to_csv(path, sep="\t", index=False)
    return path


@pytest.fixture
def marker_parquet(tmp_path):
    """The same rows written as Parquet (raw values), exercising the parquet cleaning path."""
    path = tmp_path / "tiny_cell_marker.parquet"
    pd.DataFrame(_RAW_ROWS, columns=COLUMNS).to_parquet(path, index=False)
    return path


@pytest.fixture
def db(marker_tsv):
    """A lazy CellMarkerDB pointing at the synthetic TSV (no load is triggered)."""
    return CellMarkerDB(path=marker_tsv)


@pytest.fixture
def db_parquet(marker_parquet):
    """A lazy CellMarkerDB pointing at the synthetic parquet (no load is triggered)."""
    return CellMarkerDB(path=marker_parquet)


def _row(species, tclass, ttype, cell, marker, source):
    """One 22-column CellMarker row (scoring fixture)."""
    return [
        species, tclass, ttype, "", "Normal", cell, cell, "", marker, marker, "",
        "", "", "", "", source, "", "", "", "", "", "",
    ]


# Human/Blood scoring scope. Most markers are Experiment / Single-cell
# sequencing (the DEFAULT_MARKER_SOURCES set), so the default-filtered scope has
# a rich structure: a shared marker (HLA-DRA in T+B, giving idf=1/log3), a
# multi-source marker (CD2 Single-cell + Review -> max evidence 0.8), and a
# marker absent from the adata var_names (NOT_IN_VDATA). A few markers are
# Method/Company/Review-only (PTPRC, BANK1, KLRF1, S100A8) and are EXCLUDED by
# default — used to test source filtering. The Mouse row tests species scope.
_SCORING_ROWS = [
    # T cell (Blood/Blood)
    _row("Human", "Blood", "Blood", "T cell", "CD3D", "Experiment"),
    _row("Human", "Blood", "Blood", "T cell", "CD3E", "Single-cell sequencing"),
    _row("Human", "Blood", "Blood", "T cell", "IL7R", "Experiment"),
    _row("Human", "Blood", "Blood", "T cell", "LCK", "Single-cell sequencing"),
    _row("Human", "Blood", "Blood", "T cell", "CD2", "Single-cell sequencing"),
    _row("Human", "Blood", "Blood", "T cell", "CD2", "Review"),
    _row("Human", "Blood", "Blood", "T cell", "HLA-DRA", "Experiment"),
    _row("Human", "Blood", "Blood", "T cell", "NOT_IN_VDATA", "Experiment"),
    _row("Human", "Blood", "Blood", "T cell", "PTPRC", "Method"),  # excluded by default
    # B cell (Blood/Blood)
    _row("Human", "Blood", "Blood", "B cell", "CD19", "Experiment"),
    _row("Human", "Blood", "Blood", "B cell", "MS4A1", "Single-cell sequencing"),
    _row("Human", "Blood", "Blood", "B cell", "CD79A", "Single-cell sequencing"),
    _row("Human", "Blood", "Blood", "B cell", "HLA-DRA", "Single-cell sequencing"),
    _row("Human", "Blood", "Blood", "B cell", "BANK1", "Method"),  # excluded
    # NK cell (Blood/Blood)
    _row("Human", "Blood", "Blood", "NK cell", "NKG7", "Experiment"),
    _row("Human", "Blood", "Blood", "NK cell", "GNLY", "Experiment"),
    _row("Human", "Blood", "Blood", "NK cell", "KLRD1", "Single-cell sequencing"),
    _row("Human", "Blood", "Blood", "NK cell", "KLRF1", "Company"),  # excluded
    # Monocyte (Blood/Blood)
    _row("Human", "Blood", "Blood", "Monocyte", "CD14", "Experiment"),
    _row("Human", "Blood", "Blood", "Monocyte", "LYZ", "Single-cell sequencing"),
    _row("Human", "Blood", "Blood", "Monocyte", "FCGR3A", "Experiment"),
    _row("Human", "Blood", "Blood", "Monocyte", "S100A8", "Method"),  # excluded
    # CD8+ T cell: tissue_class=Blood but tissue_type=Cord blood -> tissue_type-only
    # scoping means tissue="Blood" excludes it, while tissue="cord blood" matches it.
    _row("Human", "Blood", "Cord blood", "CD8+ T cell", "CD8A", "Experiment"),
    # Cross-species row (tests species restriction)
    _row("Mouse", "Bone marrow", "Bone marrow", "T cell", "Cd3d", "Experiment"),
]


@pytest.fixture
def scoring_db(tmp_path):
    """A small realistic CellMarkerDB for scoring tests (Human/Blood + one Mouse row)."""
    path = tmp_path / "scoring.txt"
    pd.DataFrame(_SCORING_ROWS, columns=COLUMNS).to_csv(path, sep="\t", index=False)
    return CellMarkerDB(path=path)
