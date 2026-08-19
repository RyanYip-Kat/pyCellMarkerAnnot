"""Tests for per-cell cell-type scoring (overlap / weighted / ssgsea)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import anndata as ad

from cellmarkerannot import SCORE_METHODS, annotate_cells, score_cell_types, score_cells
from cellmarkerannot._config import MARKER_SOURCES
from cellmarkerannot._scoring import build_marker_matrices, minmax_rows

# Markers present in the synthetic adata var_names (NOT_IN_VDATA is in the DB
# but deliberately absent from var_names to exercise the skip path).
MARKERS = [
    "CD3D", "CD3E", "IL7R", "LCK", "CD2", "HLA-DRA",
    "CD19", "MS4A1", "CD79A", "CD8A", "NKG7", "GNLY", "KLRD1",
    "CD14", "LYZ", "FCGR3A",
]
DECOYS = [
    "GAPDH", "ACTB", "MALAT1", "B2M", "EEF1A1", "RPLP0", "TUBB", "LDHA",
    "PGK1", "TPM1", "SRGN", "HBB", "PPBP", "FGFBP2", "SLC25A3",
]
GENES = MARKERS + DECOYS

IDF_SINGLE = 1.0 / np.log1p(1.0)  # markers in exactly one cell type
IDF_HLA = 1.0 / np.log1p(2.0)     # HLA-DRA is in T + B


def _cell(values: dict[str, float]) -> np.ndarray:
    row = np.zeros(len(GENES), dtype=np.float32)
    for g, v in values.items():
        row[GENES.index(g)] = v
    return row


def _make_adata():
    rows = []
    for _ in range(5):  # T cell
        rows.append(_cell({"CD3D": 10, "CD3E": 8, "IL7R": 6, "LCK": 5, "CD2": 4,
                           "HLA-DRA": 3, "GAPDH": 20, "ACTB": 15}))
    for _ in range(5):  # B cell
        rows.append(_cell({"CD19": 10, "MS4A1": 8, "CD79A": 5, "HLA-DRA": 4,
                           "GAPDH": 20, "ACTB": 15}))
    for _ in range(5):  # NK cell
        rows.append(_cell({"NKG7": 12, "GNLY": 10, "KLRD1": 8, "GAPDH": 20, "ACTB": 15}))
    for _ in range(4):  # Monocyte
        rows.append(_cell({"CD14": 10, "LYZ": 9, "FCGR3A": 5, "GAPDH": 20, "ACTB": 15}))
    rows.append(_cell({"GAPDH": 20, "ACTB": 15}))  # empty cell: no markers expressed
    x = sp.csr_matrix(np.asarray(rows, dtype=np.float32))
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(len(rows))])
    var = pd.DataFrame(index=pd.Index(GENES))
    return ad.AnnData(x, obs=obs, var=var)


@pytest.fixture
def adata():
    return _make_adata()


# --- pure-Python hits-only SSGSEA reference -----------------------------------

def _ref_ssgsea_cell(expr: np.ndarray, membership: np.ndarray, p: float = 0.25) -> np.ndarray:
    """Reference ssGSEA for one cell. ``expr`` (G,), ``membership`` (G, C)."""
    mask = expr > 0
    e = expr[mask]
    m = membership[mask]
    order = np.argsort(e)  # ascending expression
    ranks = np.arange(1, len(e) + 1, dtype=float)
    es = np.zeros(m.shape[1])
    for c in range(m.shape[1]):
        hit = m[:, c].astype(bool)
        hits = [i for i in order if hit[i]]
        nh = len(hits)
        if nh == 0:
            continue
        z = float(np.sum(ranks[hits] ** p))
        run = 0.0
        tcnt = 0
        best = 0.0
        for pos in range(1, len(e) + 1):  # descending walk
            g = order[len(e) - pos]
            if hit[g]:
                tcnt += 1
                run += ranks[g] ** p
                denom = len(e) - nh
                miss = (pos - tcnt) / denom if denom > 0 else 0.0
                best = max(best, run / z - miss)
        es[c] = best
    return es


# --- basic API ----------------------------------------------------------------

def test_score_methods():
    assert set(SCORE_METHODS) == {"overlap", "weighted", "ssgsea"}


def test_unknown_method_raises(adata, scoring_db):
    with pytest.raises(ValueError):
        score_cells(adata, scoring_db, method="nope", species="Human", tissue="Blood")


def test_score_cell_types_overlap(scoring_db):
    res = score_cell_types(
        ["CD3D", "CD3E", "IL7R", "CD19"], scoring_db,
        species="Human", tissue="Blood", method="overlap",
    )
    assert res.loc["T cell", "n_overlap"] == 3
    assert res.loc["B cell", "n_overlap"] == 1
    assert "NK cell" not in res.index  # n_overlap == 0, dropped by min_overlap
    assert res.loc["T cell", "n_query"] == 4
    assert res.loc["T cell", "n_db"] == 7  # full in-scope T-cell markers, incl. NOT_IN_VDATA
    assert res.loc["B cell", "n_db"] == 4
    assert res.loc["T cell", "frac_query"] == pytest.approx(3 / 4)
    assert res.loc["T cell", "frac_db"] == pytest.approx(3 / 7)
    assert res.loc["T cell", "rank"] == 1
    assert res.loc["B cell", "rank"] == 2
    assert res["score"].between(0, 1).all()
    assert res.loc["T cell", "score"] == pytest.approx(1.0)
    assert res.loc["B cell", "score"] == pytest.approx(0.0)


def test_score_cell_types_weighted(scoring_db):
    res = score_cell_types(
        ["CD3D", "CD3E", "IL7R", "CD19"], scoring_db,
        species="Human", tissue="Blood", method="weighted",
    )
    # T cell: CD3D(1.0) + CD3E(0.8) + IL7R(1.0) in idf units
    assert res.loc["T cell", "score_raw"] == pytest.approx(IDF_SINGLE * (1 + 0.8 + 1))
    # B cell: CD19(1.0)
    assert res.loc["B cell", "score_raw"] == pytest.approx(IDF_SINGLE * 1.0)


def test_score_cells_overlap(adata, scoring_db):
    sc = score_cells(adata, scoring_db, method="overlap", species="Human", tissue="Blood")
    assert sc.shape == (20, 4)
    assert list(sc.columns) == sorted(["T cell", "B cell", "NK cell", "Monocyte"])
    assert sc.loc["cell0", "T cell"] == 6  # CD3D CD3E IL7R LCK CD2 HLA-DRA
    assert sc.loc["cell0", "B cell"] == 1  # HLA-DRA only
    assert sc.loc["cell5", "B cell"] == 4  # CD19 MS4A1 CD79A HLA-DRA
    assert sc.loc["cell10", "NK cell"] == 3
    assert sc.loc["cell15", "Monocyte"] == 3
    assert sc.loc["cell19"].sum() == 0


def test_weighted_uses_idf_and_evidence(adata, scoring_db):
    # weighted-mean (normalized) score = Σ expr×(evidence×idf) / Σ(evidence×idf).
    # Evidence: CD3D 1.0, CD3E 0.8 (Single-cell), IL7R 1.0, LCK 0.8,
    # CD2 0.8 (max of Single-cell 0.8 vs Review 0.6), HLA-DRA 1.0.
    num_t = (
        IDF_SINGLE * (10 * 1.0 + 8 * 0.8 + 6 * 1.0 + 5 * 0.8 + 4 * 0.8)
        + IDF_HLA * 3 * 1.0
    )
    den_t = IDF_SINGLE * (1.0 + 0.8 + 1.0 + 0.8 + 0.8) + IDF_HLA * 1.0

    sc = score_cells(adata, scoring_db, method="weighted", species="Human", tissue="Blood")
    assert sc.loc["cell0", "T cell"] == pytest.approx(num_t / den_t)
    # B cell for the same cell: only HLA-DRA is expressed (Single-cell -> 0.8), but
    # the denominator is the total weight over ALL B markers (CD19/MS4A1/CD79A/HLA-DRA).
    num_b = IDF_HLA * 3 * 0.8
    den_b = IDF_SINGLE * (1.0 + 0.8 + 0.8) + IDF_HLA * 0.8
    assert sc.loc["cell0", "B cell"] == pytest.approx(num_b / den_b)

    # normalize=False returns the raw specificity-weighted sum (only expressed markers).
    sc_raw = score_cells(
        adata, scoring_db, method="weighted", species="Human", tissue="Blood",
        normalize=False,
    )
    assert sc_raw.loc["cell0", "T cell"] == pytest.approx(num_t)
    assert sc_raw.loc["cell0", "B cell"] == pytest.approx(IDF_HLA * 3 * 0.8)


def test_annotate_cells_not_inplace(adata, scoring_db):
    res = annotate_cells(
        adata, scoring_db, method="weighted", species="Human", tissue="Blood",
        inplace=False, max_cell_types=0,
    )
    assert res.loc["cell0", "celltype_predicted"] == "T cell"
    assert res.loc["cell5", "celltype_predicted"] == "B cell"
    assert res.loc["cell10", "celltype_predicted"] == "NK cell"
    assert res.loc["cell15", "celltype_predicted"] == "Monocyte"
    assert pd.isna(res.loc["cell19", "celltype_predicted"])  # no evidence -> NaN
    assert res["confidence"].between(0, 1).all()
    assert res.loc["cell19", "confidence"] == 0.0
    assert "celltype_predicted" not in adata.obs.columns  # inplace=False


def test_annotate_cells_inplace(adata, scoring_db):
    ret = annotate_cells(
        adata, scoring_db, method="weighted", species="Human", tissue="Blood",
        inplace=True, max_cell_types=0,
    )
    assert ret is None
    assert "celltype_predicted" in adata.obs.columns
    assert "confidence" in adata.obs.columns
    assert adata.obs.loc["cell0", "celltype_predicted"] == "T cell"
    assert pd.isna(adata.obs.loc["cell19", "celltype_predicted"])


def test_scope_restriction(adata, scoring_db):
    # tissue matches tissue_type only, case-insensitively.
    sc1 = score_cells(adata, scoring_db, method="overlap", species="Human", tissue="blood")
    sc2 = score_cells(adata, scoring_db, method="overlap", species="Human", tissue="Blood")
    assert sc1.equals(sc2)
    assert list(sc1.columns) == sorted(["T cell", "B cell", "NK cell", "Monocyte"])
    # precision: CD8+ T cell has tissue_class="Blood" but tissue_type="Cord blood";
    # tissue_type-only scoping excludes it from "Blood" and matches "cord blood".
    sc_cord = score_cells(adata, scoring_db, method="overlap", species="Human", tissue="cord blood")
    assert list(sc_cord.columns) == ["CD8+ T cell"]
    # a tissue_class-only name that is no tissue_type -> empty scope
    with pytest.raises(ValueError):
        score_cells(adata, scoring_db, method="overlap", species="Human", tissue="Lymph node")
    # cross-species: Mouse T cell marker (Cd3d) absent from var_names -> empty scope
    with pytest.raises(ValueError):
        score_cells(adata, scoring_db, method="overlap", species="Mouse", tissue="Bone marrow")


def test_empty_scope_raises(adata, scoring_db):
    with pytest.raises(ValueError):
        score_cells(adata, scoring_db, method="overlap", species="Human", tissue="Liver")


def test_minmax_rows():
    arr = np.array([[3.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    conf = minmax_rows(arr)
    assert conf[0].tolist() == pytest.approx([1.0, 1.0 / 3.0, 0.0])
    assert conf[1].tolist() == [0.0, 0.0, 0.0]  # all-equal -> 0.0


def test_marker_absent_from_var_skipped(adata, scoring_db):
    # NOT_IN_VDATA is in the DB but not var_names: no crash, and cell0 T overlap stays 6.
    sc = score_cells(adata, scoring_db, method="overlap", species="Human", tissue="Blood")
    assert sc.loc["cell0", "T cell"] == 6


def test_source_filter_default_excludes_method(scoring_db):
    # PTPRC is Method-only: excluded by the default (Experiment + Single-cell) filter,
    # so the query has no in-scope markers -> ValueError.
    with pytest.raises(ValueError):
        score_cell_types(["PTPRC"], scoring_db, species="Human", tissue="Blood")
    # Passing all sources includes it (T cell cites PTPRC via Method).
    res = score_cell_types(
        ["PTPRC"], scoring_db, species="Human", tissue="Blood",
        marker_sources=list(MARKER_SOURCES),
    )
    assert res.loc["T cell", "n_overlap"] == 1


def test_expr_threshold(adata, scoring_db):
    # Markers expressed below the default threshold (1.0) do not contribute.
    low = _cell({"CD3D": 0.5, "CD19": 0.4})
    a = ad.AnnData(
        sp.csr_matrix(low.reshape(1, -1)),
        obs=pd.DataFrame(index=["low"]),
        var=pd.DataFrame(index=pd.Index(GENES)),
    )
    sc = score_cells(a, scoring_db, method="overlap", species="Human", tissue="Blood")
    assert sc.loc["low"].sum() == 0
    # Disabling the threshold counts them.
    sc0 = score_cells(
        a, scoring_db, method="overlap", species="Human", tissue="Blood",
        expr_threshold=0,
    )
    assert sc0.loc["low", "T cell"] == 1
    assert sc0.loc["low", "B cell"] == 1


# --- ssGSEA -------------------------------------------------------------------

def test_ssgsea_all_hits_is_one(adata, scoring_db):
    sc = score_cells(adata, scoring_db, method="ssgsea", species="Human", tissue="Blood")
    # cell0 expresses all six T-cell markers -> all-hits universe -> ES == 1.0
    assert sc.loc["cell0", "T cell"] == pytest.approx(1.0)
    # empty cell -> all zero
    assert sc.loc["cell19"].sum() == 0


def test_ssgsea_matches_reference(adata, scoring_db):
    mm = build_marker_matrices(scoring_db, "Human", "Blood", GENES)
    x = sp.csr_matrix(adata.X[:, mm.gene_var_pos].toarray())
    expected = np.vstack(
        [_ref_ssgsea_cell(x[i].toarray().ravel(), mm.A.toarray()) for i in range(x.shape[0])]
    )
    sc = score_cells(adata, scoring_db, method="ssgsea", species="Human", tissue="Blood")
    assert np.allclose(sc.to_numpy(), expected, atol=1e-5)


def test_ssgsea_kernel_direct():
    from cellmarkerannot._scoring import _get_ssgsea_kernel, ssgsea_scores, MarkerMatrices

    expr = np.array([8.0, 4.0, 10.0, 2.0], dtype=np.float32)
    a = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.float32)
    mm = MarkerMatrices(
        cell_names=["ct0", "ct1"],
        db_genes=["g0", "g1", "g2", "g3"],
        gene_var_pos=np.arange(4),
        A=sp.csr_matrix(a),
        W=sp.csr_matrix(a),
        idf=np.ones(4, np.float32),
        n_markers=np.array([2, 2], dtype=np.int32),
        rows=None,
    )
    x = sp.csr_matrix(expr.reshape(1, -1))
    got = ssgsea_scores(x, mm)[0]
    exp = np.array(
        [
            _ref_ssgsea_cell(expr, a[:, [0]]),
            _ref_ssgsea_cell(expr, a[:, [1]]),
        ]
    ).ravel()
    assert np.allclose(got, exp, atol=1e-5)
    assert _get_ssgsea_kernel() is not None
