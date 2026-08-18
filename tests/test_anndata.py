"""AnnData input/output behavior for the annotation functions.

Verifies output formats, layer selection, backed-h5ad handling, index
preservation, expression-threshold filtering, and that the input is never
mutated. Uses the small ``scoring_db`` fixture only (no real database).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import anndata as ad

from cellmarkerannot import annotate_cells, score_cells

MARKERS = [
    "CD3D", "CD3E", "IL7R", "LCK", "CD2", "HLA-DRA",
    "CD19", "MS4A1", "CD79A", "NKG7", "GNLY", "KLRD1",
    "CD14", "LYZ", "FCGR3A",
]
DECOYS = [
    "GAPDH", "ACTB", "MALAT1", "B2M", "EEF1A1", "RPLP0", "TUBB", "LDHA",
    "PGK1", "TPM1", "SRGN", "HBB", "PPBP", "FGFBP2", "SLC25A3",
]
GENES = MARKERS + DECOYS


def _cell(values: dict[str, float]) -> np.ndarray:
    row = np.zeros(len(GENES), dtype=np.float32)
    for g, v in values.items():
        row[GENES.index(g)] = v
    return row


def _make_adata(with_layers: bool = False, obs_index=None) -> ad.AnnData:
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
    index = obs_index if obs_index is not None else [f"cell{i}" for i in range(len(rows))]
    adata = ad.AnnData(
        x, obs=pd.DataFrame(index=pd.Index(index)), var=pd.DataFrame(index=pd.Index(GENES))
    )
    if with_layers:
        counts = sp.csr_matrix(np.round(x.toarray() * 2).astype(np.float32))
        adata.layers["counts"] = counts
        adata.layers["data"] = sp.csr_matrix(np.log1p(counts.toarray()).astype(np.float32))
    return adata


@pytest.fixture
def adata() -> ad.AnnData:
    return _make_adata(with_layers=True)


# --- output format -----------------------------------------------------------

def test_score_cells_output_format(adata, scoring_db):
    sc = score_cells(adata, scoring_db, method="overlap", species="Human", tissue="Blood")
    assert sc.shape == (20, 4)
    assert list(sc.index) == list(adata.obs.index)
    assert list(sc.columns) == ["B cell", "Monocyte", "NK cell", "T cell"]  # sorted
    assert sc.dtypes.apply(lambda d: np.issubdtype(d, np.number)).all()
    assert sc.loc["cell0", "T cell"] == 6


def test_annotate_cells_output_format(adata, scoring_db):
    res = annotate_cells(
        adata, scoring_db, method="weighted", species="Human", tissue="Blood",
        inplace=False,
    )
    assert list(res.index) == list(adata.obs.index)
    assert list(res.columns) == ["celltype_predicted", "confidence"]
    assert res.loc["cell0", "celltype_predicted"] == "T cell"
    assert res.loc["cell5", "celltype_predicted"] == "B cell"
    assert res.loc["cell10", "celltype_predicted"] == "NK cell"
    assert res.loc["cell15", "celltype_predicted"] == "Monocyte"
    assert pd.isna(res.loc["cell19", "celltype_predicted"])
    assert res["confidence"].between(0, 1).all()
    assert res.loc["cell19", "confidence"] == 0.0  # no evidence -> 0
    assert res["confidence"].max() < 1.0  # softmax probability, never exactly 1
    assert res["confidence"].nunique() > 1  # varies across cells


def test_softmax_rows_unit():
    from cellmarkerannot._scoring import softmax_rows

    arr = np.array([[3.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    p = softmax_rows(arr)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert p[0].argmax() == 0  # highest score -> largest probability
    assert 0 < p[0, 0] < 1.0  # not saturated at 1 with competing cell types
    assert np.allclose(p[1], 1 / 3)  # all-equal row -> uniform


def test_inplace_true_mutates_obs(adata, scoring_db):
    ret = annotate_cells(
        adata, scoring_db, method="weighted", species="Human", tissue="Blood",
        inplace=True,
    )
    assert ret is None
    assert "celltype_predicted" in adata.obs.columns
    assert "confidence" in adata.obs.columns
    assert adata.obs.loc["cell0", "celltype_predicted"] == "T cell"


def test_inplace_false_leaves_obs_untouched(adata, scoring_db):
    before = list(adata.obs.columns)
    annotate_cells(
        adata, scoring_db, method="weighted", species="Human", tissue="Blood",
        inplace=False,
    )
    assert list(adata.obs.columns) == before


# --- layer selection ---------------------------------------------------------

def test_layer_selection_changes_scores(adata, scoring_db):
    sc_data = score_cells(adata, scoring_db, method="weighted",
                          species="Human", tissue="Blood", layer="data")
    sc_counts = score_cells(adata, scoring_db, method="weighted",
                            species="Human", tissue="Blood", layer="counts")
    assert sc_data.shape == sc_counts.shape == (20, 4)
    assert list(sc_data.index) == list(sc_counts.index)
    assert not sc_data.equals(sc_counts)  # log vs raw scale
    # layer=None uses adata.X
    sc_x = score_cells(adata, scoring_db, method="weighted",
                       species="Human", tissue="Blood", layer=None)
    assert sc_x.shape == (20, 4)


def test_unknown_layer_raises(adata, scoring_db):
    with pytest.raises(KeyError):
        score_cells(adata, scoring_db, method="overlap",
                    species="Human", tissue="Blood", layer="nope")


def test_expr_threshold_filters_low_expression(scoring_db):
    low = _cell({"CD3D": 0.5, "CD19": 0.4})
    a = ad.AnnData(
        sp.csr_matrix(low.reshape(1, -1)),
        obs=pd.DataFrame(index=["low"]),
        var=pd.DataFrame(index=pd.Index(GENES)),
    )
    sc = score_cells(a, scoring_db, method="overlap", species="Human", tissue="Blood")
    assert sc.loc["low"].sum() == 0  # below default threshold 1.0
    sc0 = score_cells(a, scoring_db, method="overlap", species="Human", tissue="Blood",
                      expr_threshold=0)
    assert sc0.loc["low", "T cell"] == 1
    assert sc0.loc["low", "B cell"] == 1


# --- index preservation ------------------------------------------------------

def test_obs_index_preserved_non_default(scoring_db):
    custom = [f"d-{i:02d}" for i in range(20)]
    a = _make_adata(with_layers=False, obs_index=custom)
    sc = score_cells(a, scoring_db, method="overlap", species="Human", tissue="Blood")
    assert list(sc.index) == custom
    res = annotate_cells(a, scoring_db, method="weighted",
                         species="Human", tissue="Blood", inplace=False)
    assert list(res.index) == custom


def test_annotate_does_not_mutate_x_or_var(adata, scoring_db):
    x_before = adata.X.copy()
    var_before = list(adata.var_names)
    annotate_cells(adata, scoring_db, method="weighted",
                   species="Human", tissue="Blood", inplace=True)
    assert adata.X.shape == x_before.shape
    assert (adata.X != x_before).nnz == 0  # X untouched
    assert list(adata.var_names) == var_before


# --- backed h5ad -------------------------------------------------------------

def test_annotate_backed_h5ad(tmp_path, scoring_db):
    path = tmp_path / "tiny.h5ad"
    _make_adata(with_layers=True).write_h5ad(path)  # sparse X -> backed CSRDataset
    b = ad.read_h5ad(path, backed="r")
    assert hasattr(b.X, "to_memory")  # exercises the to_memory branch in _resolve_x

    res = annotate_cells(b, scoring_db, method="weighted",
                         species="Human", tissue="Blood", inplace=False)
    assert list(res.index) == [f"cell{i}" for i in range(20)]
    assert res.loc["cell0", "celltype_predicted"] == "T cell"

    annotate_cells(b, scoring_db, method="weighted",
                   species="Human", tissue="Blood", inplace=True)
    assert "celltype_predicted" in b.obs.columns


def test_backed_layer_selection(tmp_path, scoring_db):
    path = tmp_path / "tiny.h5ad"
    _make_adata(with_layers=True).write_h5ad(path)
    b = ad.read_h5ad(path, backed="r")
    sc = score_cells(b, scoring_db, method="weighted",
                     species="Human", tissue="Blood", layer="data")
    assert sc.shape == (20, 4)


def test_dense_x_is_accepted(scoring_db):
    a = ad.AnnData(
        np.asarray([_cell({"CD3D": 10, "GAPDH": 20})], dtype=np.float32),
        obs=pd.DataFrame(index=["c"]),
        var=pd.DataFrame(index=pd.Index(GENES)),
    )
    sc = score_cells(a, scoring_db, method="overlap", species="Human", tissue="Blood")
    assert sc.shape == (1, 4)
    assert sc.loc["c", "T cell"] == 1
