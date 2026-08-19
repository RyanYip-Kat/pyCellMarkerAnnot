"""Tests for gene-list evidence matrix scoring and heatmap plotting."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend before any pyplot use

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib import pyplot as plt
from scipy import stats as st

from cellmarkerannot import plot_gene_scores, score_gene_list


def _score(N: int, Kc: int, nq: int, kc: int, ev_sum: float) -> float:
    """Reference score: -log10(P_hypergeom) * log1p(support evidence sum)."""
    p = st.hypergeom.sf(kc - 1, N, Kc, nq)
    return -np.log10(p) * np.log1p(ev_sum)


def test_evidence_matrix_all_sources(scoring_db):
    res = score_gene_list(
        ["CD3D", "CD3E", "IL7R", "CD19", "CD2", "HLA-DRA", "PTPRC", "GAPDH"],
        scoring_db, species="Human", tissue="Blood", data_source="all",
    )
    # matched genes in input order; GAPDH (no evidence) dropped
    assert list(res.index[:-1]) == ["CD3D", "CD3E", "IL7R", "CD19", "CD2", "HLA-DRA", "PTPRC"]
    # only cell types with >=1 matched gene, sorted
    assert list(res.columns) == ["B cell", "T cell"]

    ev = res.iloc[:-1]
    assert ev.loc["CD3D", "T cell"] == 1
    assert ev.loc["CD3E", "T cell"] == 1
    assert ev.loc["IL7R", "T cell"] == 1
    assert ev.loc["CD19", "B cell"] == 1
    assert ev.loc["CD2", "T cell"] == 2  # Single-cell + Review rows
    assert ev.loc["HLA-DRA", "T cell"] == 1
    assert ev.loc["HLA-DRA", "B cell"] == 1
    assert ev.loc["PTPRC", "T cell"] == 1  # Method marker under "all"
    assert ev.loc["CD3D", "B cell"] == 0
    assert ev.loc["CD19", "T cell"] == 0
    # evidence values are whole numbers (columns are float64 because the Score
    # row shares them, but the values are integer-valued)
    assert np.equal(ev.to_numpy(), ev.to_numpy().astype(np.int64)).all()

    # Score row (hypergeometric -log10P weighted by support evidence).
    score = res.iloc[-1]
    assert score.name == "Score"
    assert score["T cell"] == pytest.approx(_score(20, 8, 7, 6, 7))
    assert score["B cell"] == pytest.approx(_score(20, 5, 7, 2, 2))


def test_data_source_experiment_excludes_method(scoring_db):
    res = score_gene_list(
        ["CD3D", "CD19", "PTPRC"], scoring_db,
        species="Human", tissue="Blood", data_source="experiment",
    )
    assert list(res.index[:-1]) == ["CD3D", "CD19"]  # PTPRC (Method) dropped
    assert res.iloc[:-1].loc["CD3D", "T cell"] == 1
    assert res.iloc[:-1].loc["CD19", "B cell"] == 1


def test_data_source_method_only(scoring_db):
    res = score_gene_list(
        ["PTPRC", "BANK1", "KLRF1", "S100A8", "CD3D"], scoring_db,
        species="Human", tissue="Blood", data_source="method",
    )
    # KLRF1 (Company) and CD3D (Experiment) dropped
    assert list(res.index[:-1]) == ["PTPRC", "BANK1", "S100A8"]
    assert list(res.columns) == ["B cell", "Monocyte", "T cell"]
    assert res.iloc[:-1].to_numpy().sum() == 3  # each evidence 1


def test_data_source_list_and_unknown(scoring_db):
    res = score_gene_list(
        ["PTPRC", "CD3D"], scoring_db,
        species="Human", tissue="Blood", data_source=["experiment", "method"],
    )
    assert list(res.index[:-1]) == ["PTPRC", "CD3D"]  # both sources combined
    assert list(res.columns) == ["T cell"]

    with pytest.raises(ValueError):
        score_gene_list(["CD3D"], scoring_db, species="Human", tissue="Blood",
                        data_source="rna")
    with pytest.raises(ValueError):
        score_gene_list(["CD3D"], scoring_db, species="Human", tissue="Blood",
                        data_source=[])


def test_gene_without_evidence_dropped(scoring_db):
    res = score_gene_list(
        ["GAPDH", "CD3D"], scoring_db, species="Human", tissue="Blood",
    )
    assert list(res.index[:-1]) == ["CD3D"]
    assert res.shape == (2, 1)  # 1 evidence row + Score row


def test_no_matched_genes_raises(scoring_db):
    with pytest.raises(ValueError):
        score_gene_list(["GAPDH", "ACTB", "MALAT1"], scoring_db,
                        species="Human", tissue="Blood")
    with pytest.raises(ValueError):
        score_gene_list(["CD3D"], scoring_db, species="Human", tissue="Liver")


def test_single_gene(scoring_db):
    res = score_gene_list(["CD3D"], scoring_db, species="Human", tissue="Blood")
    assert res.shape == (2, 1)
    assert list(res.columns) == ["T cell"]
    assert res.loc["Score", "T cell"] == pytest.approx(_score(20, 8, 1, 1, 1))


def test_duplicate_genes_deduped(scoring_db):
    res = score_gene_list(
        ["CD3D", "CD3D", "CD19"], scoring_db, species="Human", tissue="Blood",
    )
    assert list(res.index[:-1]) == ["CD3D", "CD19"]


def _small_matrix() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "T cell": [2, 1, 0],
            "B cell": [0, 1, 1],
            "NK cell": [1, 0, 0],
        },
        index=["CD3D", "CD19", "Score"],
    )


def test_plot_gene_scores_returns_figure():
    fig = plot_gene_scores(_small_matrix(), title="PBMC markers")
    assert isinstance(fig, Figure)
    # evidence colorbar labeled "support evidence"; score panel is the 2nd axes
    assert any(ax.get_ylabel() == "support evidence" for ax in fig.axes)
    assert fig.axes[1].get_yticklabels()[0].get_text() == "Score (Confidence)"
    plt.close(fig)


def test_plot_save_path(tmp_path):
    out = tmp_path / "heatmap.png"
    fig = plot_gene_scores(_small_matrix(), save_path=out)
    assert out.is_file()
    assert out.stat().st_size > 0
    plt.close(fig)


def test_plot_gene_scores_truncates_to_top_n_sorted():
    # 25 cell types with linearly decreasing Scores -> keep the top 20, sorted desc.
    cols = [f"ct{i:02d}" for i in range(25)]
    scores = np.linspace(25, 1, 25)
    data = np.random.RandomState(0).randint(0, 4, (3, 25)).astype(float)
    m = pd.DataFrame(np.vstack([data, scores]), index=["g1", "g2", "g3", "Score"], columns=cols)
    fig = plot_gene_scores(m)
    ax = fig.axes[1]  # Score heatmap row
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert len(labels) == 20
    assert labels[0] == "ct00"  # highest-Score cell type first
    score_vals = np.asarray(ax.get_images()[0].get_array()).ravel()
    assert all(a >= b for a, b in zip(score_vals, score_vals[1:]))  # left-to-right descending
    plt.close(fig)


def test_plot_gene_scores_keeps_all_when_few_columns():
    fig = plot_gene_scores(_small_matrix())  # 3 columns <= top_n
    assert len(fig.axes[1].get_xticklabels()) == 3
    plt.close(fig)
