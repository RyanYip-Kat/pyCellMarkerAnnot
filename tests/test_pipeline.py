"""Integration tests for ``scripts/pipeline.py``.

The default test is a fast (<1 s) synthetic end-to-end run (small DB + small
h5ad). A real-data smoke over ``testdata/pbmc5k_querydata.h5ad`` is opt-in via
``@pytest.mark.slow`` (run with ``uv run pytest -m slow``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import anndata as ad

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "scripts"))

import pipeline  # noqa: E402

REAL_H5AD = _REPO / "testdata" / "pbmc5k_querydata.h5ad"
_DECOY = ["GAPDH", "ACTB", "MALAT1", "B2M", "EEF1A1"]
SYNTH_GENES = [
    "CD3D", "CD3E", "IL7R", "CD19", "MS4A1",
    "NKG7", "GNLY", "CD14", "LYZ", "FCGR3A",
]


def _make_synthetic_h5ad(tmp_path, scoring_db) -> Path:
    """A 21-cell synthetic h5ad whose markers match the scoring_db scope."""
    markers = sorted(scoring_db.query(species="Human")["marker"].unique().tolist())
    genes = markers + [g for g in _DECOY if g not in markers]
    groups = {
        "T cell": ["CD3D", "CD3E", "IL7R"],
        "B cell": ["CD19", "MS4A1", "CD79A"],
        "NK cell": ["NKG7", "GNLY", "KLRD1"],
        "Monocyte": ["CD14", "LYZ", "FCGR3A"],
    }
    rows = []
    for _ in range(5):
        for g in groups.values():
            row = np.zeros(len(genes), np.float32)
            for i, gname in enumerate(g):
                row[genes.index(gname)] = 10.0 - i
            row[genes.index("GAPDH")] = 20.0
            rows.append(row)
    rows.append(np.zeros(len(genes), np.float32))  # empty cell: no markers
    x = sp.csr_matrix(np.asarray(rows, np.float32))
    adata = ad.AnnData(
        x,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(len(rows))]),
        var=pd.DataFrame(index=pd.Index(genes)),
    )
    path = tmp_path / "synthetic.h5ad"
    adata.write_h5ad(path)
    return path


def test_pipeline_synthetic(tmp_path, scoring_db):
    h5 = _make_synthetic_h5ad(tmp_path, scoring_db)
    out = tmp_path / "out"
    res = pipeline.run_pipeline(
        h5, db=scoring_db, species="Human", tissue="Blood", method="weighted",
        output_dir=out, save_obs=True, save_heatmap=True, save_adata=True,
        genes=SYNTH_GENES,
    )
    for key in [
        "input_path", "output_dir", "n_cells", "n_genes", "n_cell_types_scored",
        "frac_predicted", "mean_confidence", "max_confidence",
        "prediction_counts", "broad_agreement", "outputs", "gene_list",
    ]:
        assert key in res
    assert res["n_cells"] == 21
    assert res["broad_agreement"] is None  # synthetic obs has no `celltype` column
    assert 0 < res["frac_predicted"] < 1  # the empty cell is not predicted

    assert (out / "annotated_obs.csv").is_file()
    assert (out / "gene_scores_heatmap.png").is_file()
    assert (out / "annotated.h5ad").is_file()

    obs = pd.read_csv(out / "annotated_obs.csv", index_col=0)
    assert {"celltype_predicted", "confidence"} <= set(obs.columns)
    assert "T cell" in obs["celltype_predicted"].dropna().values


def test_pipeline_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        pipeline.run_pipeline(tmp_path / "nope.h5ad", output_dir=tmp_path / "o")


@pytest.mark.skipif(not REAL_H5AD.exists(), reason="testdata/pbmc5k_querydata.h5ad not present")
@pytest.mark.slow
def test_pipeline_real_pbmc5k_subset(tmp_path):
    """Real-data smoke (opt-in): annotate the first 50 cells of the PBMC file."""
    out = tmp_path / "out"
    res = pipeline.run_pipeline(
        REAL_H5AD, subset=50, output_dir=out,
        save_obs=True, save_heatmap=False, save_adata=False,
    )
    assert res["n_cells"] == 50
    assert 0 <= res["frac_predicted"] <= 1
    assert res["broad_agreement"] is None or 0 <= res["broad_agreement"] <= 1
    obs = pd.read_csv(out / "annotated_obs.csv", index_col=0)
    assert "celltype_predicted" in obs.columns
