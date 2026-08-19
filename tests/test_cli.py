"""CLI command tests (query / annotate / score).

Uses the bundled mouse dataset (small) for speed; no synthetic database needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import anndata as ad

from cellmarkerannot.cli import main

_MOUSE_GENES = ["Cd3d", "Cd3e", "Cd8a", "Cd19", "Ms4a1", "Nkg7", "Gzmb", "Cd14", "Ly6c2"]
_DECOY = ["Gapdh", "Actb", "Malat1"]


def _mouse_h5ad(tmp_path):
    genes = _MOUSE_GENES + _DECOY
    rows = []
    for group in ({"Cd3d": 10, "Cd3e": 8, "Cd8a": 5, "Gapdh": 20},
                  {"Cd19": 10, "Ms4a1": 8, "Gapdh": 20},
                  {}):  # empty cell: no markers expressed
        r = np.zeros(len(genes), np.float32)
        for g, v in group.items():
            r[genes.index(g)] = v
        rows.append(r)
    adata = ad.AnnData(
        sp.csr_matrix(np.asarray(rows, np.float32)),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(3)]),
        var=pd.DataFrame(index=pd.Index(genes)),
    )
    path = tmp_path / "mouse.h5ad"
    adata.write_h5ad(path)
    return path


def test_cli_version():
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0


def test_cli_query(tmp_path):
    out = tmp_path / "query.tsv"
    rc = main([
        "query", "--dataset", "mouse_cell_marker",
        "--species", "Mouse", "--marker", "Cd3d",
        "--limit", "2", "-o", str(out),
    ])
    assert rc == 0
    assert out.is_file()
    df = pd.read_csv(out, sep="\t")
    assert "marker" in df.columns
    # query() matches case-insensitively by default
    assert (df["marker"].str.lower() == "cd3d").all()


def test_cli_query_no_match():
    rc = main(["query", "--dataset", "mouse_cell_marker", "--marker", "not_a_gene"])
    assert rc == 0  # prints "no rows match" but does not error


def test_cli_score(tmp_path):
    out = tmp_path / "score"
    rc = main([
        "score", "--dataset", "mouse_cell_marker",
        "--species", "Mouse", "--tissue", "Blood",
        "--genes", "Cd3d,Cd19,Ms4a1", "-o", str(out),
    ])
    assert rc == 0
    assert (out / "gene_scores_matrix.csv").is_file()
    assert (out / "gene_scores_heatmap.png").is_file()
    mat = pd.read_csv(out / "gene_scores_matrix.csv", index_col=0)
    assert "Score" in mat.index


def test_cli_annotate(tmp_path):
    h5 = _mouse_h5ad(tmp_path)
    out = tmp_path / "ann"
    rc = main([
        "annotate", "--input", str(h5),
        "--dataset", "mouse_cell_marker",
        "--species", "Mouse", "--tissue", "Bone marrow",
        "--output", str(out), "--save-adata",
    ])
    assert rc == 0
    assert (out / "annotated_obs.csv").is_file()
    assert (out / "annotated.h5ad").is_file()
    obs = pd.read_csv(out / "annotated_obs.csv", index_col=0)
    assert "celltype_predicted" in obs.columns
    assert "confidence" in obs.columns


def test_cli_annotate_missing_args_errors(tmp_path):
    h5 = _mouse_h5ad(tmp_path)
    # missing required --species/--tissue -> argparse exits with code 2
    with pytest.raises(SystemExit) as exc:
        main(["annotate", "--input", str(h5), "--output", str(tmp_path / "x")])
    assert exc.value.code == 2
