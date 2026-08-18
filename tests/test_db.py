"""Behavior tests for CellMarkerDB: query, hierarchy lookups, discovery, caching."""

from __future__ import annotations

import inspect

import pytest

from cellmarkerannot.db import CellMarkerDB, clear_cache, get_database

QUERY_FILTERS = [
    "species",
    "tissue_class",
    "tissue_type",
    "uberon_id",
    "disease",
    "cell_name_class",
    "cell_name",
    "cellontology_id",
    "marker",
    "symbol",
    "gene_id",
    "gene_type",
    "gene_name",
    "uniprot_id",
    "technology_seq",
    "marker_source",
    "pmid",
    "title",
    "journal",
    "year",
    "series_id",
    "method_details",
]


def test_construct_with_path(db, marker_tsv):
    assert str(db.path) == str(marker_tsv)
    assert db.dataset == "all_cell_marker"


def test_construct_from_dataset_resolves_bundled():
    db = CellMarkerDB(dataset="mouse_cell_marker")
    assert db.path.exists()
    assert db.path.name == "mouse_cell_marker.parquet"


def test_unknown_dataset_raises():
    with pytest.raises(ValueError):
        CellMarkerDB(dataset="does_not_exist")


def test_repr(db):
    assert "CellMarkerDB(path=" in repr(db)
    assert "loaded=False" in repr(db)
    db.frame
    assert "loaded=True" in repr(db)


def test_lazy_does_not_load(db):
    assert db._frame is None


def test_query_signature_has_all_filters(db):
    params = inspect.signature(CellMarkerDB.query).parameters
    for name in QUERY_FILTERS:
        assert name in params


def test_query_no_filters_returns_independent_copy(db):
    result = db.query()
    assert len(result) == 3
    assert list(result.columns) == QUERY_FILTERS
    result.loc[0, "marker"] = "MUTATED"
    assert db.frame.loc[0, "marker"] != "MUTATED"


def test_query_single_filter_case_insensitive(db):
    assert len(db.query(species="human")) == 2


def test_query_single_filter_case_sensitive(db):
    assert len(db.query(species="human", case_sensitive=True)) == 0
    assert len(db.query(species="Human", case_sensitive=True)) == 2


def test_query_multiple_filters(db):
    result = db.query(species="Mouse", cell_name="T cell")
    assert len(result) == 1
    assert result.iloc[0]["marker"] == "Cd3d"


def test_query_year_int_matches_cleaned_string(db):
    result = db.query(year=2020)
    assert len(result) == 1
    assert result.iloc[0]["marker"] == "CD3D"


def test_query_empty_result(db):
    assert len(db.query(cell_name="Neuron")) == 0


def test_query_parquet_matches_tsv(db, db_parquet):
    assert db.query(species="human").equals(db_parquet.query(species="human"))
    assert db.query(marker_source="Method").equals(db_parquet.query(marker_source="Method"))


def test_markers_for_cell_type_hierarchy(db):
    assert db.markers_for_cell_type("T cell") == ["CD3D", "Cd3d"]
    assert db.markers_for_cell_type("T cell", species="Human") == ["CD3D"]
    assert db.markers_for_cell_type("T cell", species="Mouse") == ["Cd3d"]
    assert db.markers_for_cell_type("Endothelial cell") == ["PECAM1"]
    assert db.markers_for_cell_type("UnknownCell") == []


def test_markers_for_cell_type_with_source_filters(db):
    # marker_source triggers the DataFrame-filter fallback path.
    assert db.markers_for_cell_type("Endothelial cell", marker_source="Method") == ["PECAM1"]
    assert db.markers_for_cell_type("T cell", marker_source="Experiment") == ["CD3D", "Cd3d"]
    assert db.markers_for_cell_type("Endothelial cell", tissue_class="Adipose tissue") == ["PECAM1"]


def test_cell_types_for_marker(db):
    assert db.cell_types_for_marker("CD3D") == ["T cell"]
    assert db.cell_types_for_marker("PECAM1") == ["Endothelial cell"]
    assert db.cell_types_for_marker("nope") == []


def test_available_discovery(db):
    assert db.available_species() == ["Human", "Mouse"]
    assert db.available_tissues() == ["Adipose tissue", "Blood"]
    assert db.available_tissues("Blood") == ["Blood"]
    assert db.available_cell_names() == ["Endothelial cell", "T cell"]
    assert db.available_cell_names(tissue_class="Blood") == ["T cell"]
    assert db.available_cell_names(species="Mouse") == ["T cell"]
    assert db.available_markers() == ["CD3D", "Cd3d", "PECAM1"]
    assert db.available_markers(cell_name="T cell") == ["CD3D", "Cd3d"]


def test_parquet_path_behavior(db_parquet):
    assert db_parquet.markers_for_cell_type("T cell") == ["CD3D", "Cd3d"]
    assert db_parquet.available_species() == ["Human", "Mouse"]
    assert len(db_parquet.query(species="human")) == 2


def test_discovery_returns_new_objects(db):
    lst = db.markers_for_cell_type("T cell")
    lst.append("HACK")
    assert "HACK" not in db.markers_for_cell_type("T cell")


def test_cached_frame_shared_between_instances(marker_tsv):
    db1 = CellMarkerDB(path=marker_tsv)
    db2 = CellMarkerDB(path=marker_tsv)
    assert db1._frame is None and db2._frame is None
    db1.frame
    db2.frame  # triggers load; must reuse the cached frame object
    assert db1._frame is db2._frame


def test_hierarchy_cached_and_shared(marker_tsv):
    db1 = CellMarkerDB(path=marker_tsv)
    db2 = CellMarkerDB(path=marker_tsv)
    h1 = db1._ensure_hierarchy()
    h2 = db2._ensure_hierarchy()
    assert h1 is h2


def test_clear_cache_reloads(marker_tsv):
    db1 = CellMarkerDB(path=marker_tsv)
    db1.frame
    first = db1._frame
    clear_cache()
    db2 = CellMarkerDB(path=marker_tsv)
    db2.frame
    assert db2._frame is not first
    assert len(db2.frame) == 3


def test_get_database_factory(marker_tsv):
    db = get_database("all_cell_marker", path=marker_tsv)
    assert db.frame.shape == (3, 22)
