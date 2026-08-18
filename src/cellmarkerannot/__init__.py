"""cellmarkerannot: cell-type annotation toolkit on the CellMarker 3.0 database."""

from cellmarkerannot.__version__ import __version__
from cellmarkerannot import resources
from cellmarkerannot._config import (
    COLUMNS,
    COLUMN_SPECS,
    DATA_DIR,
    DATASET_FILES,
    DATABASE_DIR,
    MANIFEST_FILE,
    PARQUET_FILES,
    SCHEMA_VERSION,
    get_database_path,
)
from cellmarkerannot.io import read_database
from cellmarkerannot.resources import iter_sources, read_dataset, read_parquet, resolve_source
from cellmarkerannot.db import CellMarkerDB, clear_cache, get_database
from cellmarkerannot.annotation import (
    SCORE_METHODS,
    annotate_cells,
    score_cell_types,
    score_cells,
    score_gene_list,
)
from cellmarkerannot.plotting import plot_gene_scores

__all__ = [
    "__version__",
    "COLUMNS",
    "COLUMN_SPECS",
    "DATA_DIR",
    "DATASET_FILES",
    "DATABASE_DIR",
    "MANIFEST_FILE",
    "PARQUET_FILES",
    "SCHEMA_VERSION",
    "get_database_path",
    "read_database",
    "iter_sources",
    "read_dataset",
    "read_parquet",
    "resolve_source",
    "CellMarkerDB",
    "clear_cache",
    "get_database",
    "SCORE_METHODS",
    "annotate_cells",
    "score_cell_types",
    "score_cells",
    "score_gene_list",
    "plot_gene_scores",
    "resources",
]
