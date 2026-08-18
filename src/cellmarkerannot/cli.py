"""Command-line interface for cellmarkerannot.

``main`` / ``build_parser`` are implemented so that ``--version`` and ``--help``
work immediately; the ``query`` / ``annotate`` command handlers are stubs.
"""

from __future__ import annotations

import argparse
from typing import Sequence

from cellmarkerannot.__version__ import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser with ``query`` and ``annotate`` subcommands."""
    parser = argparse.ArgumentParser(
        prog="cellmarkerannot",
        description=(
            "Cell-type annotation toolkit built on the CellMarker 3.0 marker database."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    query = sub.add_parser("query", help="query the CellMarker database")
    query.add_argument(
        "--dataset",
        default="all_cell_marker",
        help="dataset name (default: all_cell_marker)",
    )
    query.add_argument("--species", help="filter by species (Human / Mouse)")
    query.add_argument(
        "--tissue-class", dest="tissue_class", help="filter by tissue class"
    )
    query.add_argument(
        "--tissue-type", dest="tissue_type", help="filter by tissue type"
    )
    query.add_argument("--cell-name", dest="cell_name", help="filter by cell type name")
    query.add_argument("--marker", help="filter by marker gene")
    query.add_argument(
        "--marker-source", dest="marker_source", help="filter by marker source"
    )
    query.add_argument(
        "--limit", type=int, default=20, help="max rows to print (default: 20)"
    )
    query.add_argument(
        "-o", "--output", help="write the full result to this TSV path"
    )

    annotate = sub.add_parser("annotate", help="annotate an AnnData .h5ad file")
    annotate.add_argument("--input", required=True, help="path to .h5ad (AnnData)")
    annotate.add_argument(
        "--dataset",
        default="all_cell_marker",
        help="dataset name (default: all_cell_marker)",
    )
    annotate.add_argument(
        "-o", "--output", required=True, help="path for the annotated .h5ad or .csv result"
    )
    annotate.add_argument("--layer", help="X layer to use for expression")
    annotate.add_argument(
        "--min-frac",
        dest="min_frac",
        type=float,
        default=0.0,
        help="minimum fraction of cells expressing a marker",
    )
    annotate.add_argument(
        "--min-cells",
        dest="min_cells",
        type=int,
        default=1,
        help="merge groups of N cells before scoring",
    )
    return parser


def cmd_query(args: argparse.Namespace) -> int:
    """Load a CellMarkerDB, apply query filters, print (and optionally save) rows."""
    raise NotImplementedError("cli.cmd_query")


def cmd_annotate(args: argparse.Namespace) -> int:
    """Load AnnData + CellMarkerDB, annotate cells, save the result."""
    raise NotImplementedError("cli.cmd_annotate")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch to the requested command. Returns an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "query":
        return cmd_query(args)
    if args.command == "annotate":
        return cmd_annotate(args)
    parser.error(f"unknown command: {args.command!r}")  # pragma: no cover
    return 2  # pragma: no cover
