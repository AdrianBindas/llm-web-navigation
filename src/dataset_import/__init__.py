"""Download web-navigation datasets and convert them to single-step and
multi-step parquet files (see :mod:`dataset_import.common`).

    from dataset_import import download, convert, view
    download("weblinx")           # demo subset; full=True for everything
    convert("weblinx")            # -> data/datasets/weblinx/*.parquet
    print(view(["weblinx"]))
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from . import aguvis, mind2web, webchain, weblinx
from .common import write_outputs
from .view import read_steps, render, stratified_sample

DATASETS = {"aguvis": aguvis, "mind2web": mind2web, "webchain": webchain, "weblinx": weblinx}
# Repo root: util/dataset_import/__init__.py -> parents[2].
DATASETS_DIR = Path(__file__).resolve().parents[2] / "data" / "datasets"


def raw_dir(name: str) -> Path:
    return DATASETS_DIR / "raw" / name


def download(name: str, full: bool = False) -> None:
    DATASETS[name].download(raw_dir(name), full)


def convert(name: str, full: bool = False) -> dict[str, int]:
    """Convert downloaded files; return the row counts of the written files."""
    module = DATASETS[name]
    out_dir = DATASETS_DIR / name
    steps = module.convert(raw_dir(name), out_dir, full)
    return write_outputs(steps, out_dir, module.ELEMENT_ATTRIBUTE)


def view(names: list[str], seed: int = 0, full: bool = False) -> str:
    """Stratified sample of converted steps, each shown with its raw sample."""
    parts = []
    for name in names:
        module = DATASETS[name]
        sample = stratified_sample(read_steps(DATASETS_DIR / name), seed)
        ids = sample["origin_id"].unique().to_list()
        raw = module.load(raw_dir(name), full).lazy()
        matched = raw.filter(pl.col(module.ORIGIN_COLUMN).cast(pl.String).is_in(ids)).collect()
        originals = {f"{name}/{row[module.ORIGIN_COLUMN]}": row for row in matched.iter_rows(named=True)}
        parts.append(render(sample, originals))
    return "\n".join(parts)


__all__ = ["DATASETS", "DATASETS_DIR", "convert", "download", "view"]
