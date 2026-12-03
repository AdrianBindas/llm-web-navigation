"""Stratified view of converted steps next to the raw samples they come from.

One step is drawn at random for every existing combination of action type,
page representation, dataset and split. A step with several representations
can be drawn for each of them.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

REPRESENTATIONS = {"screenshot": "screenshot_path", "html": "html_path", "ax": "ax_path", "dom": "dom_path"}
STRATA = ("gt_action_type", "representation", "dataset", "split")
MAX_VALUE_CHARS = 600


def stratified_sample(steps: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    """One random step per stratum, with its ``representation``."""
    by_representation = pl.concat([
        steps.filter(pl.col(column).is_not_null()).with_columns(representation=pl.lit(name))
        for name, column in REPRESENTATIONS.items()
    ])
    pick = pl.int_range(pl.len()).shuffle(seed=seed).over(STRATA) == 0
    return by_representation.filter(pick).sort(STRATA)


def short(value) -> str:
    if value is None:
        return "---NONE---"
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {short(v)}" for k, v in value.items()) + "}"
    text = repr(value)
    return text if len(text) <= MAX_VALUE_CHARS else text[:MAX_VALUE_CHARS] + "..."


def _format(title: str, row: dict | None) -> list[str]:
    if row is None:
        return [f"  {title}: not found"]
    return [f"  {title}:"] + [f"    {key}: {short(value)}" for key, value in row.items()]


def render(sample: pl.DataFrame, originals: dict[str, dict]) -> str:
    """Text listing each sampled step and its raw sample (keyed by ``dataset/origin_id``)."""
    lines = []
    for row in sample.iter_rows(named=True):
        stratum = " | ".join(str(row[column]) for column in STRATA)
        lines.append(f"=== {stratum}")
        lines += _format("converted", {k: v for k, v in row.items() if k != "representation"})
        lines += _format("original", originals.get(f"{row['dataset']}/{row['origin_id']}"))
        lines.append("")
    return "\n".join(lines)


def read_steps(out_dir: Path) -> pl.DataFrame:
    """Valid single-step and multi-step rows of a dataset, each step once."""
    frames = [pl.read_parquet(out_dir / f"{name}.parquet") for name in ("multi_step", "single_step")
              if (out_dir / f"{name}.parquet").exists()]
    return pl.concat(frames, how="diagonal_relaxed").unique("id", keep="first", maintain_order=True)
