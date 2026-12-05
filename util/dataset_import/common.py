"""Step schema, validation and output files shared by all imported datasets.

Every dataset is converted into the same layout under ``data/datasets/<name>/``::

    steps/<trajectory>/<step_index>/screenshot.<ext>
    steps/<trajectory>/<step_index>/page.html
    steps/<trajectory>/<step_index>/ax_tree.json     (WebChain only)
    single_step.parquet   steps with a step_query (no trajectory_query column)
    multi_step.parquet    whole trajectories with a trajectory_query, ``errors`` and ``trainable``
    invalid.parquet       steps breaking a restriction, with ``view`` and ``errors``

File paths in the parquet files are relative to the dataset directory.
Bounding boxes are ``[x, y, width, height]``, points ``[x, y]`` and motion
amounts ``[dx, dy]`` (positive is right / down) in screenshot pixels. See
``docs/data-processing.md``.
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import polars as pl
from bs4 import Tag

from page_extractor.page_sources import tree_from_ax, tree_from_html

ACTION_TYPES = (
    "click", "type", "hover", "press_key", "double_click", "right_click",
    "drag", "copy", "paste", "select", "scroll", "back", "navigate_to",
)
ELEMENT_ACTIONS = (
    "click", "type", "hover", "select", "double_click", "right_click", "drag", "copy", "paste", "press_key",
)
REQUIRED_FIELDS = {
    "type": "gt_text", "copy": "gt_text", "paste": "gt_text", "select": "gt_text", "press_key": "gt_key",
    "navigate_to": "gt_target_url", "scroll": "gt_motion", "drag": "gt_motion",
}
# Multi-step: errors that make the whole trajectory invalid; other errors only mark the step.
TRAJECTORY_ERRORS = ("step_index_gap", "no_observation")
# Actions that need neither a screenshot nor a page in multi-step.
NO_OBSERVATION_ACTIONS = ("navigate_to", "back")
# Page representation -> (file column, element column).
TREES = {
    "html": ("html_path", "gt_html_element"),
    "ax": ("ax_path", "gt_ax_element"),
    "dom": ("dom_path", "gt_dom_element"),
}
# Tag marking a step_origin_url that is not recorded in the source dataset.
INFERRED_ORIGIN_TAG = "inferred_origin_url"
# Page background: a step targeting it has no element target.
BACKGROUND_TAGS = ("html", "body")
TREE_LOADERS = {"html": tree_from_html, "ax": tree_from_ax}

SCHEMA = pl.Schema({
    "id": pl.String,
    "trajectory": pl.String,
    "origin_id": pl.String,
    "step_index": pl.Int32,
    "dataset": pl.String,
    "split": pl.String,
    "trajectory_query": pl.String,
    "step_query": pl.String,
    "base_website": pl.String,
    "step_origin_url": pl.String,
    "language": pl.String,
    "tags": pl.List(pl.String),
    "gt_action_type": pl.Enum(ACTION_TYPES),
    "gt_html_element": pl.String,
    "gt_dom_element": pl.String,
    "gt_ax_element": pl.String,
    "gt_bbox": pl.Array(pl.Float64, 4),
    "gt_point": pl.Array(pl.Float64, 2),
    "gt_text": pl.String,
    "gt_key": pl.String,
    "gt_target_url": pl.String,
    "gt_motion": pl.Array(pl.Float64, 2),
    "chain_of_thought": pl.String,
    "screenshot_path": pl.String,
    "width": pl.Int32,
    "height": pl.Int32,
    "html_path": pl.String,
    "ax_path": pl.String,
    "dom_path": pl.String,
})


def base_website(url: str) -> str:
    """``https://www.example.co.uk/site`` -> ``example.co.uk``."""
    return urlparse(url).netloc.lower().removeprefix("www.")


def option_text(select: Tag, value: str | None) -> str | None:
    """Visible text of the ``<option>`` under ``select`` whose value (or, without one, text) is ``value``."""
    for option in select.find_all("option"):
        text = " ".join(option.get_text().split())
        if value is not None and option.get("value", text) == value:
            return text or None
    return None


def step_dir(out_dir: Path, trajectory: str, step_index: int) -> Path:
    return out_dir / "steps" / trajectory / f"{step_index:03d}"


def relative(path: Path, out_dir: Path) -> str:
    return path.relative_to(out_dir).as_posix()


def steps_frame(rows: list[dict]) -> pl.DataFrame:
    """Type-check step rows against ``SCHEMA``; ``id`` is derived, missing fields are null.

    A zero-size bbox (an element that was not rendered) is left empty.
    """
    unknown = {key for row in rows for key in row} - set(SCHEMA)
    if unknown:
        raise ValueError(f"unknown step fields: {sorted(unknown)}")
    # Enum values are cast afterwards: building from rows would turn unknown values into nulls.
    as_strings = {name: pl.String if isinstance(dtype, pl.Enum) else dtype for name, dtype in SCHEMA.items()}
    frame = pl.DataFrame(rows, schema=as_strings, strict=True).cast(SCHEMA)
    width, height = pl.col("gt_bbox").arr.get(2), pl.col("gt_bbox").arr.get(3)
    return frame.with_columns(
        id=pl.format("{}/{}", "trajectory", pl.col("step_index").cast(pl.String).str.zfill(3)),
        gt_bbox=pl.when((width > 0) & (height > 0)).then(pl.col("gt_bbox")),
    ).sort("trajectory", "step_index")


def _row_rules() -> dict[str, pl.Expr]:
    action = pl.col("gt_action_type")
    is_element = action.is_in(ELEMENT_ACTIONS)
    has_location = pl.col("gt_bbox").is_not_null() | pl.col("gt_point").is_not_null()
    has_screenshot = pl.col("screenshot_path").is_not_null()
    width, height = pl.col("width"), pl.col("height")
    x, y, w, h = (pl.col("gt_bbox").arr.get(i) for i in range(4))
    px, py = pl.col("gt_point").arr.get(0), pl.col("gt_point").arr.get(1)
    bbox_outside = (x + w <= 0) | (y + h <= 0) | (x >= width) | (y >= height)
    point_outside = (px < 0) | (py < 0) | (px > width) | (py > height)
    return {
        "missing_required_field": pl.any_horizontal(
            (action == name) & pl.col(field).is_null() for name, field in REQUIRED_FIELDS.items()),
        "no_page_representation": pl.all_horizontal(pl.col(path).is_null() for path, _ in TREES.values()),
        "zero_motion": (pl.col("gt_motion").arr.get(0) == 0) & (pl.col("gt_motion").arr.get(1) == 0),
        "screenshot_without_size": has_screenshot & (pl.col("width").is_null() | pl.col("height").is_null()),
        "screenshot_without_location": is_element & has_screenshot & ~has_location,
        "location_without_screenshot": is_element & has_location & ~has_screenshot,
        "location_outside_screenshot": has_screenshot & (bbox_outside.fill_null(False) | point_outside.fill_null(False)),
        "tree_without_element": is_element & pl.any_horizontal(
            pl.col(path).is_not_null() & pl.col(element).is_null() for path, element in TREES.values()),
        "element_without_tree": is_element & pl.any_horizontal(
            pl.col(element).is_not_null() & pl.col(path).is_null() for path, element in TREES.values()),
    }


def element_in_tree(text: str, attribute: str, element: str) -> bool:
    """Whether an HTML attribute (``a="1"``) or AX JSON attribute (``"a": "1"``) holds the id."""
    value = re.escape(element)
    name = re.escape(attribute)
    return re.search(rf'\s{name}="{value}"|"{name}":\s*"{value}"', text) is not None


def _missing_elements(row: dict, out_dir: Path, attribute: str) -> bool:
    for path, element in TREES.values():
        if row[path] and row[element]:
            text = (out_dir / row[path]).read_text(encoding="utf-8", errors="replace")
            if not element_in_tree(text, attribute, row[element]):
                return True
    return False


def resolve_targets(steps: pl.DataFrame, out_dir: Path) -> pl.DataFrame:
    """Point element targets at elements the page extractor keeps.

    A part of an svg drawing (``path``, ``g``...) becomes its outermost
    ``<svg>``, which is kept as one image. A target on the page background
    (``<html>``, ``<body>``) is removed, so the step has no element target.
    """
    for kind in TREE_LOADERS:
        path, element = TREES[kind]
        targets = steps.filter(
            pl.col("gt_action_type").is_in(ELEMENT_ACTIONS) & pl.col(path).is_not_null() & pl.col(element).is_not_null())
        pages = targets.group_by(path).agg(pl.col(element).unique()).rows()
        jobs = [(kind, out_dir / page, ids) for page, ids in pages]
        with ProcessPoolExecutor() as pool:
            results = list(pool.map(_resolve_page, jobs, chunksize=8))
        resolved = pl.DataFrame(
            [(page, old, new) for (page, _), changes in zip(pages, results) for old, new in changes.items()],
            schema={path: pl.String, element: pl.String, "resolved": pl.String}, orient="row")
        # An empty resolved id marks a background target.
        steps = steps.join(resolved, on=[path, element], how="left", maintain_order="left").with_columns(
            pl.when(pl.col("resolved") == "").then(None)
            .otherwise(pl.coalesce("resolved", element)).alias(element),
        ).drop("resolved")
    return steps


def _resolve_page(job: tuple[str, Path, list[str]]) -> dict[str, str]:
    """Changed target ids of one page: the outermost svg id, or "" for the background."""
    kind, file, ids = job
    tree = TREE_LOADERS[kind](file.read_text(encoding="utf-8", errors="replace"))
    changes = {}
    for element in ids:
        index = tree.index_by_id.get(element)
        if index is None:
            continue
        if tree.tags[index] in BACKGROUND_TAGS:
            changes[element] = ""
        svg, node = None, tree.parents[index]
        while node != -1:
            if tree.tags[node] == "svg":
                svg = node
            node = tree.parents[node]
        if svg is not None:
            changes[element] = tree.ids[svg]
    return changes


def validate(steps: pl.DataFrame, out_dir: Path, attribute: str) -> pl.DataFrame:
    """Add an ``errors`` column listing the restrictions each step breaks.

    ``attribute`` names the element id attribute used in the dataset's trees.
    """
    rules = _row_rules()
    checked = steps.with_columns(
        errors=pl.concat_list(pl.when(rule).then(pl.lit(name)) for name, rule in rules.items()).list.drop_nulls(),
    )
    candidates = checked.filter(pl.col("gt_action_type").is_in(ELEMENT_ACTIONS))
    missing = {row["id"] for row in candidates.iter_rows(named=True) if _missing_elements(row, out_dir, attribute)}
    return _with_error(checked, missing, "element_not_in_tree")


def _with_error(steps: pl.DataFrame, ids: set[str], error: str) -> pl.DataFrame:
    return steps.with_columns(
        errors=pl.when(pl.col("id").is_in(list(ids)))
        .then(pl.col("errors").list.concat(pl.lit([error])))
        .otherwise(pl.col("errors")),
    )


def unknown_paste_sources(steps: pl.DataFrame, multi: bool) -> set[str]:
    """Ids of paste steps whose text is not visible to the model.

    Single-step: the pasted text must be in the step_query. Multi-step: in the
    trajectory_query, the step_query of this or an earlier step, or the
    gt_text of an earlier step.
    """
    unknown = set()
    for _, group in steps.sort("trajectory", "step_index").group_by("trajectory", maintain_order=True):
        seen = [group["trajectory_query"][0]] if multi else []
        for row in group.iter_rows(named=True):
            visible = seen + [row["step_query"]]
            text = (row["gt_text"] or "").strip()
            if row["gt_action_type"] == "paste" and text and not any(text in v for v in visible if v):
                unknown.add(row["id"])
            if multi:
                seen += [row["step_query"], row["gt_text"]]
    return unknown


def trajectory_errors(steps: pl.DataFrame) -> pl.DataFrame:
    """Add multi-step errors: gaps in step indices and steps without any observation."""
    index = pl.col("step_index")
    gap = (index.min() != 0) | (index.max() != pl.len() - 1) | (index.n_unique() != pl.len())
    no_observation = (~pl.col("gt_action_type").is_in(NO_OBSERVATION_ACTIONS) & pl.col("screenshot_path").is_null()
                      & pl.all_horizontal(pl.col(path).is_null() for path, _ in TREES.values()))
    none = pl.lit([], pl.List(pl.String))
    return steps.with_columns(errors=pl.concat_list(
        "errors",
        pl.when(gap.over("trajectory")).then(pl.lit(["step_index_gap"])).otherwise(none),
        pl.when(no_observation).then(pl.lit(["no_observation"])).otherwise(none),
    ))


def write_outputs(steps: pl.DataFrame, out_dir: Path, attribute: str) -> dict[str, int]:
    """Validate steps and write single_step, multi_step and invalid parquet files; return row counts.

    Single-step keeps only steps without errors. Multi-step keeps every trajectory without a
    trajectory error, with each step's ``errors`` and ``trainable`` (no errors).
    """
    checked = validate(resolve_targets(steps, out_dir), out_dir, attribute)
    single = checked.filter(pl.col("step_query").is_not_null())
    single = _with_error(single, unknown_paste_sources(single, multi=False), "paste_source_unknown")
    multi = checked.filter(pl.col("trajectory_query").is_not_null())
    multi = _with_error(multi, unknown_paste_sources(multi, multi=True), "paste_source_unknown")
    # In multi-step, steps that do not target an element (navigate_to, back, scroll) need no page.
    multi = trajectory_errors(multi.with_columns(
        errors=pl.when(pl.col("gt_action_type").is_in(ELEMENT_ACTIONS)).then(pl.col("errors"))
        .otherwise(pl.col("errors").list.eval(pl.element().filter(pl.element() != "no_page_representation"))),
    ))
    broken = pl.col("errors").list.eval(pl.element().is_in(TRAJECTORY_ERRORS)).list.any().any().over("trajectory")
    multi = multi.with_columns(broken=broken).with_columns(
        errors=pl.when(pl.col("broken") & (pl.col("errors").list.len() == 0))
        .then(pl.lit(["invalid_step_in_trajectory"]))
        .otherwise(pl.col("errors")),
    )
    valid = pl.col("errors").list.len() == 0
    outputs = {
        "single_step": single.filter(valid).drop("errors", "trajectory_query"),
        "multi_step": multi.filter(~pl.col("broken")).drop("broken").with_columns(trainable=valid),
        "invalid": pl.concat([
            single.filter(~valid).with_columns(view=pl.lit("single_step")),
            multi.filter(pl.col("broken")).drop("broken").with_columns(view=pl.lit("multi_step")),
        ]),
    }
    for name, frame in outputs.items():
        frame.write_parquet(out_dir / f"{name}.parquet")
    return {name: frame.height for name, frame in outputs.items()}
