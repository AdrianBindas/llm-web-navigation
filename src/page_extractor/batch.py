"""Extract the pruned tree of every step in dataset_import parquet files.

Steps of the given parquet files of one dataset (e.g. single_step and
multi_step) are extracted once. Output goes to <output_dir>/<dataset>/, where
the dataset is the name of the parquet's directory:

- trees/<trajectory>/<step>.html: the pruned tree;
- crops/<trajectory>/<step>/<element_id>.png: elements with visual content cut
  out of the screenshot;
- <name>.parquet per input file, with tree_path and crops (list of
  {element_id, crop_path}) relative to the dataset's output directory. The
  other path columns stay relative to the dataset directory.

A step whose tree file exists is not extracted again: its crops are read back
from disk, so an interrupted run continues where it stopped.
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
from bs4 import Tag
from PIL import Image

from .constants import MEDIA_TAGS
from .labels import interactibility
from .modification_rules import node_id_of
from .page_extractor import OutputConfig, PageExtractor

CROP_TAGS = MEDIA_TAGS - {"audio"}
# Form fields show their value as text, so they are never icon-only.
FORM_FIELD_TAGS = {"input", "select", "textarea", "option"}
PAGE_COLUMNS = ("html_path", "ax_path", "dom_path")
JOB_COLUMNS = ("id", "trajectory", "step_index", "screenshot_path", *PAGE_COLUMNS)
CROPS_TYPE = pl.List(pl.Struct({"element_id": pl.String, "crop_path": pl.String}))


def _is_image(tag):
    return tag.name in CROP_TAGS or tag.get("role", "").lower() == "img"


def crop_targets(soup, tree):
    """
    Elements whose look carries information: media (img, svg, video, canvas),
    role="img", and icon-only controls (interactible, not a form field, no
    text and no image inside, which would be cropped itself).
    """
    targets = []
    for tag in soup.find_all(True):
        if _is_image(tag):
            targets.append(tag)
            continue
        node = node_id_of(tag, tree)
        if (node is not None and interactibility(tree, node) is True
                and tag.name not in FORM_FIELD_TAGS and not tag.get_text(strip=True)
                and not tag.find(lambda t: isinstance(t, Tag) and _is_image(t))):
            targets.append(tag)
    return targets


def crop_elements(screenshot, soup, tree, crop_dir):
    """Save a crop of every target element with a box; return the cropped element ids."""
    cropped = []
    for tag in crop_targets(soup, tree):
        bounds = tag.get("data-bounds")
        if not bounds:
            continue
        x, y, w, h = (int(v) for v in bounds.split(","))
        left, top = max(x, 0), max(y, 0)
        right, bottom = min(x + w, screenshot.width), min(y + h, screenshot.height)
        if right <= left or bottom <= top:
            continue
        crop_dir.mkdir(parents=True, exist_ok=True)
        screenshot.crop((left, top, right, bottom)).save(crop_dir / f"{tag['data-node-id']}.png")
        cropped.append(tag["data-node-id"])
    return cropped


def extract_row(job):
    """Extract one step; return (tree_path, crops), both None for a step without a page."""
    dataset_dir, output_dir, row = job
    if not any(row[column] for column in PAGE_COLUMNS):
        return None, None
    step = Path(row["trajectory"]) / f"{row['step_index']:03d}"
    tree_path = output_dir / "trees" / step.with_suffix(".html")
    crop_dir = output_dir / "crops" / step

    if tree_path.exists():
        ids = re.findall(r'data-node-id="([^"]+)"', tree_path.read_text(encoding="utf-8"))
        cropped = [node for node in ids if (crop_dir / f"{node}.png").exists()]
    else:
        cropped = _extract(dataset_dir, row, tree_path, crop_dir)
    crops = [{"element_id": node, "crop_path": (crop_dir / f"{node}.png").relative_to(output_dir).as_posix()}
             for node in cropped]
    return tree_path.relative_to(output_dir).as_posix(), crops


def _extract(dataset_dir, row, tree_path, crop_dir):
    """Write the step's crops, then its tree (which marks the step as done); return the cropped ids."""
    def read(column):
        return (dataset_dir / row[column]).read_text(encoding="utf-8", errors="replace") if row[column] else None

    screenshot = viewport = None
    if row["screenshot_path"]:
        with Image.open(dataset_dir / row["screenshot_path"]) as image:
            screenshot = image.convert("RGB")
        viewport = {"width": screenshot.width, "height": screenshot.height}

    extractor = PageExtractor(output_config=OutputConfig(html_path=None, annotated_path=None))
    dom = read("dom_path")
    result = extractor.extract(dom=json.loads(dom) if dom else None, html=read("html_path"),
                               ax=read("ax_path"), viewport=viewport)
    cropped = [] if screenshot is None else crop_elements(screenshot, result.soup, result.parser, crop_dir)
    tree_path.parent.mkdir(parents=True, exist_ok=True)
    tree_path.write_text(result.html, encoding="utf-8")
    return cropped


def extract_parquets(paths, output_dir):
    """Extract every step of dataset_import parquet files into output_dir; return the written parquet paths."""
    by_dataset = {}
    for path in (Path(path).resolve() for path in paths):
        by_dataset.setdefault(path.parent, []).append(path)
    written = []
    for dataset_dir, dataset_paths in by_dataset.items():
        out_dir = Path(output_dir) / dataset_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        frames = [pl.read_parquet(path) for path in dataset_paths]
        steps = pl.concat([frame.select(JOB_COLUMNS) for frame in frames]).unique("id", maintain_order=True)
        jobs = [(dataset_dir, out_dir, row) for row in steps.iter_rows(named=True)]
        with ProcessPoolExecutor() as pool:
            results = list(pool.map(extract_row, jobs, chunksize=8))
        extracted = steps.select("id").with_columns(
            tree_path=pl.Series([tree for tree, _ in results], dtype=pl.String),
            crops=pl.Series([crops for _, crops in results], dtype=CROPS_TYPE),
        )
        for path, frame in zip(dataset_paths, frames):
            out_path = out_dir / path.name
            frame.join(extracted, on="id", how="left", maintain_order="left").write_parquet(out_path)
            written.append(out_path)
    return written
