"""Import WebChain (webagentlab/webchain) Seed/Demo SFT traces.

The demo is the 150-trace ``test_suite_150`` (split ``test``); the full
dataset adds the ``parts/part_*`` folders (split ``train``, without the test
traces). Each folder holds:

* ``metadata/actions.parquet`` -- one row per recorded step: action, CSS
  selector, element bbox and the URLs of that step's HTML and AX tree.
* ``metadata/traces.parquet`` -- the task query and website of each trace.
* ``sft/*.parquet`` -- viewport screenshots, stored as PNG bytes per sliding
  window, each followed by an assistant turn whose ``<gui_think>`` text is the
  step's chain of thought; ``metadata/windows.parquet`` maps them to steps.

HTML and AX trees are hosted on data.imean.tech; they are fetched once into
``<raw_dir>/fetched/`` and copied into each step.

Opened URLs (``launchApp`` steps) at the start of a trace give the first
step's ``step_origin_url``; later ones become ``navigate_to`` steps. Their URL
is in ``href`` or, when that is empty, in the step's instruction text
(``richLink``). Element ids are the ``data-imean-axt-id`` attributes, shared
by the HTML and the AX tree. Elements without one, or repeating an id used
earlier in the page, get a new id above the page's highest, written into the
step's ``page.html``. The target element is located with the step's CSS
selector, on a page with only an AX tree among the elements it mirrors.
WebChain has no step instruction, so steps are multi-step only.

Conversion rules:

* Each recorded action is one step with the recorded values. ``select``
  steps target the ``<select>`` holding the chosen ``<option>``; ``gt_text``
  is the text of the option whose value attribute is the recorded
  ``input_text``, read from the step's page. ``drag``
  steps have the recorded start location only: WebChain records no drag end,
  so they have no ``gt_motion``.
* Locations come from ``bbox_normalized`` (relative to the screenshot) when it
  is computed from ``imgMarkValue``. The other sources divide CSS pixels by
  the screenshot size, which is wrong on high-DPI screenshots, so they are
  recomputed from CSS pixels and the viewport, and dropped when the
  screenshot is not the viewport. Elements inside an ``<iframe>`` get no
  location: their coordinates are relative to the iframe.
"""

from __future__ import annotations

import html
import io
import json
import logging
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import polars as pl
import requests
from bs4 import BeautifulSoup
from huggingface_hub import snapshot_download
from PIL import Image
from soupsieve import SelectorSyntaxError

from page_extractor import HtmlBuilder
from page_extractor.page_sources import tree_from_ax

from .common import base_website, option_text, relative, step_dir, steps_frame

logger = logging.getLogger(__name__)

REPO_ID = "webagentlab/webchain"
SEED_DIR = "data/seed_sft"
TEST_SUITE = "test_suite_150"
METADATA = ("actions", "traces", "windows")
ELEMENT_ATTRIBUTE = "data-imean-axt-id"
ORIGIN_COLUMN = "source_step_id"
NO_INPUT_TEXT = "no input text"
FETCH_WORKERS = 16
VIEWPORT_TOLERANCE = 0.02  # relative difference of the x and y scale of a viewport screenshot

# Source action type -> schema action type. Other types are dropped.
ACTION_TYPES = {
    "click": "click", "type": "type", "hover": "hover", "drag": "drag",
    "select": "select", "press_enter": "press_key", "double_click": "double_click",
    "right_click": "right_click", "paste": "paste", "back": "back",
    "launchApp": "navigate_to",
}
NAVIGATIONS = ("back", "launchApp")
URL_PATTERN = re.compile(r'https?://[^\s"\\]+')
THINK_PATTERN = re.compile(r"<gui_think>(.*?)</gui_think>", re.DOTALL)
POSITIONAL_SELECTOR = re.compile(r":(nth-|first-|last-|only-)")


def download(raw_dir: Path, full: bool = False) -> None:
    patterns = [f"{SEED_DIR}/{TEST_SUITE}/*"]
    if full:
        patterns += [f"{SEED_DIR}/parts/*/metadata/{name}.parquet" for name in METADATA]
        patterns += [f"{SEED_DIR}/parts/*/sft/*.parquet"]
    snapshot_download(REPO_ID, repo_type="dataset", local_dir=raw_dir, allow_patterns=patterns)


def suite_dirs(raw_dir: Path, full: bool) -> list[tuple[Path, str]]:
    """Downloaded ``(folder, split)`` pairs."""
    dirs = [(raw_dir / SEED_DIR / TEST_SUITE, "test")]
    if full:
        dirs += [(path, "train") for path in sorted((raw_dir / SEED_DIR / "parts").glob("part_*"))]
    dirs = [(path, split) for path, split in dirs if (path / "metadata/actions.parquet").exists()]
    if not dirs:
        raise FileNotFoundError(f"no WebChain metadata in {raw_dir}; download it first")
    return dirs


def _read(raw_dir: Path, full: bool, name: str) -> pl.LazyFrame:
    """A metadata table of all folders, with ``split``; train rows of test traces are left out."""
    frames = [pl.scan_parquet(path / f"metadata/{name}.parquet").with_columns(split=pl.lit(split))
              for path, split in suite_dirs(raw_dir, full)]
    table = pl.concat(frames, how="diagonal_relaxed")
    key = "uid" if name == "traces" else "trace_uid"
    test = table.filter(pl.col("split") == "test")
    train = table.filter(pl.col("split") == "train").join(test.select(key), on=key, how="anti")
    return pl.concat([test, train])


def load(raw_dir: Path, full: bool = False) -> pl.LazyFrame:
    """Raw action rows, with their ``split``."""
    return _read(raw_dir, full, "actions")


def bbox_corners_to_xywh(corners: list[float]) -> list[float]:
    x1, y1, x2, y2 = corners
    return [x1, y1, x2 - x1, y2 - y1]


def assign_missing_ids(soup: BeautifulSoup) -> bool:
    """Give every element without a unique id a new one; return whether any changed."""
    elements = soup.find_all(True)
    ids = [int(e[ELEMENT_ATTRIBUTE]) for e in elements if e.get(ELEMENT_ATTRIBUTE, "").isdigit()]
    next_id = max(ids, default=0) + 1
    seen = set()
    changed = False
    for element in elements:
        current = element.get(ELEMENT_ATTRIBUTE, "")
        if not current.isdigit() or current in seen:
            current = str(next_id)
            element[ELEMENT_ATTRIBUTE] = current
            next_id += 1
            changed = True
        seen.add(current)
    return changed


def process_page(html_path: str, selector: str | None, action_type: str,
                 value: str | None = None) -> tuple[int | None, str | None, str | None]:
    """Assign missing ids in the page; return the target's id, the chosen option's text and the page language."""
    path = Path(html_path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    if assign_missing_ids(soup):
        path.write_text(str(soup), encoding="utf-8")

    root = soup.find("html")
    lang = root.get("lang") if root else None
    language = lang.replace("_", "-").split("-")[0].lower() if lang else None

    return (*find_target(soup, selector, action_type, value), language)


def locate_in_ax(ax_path: str, selector: str | None, action_type: str,
                 value: str | None = None) -> tuple[int | None, str | None]:
    """Target id and chosen option's text on a page with only an AX tree.

    The AX tree leaves out some elements, so positional selectors
    (``:nth-child``, ``:first-of-type``...) are not used and the selector must
    match exactly one element.
    """
    if not selector or POSITIONAL_SELECTOR.search(selector):
        return None, None
    soup = HtmlBuilder(tree_from_ax(Path(ax_path).read_text(encoding="utf-8"))).to_soup()
    return find_target(soup, selector, action_type, value, unique=True)


def find_target(soup: BeautifulSoup, selector: str | None, action_type: str, value: str | None,
                unique: bool = False) -> tuple[int | None, str | None]:
    """Id of the element the selector matches and, for select actions, the chosen option's text.

    Selectors of select actions point at the chosen ``<option>``; the target is its ``<select>``.
    """
    if not selector:
        return None, None
    try:
        matches = soup.select(selector, limit=2)
    except (SelectorSyntaxError, ValueError, NotImplementedError):
        return None, None
    if not matches or (unique and len(matches) > 1):
        return None, None
    element = matches[0]
    if action_type == "select" and element.name == "option":
        element = element.find_parent("select") or element
    if not element.get(ELEMENT_ATTRIBUTE, "").isdigit():
        return None, None
    text = option_text(element, value) if action_type == "select" else None
    return int(element[ELEMENT_ATTRIBUTE]), text


def locate_step(html_path: str | None, ax_path: str | None, selector: str | None, action_type: str,
                value: str | None) -> tuple[int | None, str | None, str | None]:
    """Target id, chosen option's text and page language of a step, from its HTML, else its AX tree."""
    if html_path:
        return process_page(html_path, selector, action_type, value)
    return (*locate_in_ax(ax_path, selector, action_type, value), None)


def _fetch(url: str, path: Path) -> bool:
    """Download into ``path`` through a temporary file, so an interrupted fetch leaves no file."""
    if path.exists():
        return True
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.RequestException as error:
        logger.warning("Fetching %s failed: %s", url, error)
        return False
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(response.content)
    partial.replace(path)
    return True


def assistant_turns(segments: list[dict]) -> list[str]:
    """Texts of the assistant turns in an SFT row, in order."""
    return [segments[i + 1]["text"] for i, segment in enumerate(segments[:-1])
            if segment.get("text") == "assistant\n"]


def opened_url(action: dict) -> str | None:
    """URL opened by a ``launchApp`` step: ``href``, else the URL in its instruction text."""
    if action["href"]:
        return action["href"]
    match = URL_PATTERN.search(json.loads(action["raw_step_json"]).get("richLink") or "")
    return match.group(0) if match else None


def split_trace(actions: list[dict]) -> tuple[str | None, list[dict]]:
    """Return ``(origin_url, actions)``; opened URLs before the first page action give the origin."""
    actions = sorted(actions, key=lambda a: int(a["source_step_index"]))
    actions = [a for a in actions if a["original_action_type"] in ACTION_TYPES]
    origin_url = None
    while actions and actions[0]["original_action_type"] == "launchApp":
        origin_url = opened_url(actions.pop(0)) or origin_url
    if origin_url is None and actions:
        origin_url = actions[0]["href"] or None
    return origin_url, actions


def _ground_truth(action: dict, target_url: str | None) -> dict:
    action_type = ACTION_TYPES[action["original_action_type"]]
    value = action["input_text"].strip()
    value = None if value in ("", NO_INPUT_TEXT) else value
    truth = {"gt_action_type": action_type}
    if action_type in ("type", "paste"):
        truth["gt_text"] = value
    elif action_type == "press_key":
        truth["gt_key"] = "Enter"
    elif action_type == "navigate_to":
        truth["gt_target_url"] = target_url
    return truth


def screenshot_viewport(action: dict) -> tuple[float, float] | None:
    """Viewport size in CSS pixels, if the screenshot shows exactly the viewport (at any pixel ratio)."""
    if not action["viewport"] or not action["image_width"]:
        return None
    viewport = json.loads(action["viewport"])
    scale_x = action["image_width"] / viewport["width"]
    scale_y = action["image_height"] / viewport["height"]
    if abs(scale_x - scale_y) > VIEWPORT_TOLERANCE * scale_x:
        return None
    return viewport["width"], viewport["height"]


def normalized_location(action: dict) -> tuple[list[float] | None, list[float] | None]:
    """Target bbox corners ``[x1, y1, x2, y2]`` and point, relative to the screenshot size."""
    if json.loads(action["raw_step_json"]).get("iframe"):
        return None, None
    viewport = screenshot_viewport(action)
    rect = json.loads(action["rect"]) if action["rect"] else None
    corners = None
    if action["bbox_source"] == "imgMarkValue":
        corners = json.loads(action["bbox_normalized"])
    elif action["bbox_source"] == "image_size" and viewport and rect:
        width, height = viewport
        corners = [rect["left"] / width, rect["top"] / height, rect["right"] / width, rect["bottom"] / height]

    point = None
    source = action["point_source"]
    if source == "bbox_center" and corners:
        point = [(corners[0] + corners[2]) / 2, (corners[1] + corners[3]) / 2]
    elif source == "client_xy_image_size" and viewport and action["client_x"] is not None:
        point = [action["client_x"] / viewport[0], action["client_y"] / viewport[1]]
    elif source == "rect_center_image_size" and viewport and rect:
        point = [(rect["left"] + rect["right"]) / 2 / viewport[0], (rect["top"] + rect["bottom"]) / 2 / viewport[1]]
    if point and source != "bbox_center":
        # As in WebChain's own normalization, a point outside the viewport is moved to its edge.
        point = [min(max(value, 0.0), 1.0) for value in point]
    return corners, point


def _location(action: dict, width: int, height: int) -> dict:
    """Target bbox and point in screenshot pixels."""
    corners, point = normalized_location(action)
    location = {}
    if corners:
        x, y, w, h = bbox_corners_to_xywh(corners)
        location["gt_bbox"] = [x * width, y * height, w * width, h * height]
    if point:
        location["gt_point"] = [point[0] * width, point[1] * height]
    return location


def _trace_steps(trace: dict, actions: list[dict]) -> list[tuple[dict, dict]]:
    """``(step row, source action)`` pairs of one trace."""
    origin_url, actions = split_trace(actions)
    page_url = origin_url
    steps = []
    for index, action in enumerate(actions):
        source_type = action["original_action_type"]
        next_href = actions[index + 1]["href"] if index + 1 < len(actions) else None
        target_url = (opened_url(action) or next_href) if source_type == "launchApp" else None
        # For navigation and back, href is the page reached, not the page acted on.
        if source_type not in NAVIGATIONS:
            page_url = action["href"] or None
        steps.append(({
            "trajectory": trace["uid"],
            "origin_id": str(action["source_step_id"]),
            "step_index": index,
            "dataset": "webchain",
            "split": trace["split"],
            "trajectory_query": trace["query"].removeprefix("- ").strip(),
            "base_website": base_website(origin_url or f"https://{trace['primary_host']}/"),
            "step_origin_url": page_url,
            "tags": [trace["intent_type"], trace["web_type"]],
            **_ground_truth(action, target_url),
        }, action))
        if source_type == "launchApp":
            page_url = target_url
        elif source_type == "back":
            page_url = None
    return steps


def _write_screenshots(suite: Path, by_turn: dict[tuple[str, int], dict], out_dir: Path) -> None:
    """Write each step's screenshot and set its size and chain of thought."""
    windows = {w["window_uid"]: w for w in pl.read_parquet(suite / "metadata/windows.parquet").iter_rows(named=True)}
    sft = pl.scan_parquet(sorted((suite / "sft").glob("*.parquet"))).select("uid", "images", "inputs")
    for batch in sft.collect_batches(chunk_size=4):
        for row in batch.iter_rows(named=True):
            window = windows[row["uid"]]
            start = int(window["start_sft_turn_index"])
            for offset, blob in enumerate(row["images"]):
                step = by_turn.get((window["trace_uid"], start + offset))
                if step is None:
                    continue
                picture = Image.open(io.BytesIO(blob))
                directory = step_dir(out_dir, step["trajectory"], step["step_index"])
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f"screenshot.{picture.format.lower()}"
                path.write_bytes(blob)
                step.update(screenshot_path=relative(path, out_dir), width=picture.width, height=picture.height)
            for offset, text in enumerate(assistant_turns(json.loads(row["inputs"]))):
                step = by_turn.get((window["trace_uid"], start + offset))
                match = THINK_PATTERN.search(text)
                if step is not None and match:
                    step["chain_of_thought"] = html.unescape(match.group(1).strip())


def _fetch_pages(pending: list[tuple[dict, dict]], cache: Path, out_dir: Path) -> None:
    """Fetch HTML and AX trees into the cache and copy them into the step folders."""
    wanted = []
    for step, action in pending:
        for key, url_column, name in (("html_path", "html_dom_url", "page.html"),
                                      ("ax_path", "ax_tree_url", "ax_tree.json")):
            if action[url_column]:
                wanted.append((step, key, action[url_column], name))

    logger.info("Fetching %d HTML / AX tree files", len(wanted))
    with ThreadPoolExecutor(FETCH_WORKERS) as pool:
        fetched = list(pool.map(lambda w: _fetch(w[2], cache / w[2].rsplit("/", 1)[-1]), wanted))

    for (step, key, url, name), ok in zip(wanted, fetched):
        if ok:
            directory = step_dir(out_dir, step["trajectory"], step["step_index"])
            directory.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cache / url.rsplit("/", 1)[-1], directory / name)
            step[key] = relative(directory / name, out_dir)


def _locate_elements(pending: list[tuple[dict, dict]], out_dir: Path) -> None:
    """Set the target element id (in HTML and AX tree) and the page language."""
    with_page = [(s, a) for s, a in pending if s.get("html_path") or s.get("ax_path")]

    def path(step, key):
        return str(out_dir / step[key]) if step.get(key) else None

    with ProcessPoolExecutor() as pool:
        results = pool.map(
            locate_step,
            [path(s, "html_path") for s, _ in with_page],
            [path(s, "ax_path") for s, _ in with_page],
            [a["selector"].strip() or None for _, a in with_page],
            [s["gt_action_type"] for s, _ in with_page],
            [a["input_text"].strip() for _, a in with_page],
            chunksize=8,
        )
        for (step, action), (element_id, text, language) in zip(with_page, results):
            step["language"] = language
            if step["gt_action_type"] == "select":
                step["gt_text"] = text
            if element_id is not None and action["original_action_type"] not in NAVIGATIONS:
                if step.get("html_path"):
                    step["gt_html_element"] = str(element_id)
                if step.get("ax_path"):
                    step["gt_ax_element"] = str(element_id)


def convert(raw_dir: Path, out_dir: Path, full: bool = False) -> pl.DataFrame:
    cache = raw_dir / "fetched"
    cache.mkdir(exist_ok=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)

    traces = {t["uid"]: t for t in _read(raw_dir, full, "traces").collect().iter_rows(named=True)}
    actions = load(raw_dir, full).collect()
    pending = []
    for (trace_uid,), group in actions.group_by("trace_uid", maintain_order=True):
        pending += _trace_steps(traces[trace_uid], group.to_dicts())

    by_turn = {(a["trace_uid"], int(a["sft_turn_index"])): step for step, a in pending
               if a["included_in_sft"] and a["sft_turn_index"] not in (None, "")}
    for suite, _ in suite_dirs(raw_dir, full):
        logger.info("Writing screenshots of %s", suite.name)
        _write_screenshots(suite, by_turn, out_dir)
    for step, action in pending:
        if step.get("screenshot_path") and action["original_action_type"] not in NAVIGATIONS:
            step.update(_location(action, step["width"], step["height"]))

    _fetch_pages(pending, cache, out_dir)
    logger.info("Assigning element ids and locating targets")
    _locate_elements(pending, out_dir)
    return steps_frame([step for step, _ in pending])
