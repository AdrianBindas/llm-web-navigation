"""Import the WebChain (webagentlab/webchain) 150-trajectory test suite.

Source files (Seed/Demo SFT package):

* ``metadata/actions.parquet`` -- one row per recorded step: action, CSS
  selector, element bbox and the URLs of that step's HTML and AX tree.
* ``sft/test_suite_150.parquet`` -- viewport screenshots, stored as PNG bytes
  per sliding window, each followed by an assistant turn whose
  ``<gui_think>`` text is the step's rationale; ``metadata/windows.parquet``
  maps them to steps.

HTML and AX trees are hosted on data.imean.tech; they are fetched once into
``<raw_dir>/fetched/`` and copied into each step.

Opened URLs (``launchApp`` steps) at the start of a trace give the
trajectory's ``origin_url``; later ones become ``navigate_to`` steps. Their URL
is in ``href`` or, when that is empty, in the step's instruction text
(``richLink``). Element ids are the ``data-imean-axt-id`` attributes of the HTML.
Elements without one, or repeating an id used earlier in the page, get a new
id above the page's highest, written into the step's ``page.html``, so every
element has a unique id. The target element is
located with the step's CSS selector.
"""

from __future__ import annotations

import html
import io
import json
import logging
import re
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from bs4 import BeautifulSoup
from huggingface_hub import snapshot_download
from PIL import Image
from soupsieve import SelectorSyntaxError

from .common import base_website, ground_truth, relative, step_dir, write_views

logger = logging.getLogger(__name__)

REPO_ID = "webagentlab/webchain"
SUITE_DIR = "data/seed_sft/test_suite_150"
ID_ATTRIBUTE = "data-imean-axt-id"
NO_INPUT_TEXT = "no input text"
FETCH_WORKERS = 16

# Source action type -> schema action type. Other types are dropped.
ACTION_TYPES = {
    "click": "click", "type": "type", "hover": "hover", "drag": "drag",
    "select": "select", "press_enter": "press_key", "double_click": "double_click",
    "right_click": "right_click", "paste": "paste", "back": "back",
    "launchApp": "navigate_to",
}
URL_PATTERN = re.compile(r'https?://[^\s"\\]+')
THINK_PATTERN = re.compile(r"<gui_think>(.*?)</gui_think>", re.DOTALL)


def download(raw_dir: Path) -> None:
    snapshot_download(
        REPO_ID, repo_type="dataset", local_dir=raw_dir,
        allow_patterns=[f"{SUITE_DIR}/*"],
    )


def bbox_corners_to_xywh(corners: list[float]) -> list[float]:
    x1, y1, x2, y2 = corners
    return [x1, y1, x2 - x1, y2 - y1]


def assign_missing_ids(soup: BeautifulSoup) -> bool:
    """Give every element without a unique id a new one; return whether any changed."""
    elements = soup.find_all(True)
    ids = [int(e[ID_ATTRIBUTE]) for e in elements if e.get(ID_ATTRIBUTE, "").isdigit()]
    next_id = max(ids, default=0) + 1
    seen = set()
    changed = False
    for element in elements:
        current = element.get(ID_ATTRIBUTE, "")
        if not current.isdigit() or current in seen:
            current = str(next_id)
            element[ID_ATTRIBUTE] = current
            next_id += 1
            changed = True
        seen.add(current)
    return changed


def process_page(html_path: str, selector: str | None, action_type: str) -> tuple[int | None, str | None]:
    """Assign missing ids in the page; return the target's id and the page language."""
    path = Path(html_path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    if assign_missing_ids(soup):
        path.write_text(str(soup), encoding="utf-8")

    root = soup.find("html")
    lang = root.get("lang") if root else None
    language = lang.replace("_", "-").split("-")[0].lower() if lang else None

    element = None
    if selector:
        try:
            element = soup.select_one(selector)
        except (SelectorSyntaxError, ValueError, NotImplementedError):
            element = None
    # Selectors of select actions point at the chosen <option>; the target is its <select>.
    if element is not None and action_type == "select" and element.name == "option":
        element = element.find_parent("select") or element
    return (int(element[ID_ATTRIBUTE]) if element is not None else None), language


def _fetch(url: str, path: Path) -> bool:
    if path.exists():
        return True
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.RequestException as error:
        logger.warning("Fetching %s failed: %s", url, error)
        return False
    path.write_bytes(response.content)
    return True


def _screenshots(suite: Path) -> tuple[dict[tuple[str, int], bytes], dict[tuple[str, int], str]]:
    """Map ``(trace_uid, sft_turn_index)`` to PNG bytes and to the rationale."""
    windows = {w["window_uid"]: w for w in pq.read_table(suite / "metadata/windows.parquet").to_pylist()}
    images, rationales = {}, {}
    sft = pq.ParquetFile(suite / "sft/test_suite_150.parquet")
    for batch in sft.iter_batches(batch_size=4, columns=["uid", "images", "inputs"]):
        for row in batch.to_pylist():
            window = windows[row["uid"]]
            start = int(window["start_sft_turn_index"])
            for offset, blob in enumerate(row["images"]):
                images[(window["trace_uid"], start + offset)] = blob
            for offset, text in enumerate(assistant_turns(json.loads(row["inputs"]))):
                match = THINK_PATTERN.search(text)
                if match:
                    rationales[(window["trace_uid"], start + offset)] = html.unescape(match.group(1).strip())
    return images, rationales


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


def _element(action: dict, size: tuple[int, int] | None) -> dict | None:
    if action["original_action_type"] in ("back", "launchApp"):
        return None
    bbox = point = None
    if size is not None:
        w, h = size
        if action["bbox_normalized"]:
            x, y, bw, bh = bbox_corners_to_xywh(json.loads(action["bbox_normalized"]))
            bbox = [x * w, y * h, bw * w, bh * h]
        if action["normalized_x"] not in (None, ""):
            point = [float(action["normalized_x"]) / 1000 * w, float(action["normalized_y"]) / 1000 * h]
    if not (action["selector"].strip() or bbox or point):
        return None
    return {"element_id": None, "bbox": bbox, "point": point}


def _ground_truth(action: dict, element: dict | None, target_url: str | None) -> dict:
    action_type = ACTION_TYPES[action["original_action_type"]]
    value = action["input_text"].strip()
    value = None if value in ("", NO_INPUT_TEXT) else value
    if action_type in ("type", "paste"):
        return ground_truth(action_type, element, text=value)
    if action_type == "select":
        return ground_truth(action_type, element, option=value)
    if action_type == "press_key":
        return ground_truth(action_type, element, key="Enter")
    if action_type == "navigate_to":
        return ground_truth(action_type, target_url=target_url)
    return ground_truth(action_type, element)


def convert(raw_dir: Path, out_dir: Path) -> tuple[int, int]:
    suite = raw_dir / SUITE_DIR
    cache = raw_dir / "fetched"
    cache.mkdir(exist_ok=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)

    traces = pq.read_table(suite / "metadata/traces.parquet").to_pylist()
    actions_by_trace = defaultdict(list)
    for action in pq.read_table(suite / "metadata/actions.parquet").to_pylist():
        actions_by_trace[action["trace_uid"]].append(action)
    logger.info("Loading screenshots")
    images, rationales = _screenshots(suite)

    trajectories = []
    pending = []  # (step, source action) pairs whose files are filled in below
    for trace in traces:
        origin_url, actions = split_trace(actions_by_trace[trace["uid"]])
        trajectory = {
            "trajectory": trace["uid"],
            "dataset": "webchain",
            "split": "test",
            "query": trace["query"].removeprefix("- ").strip(),
            "base_website": base_website(origin_url or f"https://{trace['primary_host']}/"),
            "origin_url": origin_url,
            "tags": [trace["intent_type"], trace["web_type"]],
            "steps": [],
        }
        for index, action in enumerate(actions):
            next_href = actions[index + 1]["href"] if index + 1 < len(actions) else None
            step = _step(action, next_href, images, rationales, out_dir, trace["uid"], index)
            trajectory["steps"].append(step)
            pending.append((step, action))
        trajectories.append(trajectory)

    _fetch_pages(pending, cache, out_dir)

    logger.info("Assigning element ids and locating targets")
    with_html = [(s, a) for s, a in pending if s["html_path"]]
    with ProcessPoolExecutor() as pool:
        results = pool.map(
            process_page,
            [str(out_dir / s["html_path"]) for s, _ in with_html],
            [a["selector"].strip() or None for _, a in with_html],
            [s["ground_truth"]["action_type"] for s, _ in with_html],
            chunksize=8,
        )
        for (step, _), (element_id, language) in zip(with_html, results):
            step["language"] = language
            if step["ground_truth"]["element"] is not None:
                step["ground_truth"]["element"]["element_id"] = element_id

    return write_views(out_dir, trajectories)


def _step(action: dict, next_href: str | None, images: dict, rationales: dict, out_dir: Path,
          trajectory_id: str, index: int) -> dict:
    directory = step_dir(out_dir, trajectory_id, index)
    screenshot = None
    image = rationale = None
    if action["included_in_sft"] and action["sft_turn_index"] not in (None, ""):
        key = (action["trace_uid"], int(action["sft_turn_index"]))
        image, rationale = images.get(key), rationales.get(key)
    if image is not None:
        directory.mkdir(parents=True, exist_ok=True)
        picture = Image.open(io.BytesIO(image))
        path = directory / f"screenshot.{picture.format.lower()}"
        path.write_bytes(image)
        screenshot = {"path": relative(path, out_dir), "width": picture.width, "height": picture.height}

    size = (screenshot["width"], screenshot["height"]) if screenshot else None
    # For navigation and back, href is the page reached, not the page acted on.
    navigation = action["original_action_type"] in ("back", "launchApp")
    target_url = (opened_url(action) or next_href) if action["original_action_type"] == "launchApp" else None
    return {
        "step_index": index,
        "url": None if navigation else (action["href"] or None),
        "language": None,
        "ground_truth": _ground_truth(action, _element(action, size), target_url),
        "screenshot": screenshot,
        "html_path": None,
        "ax_path": None,
        "dom_path": None,
        "rationale": rationale,
        "_dir": directory,
    }


def _fetch_pages(pending: list, cache: Path, out_dir: Path) -> None:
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
            step["_dir"].mkdir(parents=True, exist_ok=True)
            target = step["_dir"] / name
            shutil.copyfile(cache / url.rsplit("/", 1)[-1], target)
            step[key] = relative(target, out_dir)
    for step, _ in pending:
        step.pop("_dir", None)
