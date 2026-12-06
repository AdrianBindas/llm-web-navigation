"""Import WebLINX (McGill-NLP/WebLINX-full).

The demo takes the first ``DEMO_PER_SPLIT`` demonstrations of each split; the
full dataset takes all of them. Each demonstration is a chat between an
instructor and a navigator, recorded in ``replay.json`` as chat turns and
browser turns. Browser turns name the page snapshot (``pages/``) and
screenshot (``screenshots/``) taken for them. Only the files used by browser
turns are downloaded; videos are skipped.

The trajectory query is the demonstration's one-sentence description; each
step's query is the latest instructor message before it. Elements are
identified by ``data-webtasks-id`` strings; every element of a step's
``page.html`` is numbered with an int ``data-element-id``, used as the
element id. Elements shown in the screenshot get their box from
``bboxes/bboxes-<n>.json`` (recorded for ``pages/page-<n>-<k>.html``) as a
``bounding_box_rect="x,y,w,h"`` attribute, as in Mind2Web pages. The boxes
are recorded in CSS pixels and are multiplied by the turn's ``zoomLevel`` to
screenshot pixels, the unit of ``gt_bbox``. Some box files were recorded for
another state of the page; a page gets boxes only when at least
``MIN_BBOX_MATCH`` of the recorded elements are in it.

Conversion rules:

* ``scroll`` turns record the scrolled amount (``scrollX``, ``scrollY``),
  already in screenshot pixels; it is the ``gt_motion``.
* ``change`` turns on a ``<select>`` are ``select`` steps; ``value`` is the
  chosen option's value attribute and ``gt_text`` is that option's text, read
  from the recorded element.
* Page loads caused by a link or form are dropped; typed or searched URLs are
  ``navigate_to`` steps (without page or screenshot), or the first step's
  ``step_origin_url`` before the first page action.
* A ``submit`` right after a click is that click's effect and is dropped;
  other submits are an Enter key press. A ``paste`` next to a ``textInput``
  of the same text is the same input and is dropped.
* ``copy`` turns are ``copy`` steps; ``gt_text`` is the copied text
  (``selected``).
* Tab actions have no schema action and are dropped.
* Screenshots marked ``broken`` are not used.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import polars as pl
from bs4 import BeautifulSoup
from huggingface_hub import hf_hub_download
from langdetect import DetectorFactory, LangDetectException, detect
from PIL import Image

from .common import base_website, option_text, relative, step_dir, steps_frame

logger = logging.getLogger(__name__)

REPO_ID = "McGill-NLP/WebLINX-full"
# iid_all is left out: it repeats demonstrations of other splits.
SPLITS = ("train", "valid", "test_iid", "test_cat", "test_geo", "test_vis", "test_web")
DEMO_PER_SPLIT = 10
ELEMENT_ATTRIBUTE = "data-element-id"
ORIGIN_COLUMN = "uid"
DOWNLOAD_WORKERS = 16
UID_ATTRIBUTE = "data-webtasks-id"
BBOX_ATTRIBUTE = "bounding_box_rect"
MIN_BBOX_MATCH = 0.9
NAVIGATION_TRANSITIONS = ("typed", "generated")  # address bar URL or search
LANGUAGE_SAMPLE_CHARS = 3000

INTENTS = {
    "click": "click", "hover": "hover", "textInput": "type", "paste": "paste",
    "scroll": "scroll", "submit": "press_key", "load": "navigate_to", "change": "select", "copy": "copy",
}

DetectorFactory.seed = 0


def _demos(raw_dir: Path, full: bool) -> list[tuple[str, str]]:
    """``(split, demo)`` pairs of the demo or full dataset."""
    names = json.loads((raw_dir / "splits.json").read_text(encoding="utf-8"))
    limit = None if full else DEMO_PER_SPLIT
    return [(split, demo) for split in SPLITS for demo in names[split][:limit]]


def bboxes_name(page: str) -> str:
    """``page-3-1.html`` -> ``bboxes-3.json``, the boxes WebLINX recorded for that page."""
    return f"bboxes-{re.match(r'page-(\d+)-', page).group(1)}.json"


def _browser_turns(demo_dir: Path) -> list[dict]:
    replay = json.loads((demo_dir / "replay.json").read_text(encoding="utf-8"))
    return [turn for turn in replay["data"] if turn["type"] == "browser"]


def _download_files(raw_dir: Path, paths: list[str]) -> None:
    missing = [p for p in paths if not (raw_dir / p).exists()]
    logger.info("Downloading %d of %d files", len(missing), len(paths))

    def fetch(path: str) -> None:
        try:
            hf_hub_download(REPO_ID, path, repo_type="dataset", local_dir=raw_dir)
        except Exception as error:  # noqa: BLE001 - a missing file only drops its step
            logger.warning("Downloading %s failed: %s", path, error)

    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
        list(pool.map(fetch, missing))


def download(raw_dir: Path, full: bool = False) -> None:
    hf_hub_download(REPO_ID, "splits.json", repo_type="dataset", local_dir=raw_dir)
    demos = [demo for _, demo in _demos(raw_dir, full)]
    _download_files(raw_dir, [f"demonstrations/{d}/{name}" for d in demos
                              for name in ("replay.json", "form.json")])
    files = set()
    for demo in demos:
        demo_dir = raw_dir / "demonstrations" / demo
        if not (demo_dir / "replay.json").exists():
            continue
        for turn in _browser_turns(demo_dir):
            state = turn["state"]
            if state.get("page"):
                files.add(f"demonstrations/{demo}/pages/{state['page']}")
                files.add(f"demonstrations/{demo}/bboxes/{bboxes_name(state['page'])}")
            if state.get("screenshot") and state.get("screenshot_status") != "broken":
                files.add(f"demonstrations/{demo}/screenshots/{state['screenshot']}")
    _download_files(raw_dir, sorted(files))


def load(raw_dir: Path, full: bool = False) -> pl.DataFrame:
    """One row per replay turn (as JSON), with its demonstration's split and form."""
    rows = []
    for split, demo in _demos(raw_dir, full):
        demo_dir = raw_dir / "demonstrations" / demo
        if not (demo_dir / "replay.json").exists():
            logger.warning("Demonstration %s is not downloaded", demo)
            continue
        form = json.loads((demo_dir / "form.json").read_text(encoding="utf-8"))
        replay = json.loads((demo_dir / "replay.json").read_text(encoding="utf-8"))
        for index, turn in enumerate(replay["data"]):
            rows.append({"uid": f"{demo}/{index}", "split": split, "demo": demo, "turn_index": index,
                         "description": form["description"], "tasks": form["tasks"],
                         "turn": json.dumps(turn, ensure_ascii=False)})
    if not rows:
        raise FileNotFoundError(f"no WebLINX demonstrations in {raw_dir}; download them first")
    return pl.DataFrame(rows)


def _action_type(browser: list[dict], index: int) -> str | None:
    action = browser[index]["action"]
    intent, arguments = action["intent"], action["arguments"]
    if intent not in INTENTS:
        return None
    if intent == "load" and arguments["properties"].get("transitionType") not in NAVIGATION_TRANSITIONS:
        return None
    if intent == "submit" and index > 0 and browser[index - 1]["action"]["intent"] == "click":
        return None
    if intent == "change" and (arguments.get("element") or {}).get("tagName") != "SELECT":
        return None
    if intent == "paste":
        pasted = (arguments.get("pasted") or "").strip()
        neighbours = [browser[j]["action"] for j in (index - 1, index + 1) if 0 <= j < len(browser)]
        if pasted and any(n["intent"] == "textInput" and pasted in (n["arguments"].get("text") or "")
                          for n in neighbours):
            return None
    return INTENTS[intent]


def select_actions(turns: list[dict]) -> tuple[str | None, list[dict]]:
    """Return ``(origin_url, actions)``; each action holds its turn, type and instruction."""
    browser, instructions = [], []
    instruction = None
    for turn in turns:
        if turn["type"] == "chat":
            if turn["speaker"] == "instructor":
                instruction = turn["utterance"].strip()
        else:
            browser.append(turn)
            instructions.append(instruction)
    actions = []
    for index, turn in enumerate(browser):
        action_type = _action_type(browser, index)
        if action_type:
            actions.append({"turn": turn, "action_type": action_type, "query": instructions[index]})
    origin_url = None
    while actions and actions[0]["action_type"] == "navigate_to":
        origin_url = _url(actions.pop(0)["turn"]) or origin_url
    if origin_url is None and actions:
        origin_url = _url(actions[0]["turn"])
    return origin_url, actions


def _url(turn: dict) -> str | None:
    return turn["action"]["arguments"]["metadata"]["url"] or None


def scroll_motion(action: dict) -> list[float]:
    """``[scrollX, scrollY]`` of a ``scroll`` turn."""
    return [float(action["arguments"]["scrollX"]), float(action["arguments"]["scrollY"])]


def page_language(soup: BeautifulSoup) -> str | None:
    """``"en"`` or ``"non-en"``, detected from the page text."""
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    try:
        return "en" if detect(soup.get_text(" ", strip=True)[:LANGUAGE_SAMPLE_CHARS]) == "en" else "non-en"
    except LangDetectException:
        return None


def process_page(html_path: str, uid: str | None, bboxes_path: str, zoom: float = 1) -> tuple[int | None, str | None]:
    """
    Number every element in the page and add the recorded boxes, scaled by the browser zoom from CSS to
    screenshot pixels; return the target's number and the page language.
    """
    path = Path(html_path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    bboxes = Path(bboxes_path)
    boxes = json.loads(bboxes.read_text(encoding="utf-8")) if bboxes.exists() else {}
    uids = {element.get(UID_ATTRIBUTE) for element in soup.find_all(True)}
    if boxes and sum(uid in uids for uid in boxes) < MIN_BBOX_MATCH * len(boxes):
        boxes = {}
    target = None
    for number, element in enumerate(soup.find_all(True), start=1):
        element[ELEMENT_ATTRIBUTE] = str(number)
        box = boxes.get(element.get(UID_ATTRIBUTE))
        if box:
            element[BBOX_ATTRIBUTE] = ",".join(str(round(box[k] * zoom, 2)) for k in ("x", "y", "width", "height"))
        if target is None and uid and element.get(UID_ATTRIBUTE) == uid:
            target = number
    path.write_text(str(soup), encoding="utf-8")
    return target, page_language(soup)


def convert(raw_dir: Path, out_dir: Path, full: bool = False) -> pl.DataFrame:
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    rows = []
    pages = []  # (step, html path, target uid, bboxes path, zoom)
    for (split, demo), group in load(raw_dir, full).group_by("split", "demo", maintain_order=True):
        demo_dir = raw_dir / "demonstrations" / demo
        turns = [{**json.loads(turn), "uid": uid} for uid, turn in zip(group["uid"], group["turn"])]
        origin_url, actions = select_actions(turns)
        page_url = origin_url
        for index, action in enumerate(actions):
            step, uid = _step(action, demo_dir, step_dir(out_dir, demo, index), out_dir)
            if step["gt_action_type"] == "navigate_to":
                step["step_origin_url"] = page_url
                page_url = step["gt_target_url"]
            else:
                page_url = step["step_origin_url"]
            step.update({
                "trajectory": demo,
                "step_index": index,
                "dataset": "weblinx",
                "split": split,
                "trajectory_query": group["description"][0].strip(),
                "base_website": base_website(origin_url) if origin_url else None,
                "tags": list(group["tasks"][0]),
            })
            rows.append(step)
            if step.get("html_path"):
                bboxes = demo_dir / "bboxes" / bboxes_name(action["turn"]["state"]["page"])
                metadata = action["turn"]["action"]["arguments"].get("metadata") or {}
                zoom = metadata.get("zoomLevel") or 1
                pages.append((step, str(out_dir / step["html_path"]), uid, str(bboxes), zoom))

    logger.info("Numbering elements and locating targets in %d pages", len(pages))
    with ProcessPoolExecutor() as pool:
        results = pool.map(process_page, [p[1] for p in pages], [p[2] for p in pages], [p[3] for p in pages],
                           [p[4] for p in pages], chunksize=4)
        for (step, *_), (element_id, language) in zip(pages, results):
            step["language"] = language
            if element_id is not None:
                step["gt_html_element"] = str(element_id)
    return steps_frame(rows)


def _element(arguments: dict) -> tuple[dict, str | None]:
    """Target bbox and point in screenshot pixels, and the target's uid."""
    element = arguments.get("element")
    if not element:
        return {}, None
    bbox = element["bbox"]
    properties = arguments.get("properties") or {}
    location = {"gt_bbox": [float(bbox[k]) for k in ("x", "y", "width", "height")]}
    if "clientX" in properties:
        location["gt_point"] = [float(properties["clientX"]), float(properties["clientY"])]
    return location, element["attributes"].get(UID_ATTRIBUTE)


def _copy(source: Path, target: Path) -> bool:
    if not source.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return True


def _step(action: dict, demo_dir: Path, directory: Path, out_dir: Path) -> tuple[dict, str | None]:
    """Copy the step's files; return its step fields (without trajectory fields) and target uid."""
    turn, action_type = action["turn"], action["action_type"]
    arguments, state = turn["action"]["arguments"], turn["state"]
    step = {"origin_id": turn["uid"], "step_query": action["query"], "gt_action_type": action_type}
    if action_type == "navigate_to":
        step["gt_target_url"] = _url(turn)
        return step, None

    step["step_origin_url"] = _url(turn)
    if state.get("screenshot") and state.get("screenshot_status") != "broken":
        source = demo_dir / "screenshots" / state["screenshot"]
        target = directory / f"screenshot{source.suffix}"
        if _copy(source, target):
            with Image.open(target) as image:
                step.update(screenshot_path=relative(target, out_dir), width=image.width, height=image.height)
    if state.get("page") and _copy(demo_dir / "pages" / state["page"], directory / "page.html"):
        step["html_path"] = relative(directory / "page.html", out_dir)

    if action_type == "scroll":
        step["gt_motion"] = scroll_motion(turn["action"])
        return step, None
    location, uid = _element(arguments)
    step.update(location)
    if action_type == "type":
        step["gt_text"] = arguments.get("text")
    elif action_type == "paste":
        step["gt_text"] = arguments.get("pasted")
    elif action_type == "select":
        options = BeautifulSoup(arguments["element"].get("innerHTML") or "", "html.parser")
        step["gt_text"] = option_text(options, arguments.get("value"))
    elif action_type == "copy":
        step["gt_text"] = arguments.get("selected")
    elif action_type == "press_key":
        step["gt_key"] = "Enter"
    return step, uid
