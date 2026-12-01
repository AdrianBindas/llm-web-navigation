"""Import the WebLINX (McGill-NLP/WebLINX-full) test_iid split.

Each demonstration is a chat between an instructor and a navigator, recorded
in ``replay.json`` as chat turns and browser turns. Browser turns name the
page snapshot (``pages/``) and screenshot (``screenshots/``) taken for them.
Only the files used by browser turns are downloaded; videos are skipped.

The trajectory query is the demonstration's one-sentence description; each
step's query is the latest instructor message before it. Elements are
identified by ``data-webtasks-id`` strings; every element of a step's
``page.html`` is numbered with an int ``data-element-id``, used as the
element id.

Conversion rules:

* ``scroll`` turns record the scrolled amount (``scrollX``, ``scrollY``);
  its sign gives the direction.
* Clicks on the page scrollbar (target ``<html>``) become ``scroll`` steps
  without a direction: the recorded offset is from before the drag, while the
  screenshot is from after it.
* Page loads caused by a link or form are dropped; typed or searched URLs are
  ``navigate_to`` steps, or the ``origin_url`` before the first page action.
* A ``submit`` right after a click is that click's effect and is dropped;
  other submits are an Enter key press. A ``paste`` next to a ``textInput``
  of the same text is the same input and is dropped.
* Copy and tab actions have no schema action and are dropped.
* Screenshots marked ``broken`` are not used.
"""

from __future__ import annotations

import json
import logging
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup
from huggingface_hub import hf_hub_download
from langdetect import DetectorFactory, LangDetectException, detect
from PIL import Image

from .common import base_website, ground_truth, relative, step_dir, write_views

logger = logging.getLogger(__name__)

REPO_ID = "McGill-NLP/WebLINX-full"
SPLITS = ("test_iid",)
DOWNLOAD_WORKERS = 16
UID_ATTRIBUTE = "data-webtasks-id"
ID_ATTRIBUTE = "data-element-id"
SCROLLBAR_WIDTH = 20  # CSS pixels at the right edge of the viewport
NAVIGATION_TRANSITIONS = ("typed", "generated")  # address bar URL or search
LANGUAGE_SAMPLE_CHARS = 3000

INTENTS = {
    "click": "click", "hover": "hover", "textInput": "type", "paste": "paste",
    "scroll": "scroll", "submit": "press_key", "load": "navigate_to",
}

DetectorFactory.seed = 0


def _demos(raw_dir: Path, splits) -> list[tuple[str, str]]:
    """``(split, demo)`` pairs of the given splits."""
    names = json.loads((raw_dir / "splits.json").read_text(encoding="utf-8"))
    return [(split, demo) for split in splits for demo in names[split]]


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


def download(raw_dir: Path, splits=SPLITS) -> None:
    hf_hub_download(REPO_ID, "splits.json", repo_type="dataset", local_dir=raw_dir)
    demos = [demo for _, demo in _demos(raw_dir, splits)]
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
            if state.get("screenshot") and state.get("screenshot_status") != "broken":
                files.add(f"demonstrations/{demo}/screenshots/{state['screenshot']}")
    _download_files(raw_dir, sorted(files))


def is_scrollbar_click(action: dict) -> bool:
    element = action["arguments"].get("element") or {}
    metadata = action["arguments"]["metadata"]
    return (action["intent"] == "click" and element.get("tagName") == "HTML"
            and metadata["mouseX"] >= metadata["viewportWidth"] - SCROLLBAR_WIDTH)


def _action_type(browser: list[dict], index: int) -> str | None:
    action = browser[index]["action"]
    intent, arguments = action["intent"], action["arguments"]
    if intent not in INTENTS:
        return None
    if intent == "load" and arguments["properties"].get("transitionType") not in NAVIGATION_TRANSITIONS:
        return None
    if intent == "submit" and index > 0 and browser[index - 1]["action"]["intent"] == "click":
        return None
    if intent == "paste":
        pasted = (arguments.get("pasted") or "").strip()
        neighbours = [browser[j]["action"] for j in (index - 1, index + 1) if 0 <= j < len(browser)]
        if pasted and any(n["intent"] == "textInput" and pasted in (n["arguments"].get("text") or "")
                          for n in neighbours):
            return None
    if is_scrollbar_click(action):
        return "scroll"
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


def scroll_direction(action: dict) -> str | None:
    """Direction of a ``scroll`` turn; ``None`` for scrollbar drags and zero amounts."""
    if action["intent"] != "scroll":
        return None
    dx, dy = action["arguments"]["scrollX"], action["arguments"]["scrollY"]
    if dy:
        return "down" if dy > 0 else "up"
    if dx:
        return "right" if dx > 0 else "left"
    return None


def page_language(soup: BeautifulSoup) -> str | None:
    """``"en"`` or ``"non-en"``, detected from the page text."""
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    try:
        return "en" if detect(soup.get_text(" ", strip=True)[:LANGUAGE_SAMPLE_CHARS]) == "en" else "non-en"
    except LangDetectException:
        return None


def process_page(html_path: str, uid: str | None) -> tuple[int | None, str | None]:
    """Number every element in the page; return the target's number and the page language."""
    path = Path(html_path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    target = None
    for number, element in enumerate(soup.find_all(True), start=1):
        element[ID_ATTRIBUTE] = str(number)
        if target is None and uid and element.get(UID_ATTRIBUTE) == uid:
            target = number
    path.write_text(str(soup), encoding="utf-8")
    return target, page_language(soup)


def convert(raw_dir: Path, out_dir: Path, splits=SPLITS) -> tuple[int, int]:
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    trajectories = []
    pages = []  # (step, html path, target uid)
    for split, demo in _demos(raw_dir, splits):
        demo_dir = raw_dir / "demonstrations" / demo
        if not (demo_dir / "replay.json").exists():
            logger.warning("Demonstration %s is not downloaded", demo)
            continue
        form = json.loads((demo_dir / "form.json").read_text(encoding="utf-8"))
        replay = json.loads((demo_dir / "replay.json").read_text(encoding="utf-8"))
        origin_url, actions = select_actions(replay["data"])
        steps = []
        for index, action in enumerate(actions):
            step, uid = _step(action, demo_dir, step_dir(out_dir, demo, index), out_dir, index)
            steps.append(step)
            if step["html_path"]:
                pages.append((step, str(out_dir / step["html_path"]), uid))
        trajectories.append({
            "trajectory": demo,
            "dataset": "weblinx",
            "split": "test",
            "query": form["description"].strip(),
            "base_website": base_website(origin_url) if origin_url else None,
            "origin_url": origin_url,
            "tags": [*form["tasks"], split],
            "steps": steps,
        })

    logger.info("Numbering elements and locating targets in %d pages", len(pages))
    with ProcessPoolExecutor() as pool:
        results = pool.map(process_page, [p for _, p, _ in pages], [u for _, _, u in pages], chunksize=4)
        for (step, _, _), (element_id, language) in zip(pages, results):
            step["language"] = language
            if step["ground_truth"]["element"] is not None:
                step["ground_truth"]["element"]["element_id"] = element_id
    return write_views(out_dir, trajectories)


def _element(arguments: dict) -> tuple[dict | None, str | None]:
    """Target element (bbox and point in screenshot pixels) and its uid."""
    element = arguments.get("element")
    if not element:
        return None, None
    bbox = element["bbox"]
    properties = arguments.get("properties") or {}
    point = [properties["clientX"], properties["clientY"]] if "clientX" in properties else None
    return ({"element_id": None, "bbox": [bbox["x"], bbox["y"], bbox["width"], bbox["height"]],
             "point": point}, element["attributes"].get(UID_ATTRIBUTE))


def _copy(source: Path, target: Path) -> bool:
    if not source.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return True


def _step(action: dict, demo_dir: Path, directory: Path, out_dir: Path, index: int) -> tuple[dict, str | None]:
    turn, action_type = action["turn"], action["action_type"]
    arguments, state = turn["action"]["arguments"], turn["state"]
    screenshot = html_path = None
    if action_type != "navigate_to":
        if state.get("screenshot") and state.get("screenshot_status") != "broken":
            source = demo_dir / "screenshots" / state["screenshot"]
            target = directory / f"screenshot{source.suffix}"
            if _copy(source, target):
                with Image.open(target) as image:
                    screenshot = {"path": relative(target, out_dir), "width": image.width, "height": image.height}
        if state.get("page") and _copy(demo_dir / "pages" / state["page"], directory / "page.html"):
            html_path = relative(directory / "page.html", out_dir)

    element, uid = (None, None) if action_type in ("navigate_to", "scroll") else _element(arguments)
    if action_type == "type":
        truth = ground_truth(action_type, element, text=arguments.get("text"))
    elif action_type == "paste":
        truth = ground_truth(action_type, element, text=arguments.get("pasted"))
    elif action_type == "press_key":
        truth = ground_truth(action_type, element, key="Enter")
    elif action_type == "navigate_to":
        truth = ground_truth(action_type, target_url=_url(turn))
    elif action_type == "scroll":
        truth = ground_truth(action_type, direction=scroll_direction(turn["action"]))
    else:
        truth = ground_truth(action_type, element)
    step = {
        "step_index": index,
        "url": None if action_type == "navigate_to" else _url(turn),
        "query": action["query"],
        "language": None,
        "ground_truth": truth,
        "screenshot": screenshot,
        "html_path": html_path,
        "ax_path": None,
        "dom_path": None,
    }
    return step, uid
