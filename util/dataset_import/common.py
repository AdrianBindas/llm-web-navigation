"""Shared output format for imported datasets (see ``data/data_schema.md``).

Every dataset is converted into the same layout under ``data/datasets/<name>/``::

    steps/<trajectory>/<step_index>/screenshot.png
    steps/<trajectory>/<step_index>/page.html
    steps/<trajectory>/<step_index>/ax_tree.json     (WebChain only)
    single_turn.jsonl    one step record per line, only steps usable on their own
    multi_turn.jsonl     one trajectory per line, with all its step records

File paths inside the JSONL files are relative to the dataset directory.

A step record::

    {
        "id": "<trajectory>/<step_index>", "trajectory": str, "step_index": int,
        "dataset": str, "split": str, "base_website": str,
        "query": str,                      # task; WebLINX: the instruction for this step
        "url": str | None,                 # page the action is performed on
        "origin_url": str | None,          # page the agent starts the trajectory on
        "language": str | None,            # language of the page
        "tags": [str],
        "ground_truth": {
            "action_type": one of ACTION_TYPES,
            "element": {
                "element_id": int | None,       # element id inside page.html
                "bbox": [x, y, w, h] | None,    # screenshot pixels
                "point": [x, y] | None,         # click point, screenshot pixels
            } | None,
            "text": str | None,        # type, paste
            "option": str | None,      # select
            "key": str | None,         # press_key
            "target_url": str | None,  # navigate_to
            "direction": str | None,   # scroll: "up" / "down" / "left" / "right"
        },
        "screenshot": {"path": str, "width": int, "height": int} | None,
        "html_path": str | None, "ax_path": str | None, "dom_path": str | None,
        "rationale": str | None,       # why this action is taken, if the dataset provides it
    }

Converters build trajectories as dicts holding the trajectory-level fields
(``TRAJECTORY_FIELDS``) and ``steps`` with the remaining step-level fields.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

ACTION_TYPES = (
    "click", "type", "hover", "press_key", "double_click", "right_click",
    "drag", "paste", "select", "scroll", "back", "navigate_to",
)
TRAJECTORY_FIELDS = (
    "trajectory", "dataset", "split", "query", "base_website", "origin_url", "tags",
)
# Tag marking an origin_url that is not recorded in the source dataset.
INFERRED_ORIGIN_TAG = "inferred_origin_url"


def base_website(url: str) -> str:
    """``https://www.example.co.uk/site`` -> ``example.co.uk``."""
    return urlparse(url).netloc.lower().removeprefix("www.")


def ground_truth(action_type: str, element: dict | None = None, text: str | None = None,
                 option: str | None = None, key: str | None = None,
                 target_url: str | None = None, direction: str | None = None) -> dict:
    if action_type not in ACTION_TYPES:
        raise ValueError(f"unknown action type: {action_type}")
    return {
        "action_type": action_type, "element": element, "text": text, "option": option,
        "key": key, "target_url": target_url, "direction": direction,
    }


def step_dir(out_dir: Path, trajectory: str, step_index: int) -> Path:
    return out_dir / "steps" / trajectory / f"{step_index:03d}"


def relative(path: Path, out_dir: Path) -> str:
    return path.relative_to(out_dir).as_posix()


def step_records(trajectory: dict) -> list[dict]:
    """Expand a trajectory into full step records."""
    records = []
    for step in sorted(trajectory["steps"], key=lambda s: s["step_index"]):
        record = {
            "id": f"{trajectory['trajectory']}/{step['step_index']:03d}",
            "trajectory": trajectory["trajectory"],
            "step_index": step["step_index"],
            "dataset": trajectory["dataset"],
            "split": trajectory["split"],
            "query": step.get("query") or trajectory["query"],
            "base_website": trajectory["base_website"],
            "url": step["url"],
            "origin_url": trajectory["origin_url"],
            "language": step["language"],
            "tags": trajectory["tags"],
            "ground_truth": step["ground_truth"],
            "screenshot": step["screenshot"],
            "html_path": step["html_path"],
            "ax_path": step["ax_path"],
            "dom_path": step["dom_path"],
            "rationale": step.get("rationale"),
        }
        records.append(record)
    return records


def is_single_turn(record: dict) -> bool:
    """Whether a step is a single-turn sample.

    ``back`` needs no page state; ``navigate_to`` is not trained yet. Other
    actions need the page; ``scroll`` also needs its direction, and all but
    ``press_key`` the element.
    """
    action_type = record["ground_truth"]["action_type"]
    if action_type == "back":
        return True
    if action_type == "navigate_to":
        return False
    if record["screenshot"] is None or record["html_path"] is None:
        return False
    if action_type == "scroll":
        return record["ground_truth"]["direction"] is not None
    element = record["ground_truth"]["element"]
    return action_type == "press_key" or (element is not None and element["element_id"] is not None)


def write_views(out_dir: Path, trajectories: list[dict]) -> tuple[int, int]:
    """Write multi_turn.jsonl and single_turn.jsonl; return their line counts."""
    trajectories = sorted(trajectories, key=lambda t: t["trajectory"])
    single = 0
    with (open(out_dir / "multi_turn.jsonl", "w", encoding="utf-8") as multi_f,
          open(out_dir / "single_turn.jsonl", "w", encoding="utf-8") as single_f):
        for trajectory in trajectories:
            records = step_records(trajectory)
            line = {field: trajectory[field] for field in TRAJECTORY_FIELDS}
            multi_f.write(json.dumps({**line, "steps": records}, ensure_ascii=False) + "\n")
            for record in filter(is_single_turn, records):
                single_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                single += 1
    return len(trajectories), single
