"""Import the Aguvis (xlangai/aguvis-stage2) annotations of Mind2Web.

Aguvis annotates Mind2Web train steps with an observation, a thought and a
low-level action instruction (``mind2web-l3.json``), but ships only
screenshots. Pages, screenshots and ground truth come from the
Multimodal-Mind2Web train split (shared with :mod:`dataset_import.mind2web`
in ``raw/mind2web``), joined on the Aguvis image name
``<annotation_id>-<action_uid>.jpg``.

The low-level instruction is the ``step_query``; the observation followed by
the thought is the ``chain_of_thought``. Steps without an Aguvis annotation
are dropped, so their trajectories have gaps.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import polars as pl
from huggingface_hub import hf_hub_download

from . import mind2web
from .common import steps_frame

REPO_ID = "xlangai/aguvis-stage2"
ANNOTATIONS = "mind2web-l3.json"
ELEMENT_ATTRIBUTE = mind2web.ELEMENT_ATTRIBUTE
ORIGIN_COLUMN = mind2web.ORIGIN_COLUMN
SPLITS = ("train",)
ANSWER_PATTERN = re.compile(r"Observation: (.*?)\nThought: (.*?)\nAction: (.*)", re.DOTALL)


def mind2web_dir(raw_dir: Path) -> Path:
    return raw_dir.parent / "mind2web"


def download(raw_dir: Path, full: bool = False) -> None:
    hf_hub_download(REPO_ID, ANNOTATIONS, repo_type="dataset", local_dir=raw_dir)
    mind2web.download(mind2web_dir(raw_dir), full, SPLITS)


def parse_answer(text: str) -> dict | None:
    """Observation, thought and low-level action of an Aguvis answer."""
    match = ANSWER_PATTERN.match(text)
    if match is None:
        return None
    observation, thought, action = (part.strip() for part in match.groups())
    return {"observation": observation, "thought": thought, "action": action}


def load_annotations(path: Path) -> pl.DataFrame:
    rows = []
    for sample in json.loads(path.read_text(encoding="utf-8")):
        answer = parse_answer(sample["conversations"][2]["value"])
        if answer:
            rows.append({"image": sample["image"], **answer})
    return pl.DataFrame(rows)


def load(raw_dir: Path, full: bool = False) -> pl.LazyFrame:
    """Mind2Web train rows joined with their Aguvis annotation."""
    annotations = load_annotations(raw_dir / ANNOTATIONS).lazy()
    rows = mind2web.load(mind2web_dir(raw_dir), full, SPLITS).with_columns(
        image=pl.format("{}-{}.jpg", "annotation_id", "action_uid"),
    )
    return rows.join(annotations, on="image")


def convert(raw_dir: Path, out_dir: Path, full: bool = False) -> pl.DataFrame:
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    rows = []
    for batch in load(raw_dir, full).collect_batches(chunk_size=mind2web.BATCH_ROWS):
        for row in batch.iter_rows(named=True):
            rows.append({
                **mind2web.step(row, out_dir, dataset="aguvis"),
                "step_query": row["action"],
                "chain_of_thought": f"{row['observation']}\n{row['thought']}",
            })
    return steps_frame(rows)
