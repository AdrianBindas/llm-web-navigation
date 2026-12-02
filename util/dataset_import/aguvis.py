"""Import the Aguvis (xlangai/aguvis-stage2) rationales for Mind2Web.

Aguvis annotates Mind2Web train steps with an observation, a thought and a
low-level action (``mind2web-l3.json``), but ships only screenshots. Pages,
screenshots and ground truth come from the Multimodal-Mind2Web train split,
joined on the Aguvis image name ``<annotation_id>-<action_uid>.jpg``, and are
converted as in :mod:`dataset_import.mind2web`.

Only the first ``TRAIN_SHARDS`` train shards are downloaded, so trajectories
at a shard edge are incomplete. Steps without an Aguvis annotation are dropped.
The rationale is the observation followed by the thought; the low-level action
restates the ground truth and is left out.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

from . import mind2web
from .common import write_views

logger = logging.getLogger(__name__)

REPO_ID = "xlangai/aguvis-stage2"
ANNOTATIONS = "mind2web-l3.json"
MIND2WEB_DIR = "multimodal-mind2web"
TRAIN_SHARDS = 1
RATIONALE_PATTERN = re.compile(r"Observation: (.*?)\nThought: (.*?)\nAction: ", re.DOTALL)


def download(raw_dir: Path, shards: int = TRAIN_SHARDS) -> None:
    hf_hub_download(REPO_ID, ANNOTATIONS, repo_type="dataset", local_dir=raw_dir)
    files = list_repo_files(mind2web.REPO_ID, repo_type="dataset")
    train = sorted(f for f in files if f.startswith("data/train-"))[:shards]
    snapshot_download(mind2web.REPO_ID, repo_type="dataset", local_dir=raw_dir / MIND2WEB_DIR,
                      allow_patterns=train)


def parse_rationale(text: str) -> str | None:
    match = RATIONALE_PATTERN.match(text)
    return f"{match.group(1).strip()}\n{match.group(2).strip()}" if match else None


def load_rationales(path: Path) -> dict[str, str]:
    """Map ``<annotation_id>-<action_uid>`` to the step's rationale."""
    rationales = {}
    for sample in json.loads(path.read_text(encoding="utf-8")):
        rationale = parse_rationale(sample["conversations"][2]["value"])
        if rationale:
            rationales[sample["image"].removesuffix(".jpg")] = rationale
    return rationales


def convert(raw_dir: Path, out_dir: Path) -> tuple[int, int]:
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    rationales = load_rationales(raw_dir / ANNOTATIONS)
    trajectories: dict[str, dict] = {}
    for parquet_path in sorted((raw_dir / MIND2WEB_DIR / "data").glob("train-*.parquet")):
        logger.info("Reading %s", parquet_path.name)
        for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=16):
            for row in batch.to_pylist():
                rationale = rationales.get(f"{row['annotation_id']}-{row['action_uid']}")
                if rationale is None:
                    continue
                step = mind2web.convert_row(row, "train", out_dir, trajectories, dataset="aguvis", split="train")
                step["rationale"] = rationale
    return write_views(out_dir, list(trajectories.values()))
