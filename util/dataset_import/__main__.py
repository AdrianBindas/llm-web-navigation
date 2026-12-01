"""Download offline datasets and convert them to the project's format.

    uv run dataset-import webchain                  # download + convert
    uv run dataset-import multimodal-mind2web
    uv run dataset-import weblinx
    uv run dataset-import webchain --skip-download  # convert only

Raw files go to data/datasets/raw/<name>/, converted data to
data/datasets/<name>/ (multi_turn.jsonl, single_turn.jsonl, steps/).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import DATASETS

# Repo root: util/dataset_import/__main__.py -> parents[2].
DATASETS_DIR = Path(__file__).resolve().parents[2] / "data" / "datasets"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("dataset", choices=sorted(DATASETS))
    parser.add_argument("--skip-download", action="store_true",
                        help="Convert files already in data/datasets/raw/<name>/.")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    module = DATASETS[args.dataset]
    raw_dir = DATASETS_DIR / "raw" / args.dataset
    if not args.skip_download:
        module.download(raw_dir)
    trajectories, steps = module.convert(raw_dir, DATASETS_DIR / args.dataset)
    print(f"{args.dataset}: {trajectories} trajectories, {steps} single-turn steps")
    return 0


if __name__ == "__main__":
    main()
