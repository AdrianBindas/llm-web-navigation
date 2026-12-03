"""Download web-navigation datasets and convert them to the project's format.

    uv run dataset-import download weblinx          # demo subset
    uv run dataset-import download weblinx --full   # whole dataset
    uv run dataset-import convert all               # every dataset, demo subset
    uv run dataset-import view all --output view.txt

Raw files go to data/datasets/raw/<name>/, converted data to
data/datasets/<name>/ (single_step, multi_step and invalid parquet files and
steps/). Interrupted downloads resume when run again.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import DATASETS, convert, download, view


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip(), formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("download", "convert", "view"))
    parser.add_argument("datasets", nargs="+", choices=[*sorted(DATASETS), "all"])
    parser.add_argument("--full", action="store_true", help="Use the whole dataset, not the demo subset.")
    parser.add_argument("--output", type=Path, help="view: also write the view to this file.")
    parser.add_argument("--seed", type=int, default=0, help="view: random seed of the sample.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    names = sorted(DATASETS) if "all" in args.datasets else args.datasets

    if args.command == "view":
        text = view(names, args.seed, args.full)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        # Pages are multilingual; the Windows console encoding cannot show every character.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(text)
        return 0
    for name in names:
        if args.command == "download":
            download(name, args.full)
        else:
            print(f"{name}: {convert(name, args.full)}")
    return 0


if __name__ == "__main__":
    main()
