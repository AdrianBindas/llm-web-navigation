"""Print how many elements pruning removes, per dataset and input combination.

The pruned trees are read from data/parsed (see page_extractor.batch). Each
tree was extracted from all inputs of its step together, so the unpruned tree
is built from the same inputs.

    uv run python scripts/pruning_stats.py
    uv run python scripts/pruning_stats.py --limit 100
"""

import argparse
import json
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
from bs4 import BeautifulSoup
from PIL import Image

from page_extractor.html_builder import HtmlBuilder
from page_extractor.page_sources import load_page

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASETS_DIR = DATA_DIR / "datasets"
PARSED_DIR = DATA_DIR / "parsed"
INPUTS = {"html": "html_path", "ax": "ax_path", "dom": "dom_path"}
COLUMNS = ["id", "screenshot_path", "tree_path", *INPUTS.values()]


def count_elements(job):
    """Return the number of elements of one step's page before and after pruning."""
    dataset, row = job
    dataset_dir = DATASETS_DIR / dataset
    sources = {input_type: (dataset_dir / row[column]).read_text(encoding="utf-8", errors="replace")
               for input_type, column in INPUTS.items() if row[column]}
    if "dom" in sources:
        sources["dom"] = json.loads(sources["dom"])
    viewport = None
    if row["screenshot_path"]:
        with Image.open(dataset_dir / row["screenshot_path"]) as image:
            viewport = {"width": image.width, "height": image.height}
    tree = load_page(**sources, viewport=viewport)
    before = len(HtmlBuilder(tree).to_soup().find_all(True))
    pruned = (PARSED_DIR / dataset / row["tree_path"]).read_text(encoding="utf-8")
    after = len(BeautifulSoup(pruned, "html.parser").find_all(True))
    return before, after


def input_types(row):
    return "+".join(input_type for input_type, column in INPUTS.items() if row[column])


def page_jobs(limit):
    jobs = []
    for dataset_dir in sorted(path for path in PARSED_DIR.iterdir() if path.is_dir()):
        steps = pl.concat([pl.read_parquet(path, columns=COLUMNS) for path in sorted(dataset_dir.glob("*.parquet"))])
        steps = steps.unique("id", maintain_order=True).filter(pl.col("tree_path").is_not_null())
        by_inputs = defaultdict(list)
        for row in steps.iter_rows(named=True):
            by_inputs[input_types(row)].append(row)
        for rows in by_inputs.values():
            jobs += [(dataset_dir.name, row) for row in rows[:limit]]
    return jobs


def main():
    cli = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    cli.add_argument("--limit", type=int, help="Pages per dataset and input combination (default: all).")
    args = cli.parse_args()

    jobs = page_jobs(args.limit)
    with ProcessPoolExecutor() as pool:
        counts = list(pool.map(count_elements, jobs, chunksize=8))
    stats = defaultdict(list)
    for (dataset, row), count in zip(jobs, counts):
        stats[dataset, input_types(row)].append(count)

    print(f"{'dataset':<10} {'input':<8} {'pages':>6} {'avg before':>11} {'avg after':>10} {'reduction':>10} {'max before':>11} {'max after':>10} {'sd before':>10} {'sd after':>9}")
    for (dataset, inputs), pairs in stats.items():
        before = [b for b, _ in pairs]
        after = [a for _, a in pairs]
        print(f"{dataset:<10} {inputs:<8} {len(pairs):>6} {statistics.mean(before):>11.1f} "
              f"{statistics.mean(after):>10.1f} {1 - sum(after) / sum(before):>10.1%} "
              f"{max(before):>11} {max(after):>10} "
              f"{statistics.stdev(before):>10.1f} {statistics.stdev(after):>9.1f}")


if __name__ == "__main__":
    main()
