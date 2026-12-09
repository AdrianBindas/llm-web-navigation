"""Extract a page into the pseudo-HTML and annotated screenshot used by the
action predictor, from a stored DOM snapshot / HTML / AX tree.

    uv run page-pruning --html page.html --ax ax_tree.json --screenshot screenshot.png
    uv run page-pruning --parquet data/datasets/weblinx/single_step.parquet data/datasets/weblinx/multi_step.parquet --output-dir data/extracted

Relative output paths are resolved against the project root.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .batch import extract_parquets
from .constants import OUTPUT_DIR
from .page_pruning import OutputConfig, PageExtractor


def build_parser() -> argparse.ArgumentParser:
    defaults = OutputConfig()
    parser = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dom", type=Path, help="Stored DOM snapshot (JSON) to extract.")
    parser.add_argument("--html", type=Path, help="Stored HTML to extract.")
    parser.add_argument("--ax", type=Path, help="Stored WebChain AX tree (JSON) to extract.")
    parser.add_argument("--parquet", type=Path, nargs="+",
                        help="dataset_import parquet files: extract every step once into a parquet with "
                             "tree files and screenshot crops in --output-dir/<dataset> (see page_pruning.batch).")
    parser.add_argument("--output-dir", type=Path, help="Output directory of --parquet.")
    parser.add_argument("--screenshot", type=Path,
                        help="Screenshot of the stored page: sets the viewport and is annotated.")
    parser.add_argument("--html-path", default=defaults.html_path,
                        help=f"Pseudo-HTML output file (default: {defaults.html_path}).")
    parser.add_argument("--annotated-path", default=defaults.annotated_path,
                        help=f"Annotated screenshot file (default: {defaults.annotated_path}).")
    parser.add_argument("--stdout", action="store_true",
                        help="Also print the pseudo-HTML to stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    cli = build_parser()
    args = cli.parse_args(argv)
    if args.parquet:
        if args.output_dir is None:
            cli.error("--parquet needs --output-dir")
        for path in extract_parquets(args.parquet, OUTPUT_DIR / args.output_dir):
            print(f"Wrote {path}", file=sys.stderr)
        return 0
    stored = (args.dom, args.html, args.ax)
    if all(path is None for path in stored):
        cli.error("give at least one of --dom, --html, --ax")
    # Page text can be non-ASCII (e.g. CJK); avoid crashing on a non-UTF-8 console.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    output_config = OutputConfig(
        stdout=args.stdout,
        html_path=args.html_path,
        annotated_path=args.annotated_path,
    )
    extractor = PageExtractor(output_config=output_config)
    result = extractor.extract(
        dom=json.loads(args.dom.read_text(encoding="utf-8")) if args.dom else None,
        html=args.html.read_text(encoding="utf-8", errors="replace") if args.html else None,
        ax=args.ax.read_text(encoding="utf-8") if args.ax else None,
        screenshot=args.screenshot.read_bytes() if args.screenshot else None,
    )
    print(f"Found {len(result.boxes)} bounding boxes.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    main()
