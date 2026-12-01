"""Open a URL, extract its interactible elements and write the pseudo-HTML and
annotated screenshot used by the action predictor.

    uv run page-extractor https://www.bilibili.com/
    uv run page-extractor https://www.bilibili.com/ --html-path out/page.txt --headed

Relative output paths are resolved against the project root.
"""

from __future__ import annotations

import argparse
import sys

from .page_extractor import OutputConfig, PageExtractor


def build_parser() -> argparse.ArgumentParser:
    defaults = OutputConfig()
    parser = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("url", help="Page to extract.")
    parser.add_argument("--html-path", default=defaults.html_path,
                        help=f"Pseudo-HTML output file (default: {defaults.html_path}).")
    parser.add_argument("--annotated-path", default=defaults.annotated_path,
                        help=f"Annotated screenshot file (default: {defaults.annotated_path}).")
    parser.add_argument("--stdout", action="store_true",
                        help="Also print the pseudo-HTML to stdout.")
    parser.add_argument("--headed", action="store_true",
                        help="Show the browser window.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Page text can be non-ASCII (e.g. CJK); avoid crashing on a non-UTF-8 console.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    output_config = OutputConfig(
        stdout=args.stdout,
        html_path=args.html_path,
        annotated_path=args.annotated_path,
    )
    extractor = PageExtractor(
        output_config=output_config,
        browser_kwargs={"headless": not args.headed},
    )
    result = extractor.run(args.url)
    print(f"Found {len(result.boxes)} bounding boxes.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    main()
