"""Demo / CLI: archive the current page of a running Chrome into the snapshot
corpus used to test the web-navigation project.

Start Chrome with remote debugging first, then run this tool. Examples:

    # 1. Launch Chrome with the DevTools endpoint open (once):
    #    Windows:  chrome.exe --remote-debugging-port=9222
    #    macOS:    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
    #                  --remote-debugging-port=9222
    #    Linux:    google-chrome --remote-debugging-port=9222
    #
    # 2. Navigate to the page you want to snapshot, then:
    python snapshot_archiver_demo.py                     # capture the active tab
    python snapshot_archiver_demo.py --tab google        # tab whose URL has "google"
    python snapshot_archiver_demo.py --tab 0              # first tab by index
    python snapshot_archiver_demo.py --full-page          # full-length screenshot
    python snapshot_archiver_demo.py --list               # print the index by domain

Each capture writes screenshot.png, page.html, dom_snapshot.json and
metadata.json under data/snapshots/<domain>/<slug>_<timestamp>/ and appends a
record to data/snapshots.json (grouped by domain).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make util/ importable when run directly (the editable install only exposes
# src/). Prepend the sibling util/ directory to sys.path.
_UTIL_DIR = Path(__file__).resolve().parent / "util"
if _UTIL_DIR.is_dir() and str(_UTIL_DIR) not in sys.path:
    sys.path.insert(0, str(_UTIL_DIR))

from snapshot_archiver import SnapshotArchiver, SnapshotIndex
from snapshot_archiver.constants import (
    DEFAULT_CDP_ENDPOINT,
    SNAPSHOTS_DIR,
    SNAPSHOTS_INDEX_PATH,
)

# DOM/HTML/titles can contain non-ASCII text (e.g. CJK); avoid crashing on a
# non-UTF-8 console (common on Windows).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cdp-endpoint", default=DEFAULT_CDP_ENDPOINT,
        help=f"Chrome DevTools endpoint to attach to (default: {DEFAULT_CDP_ENDPOINT}).",
    )
    parser.add_argument(
        "--tab", default=None,
        help="Which tab to capture: an index (e.g. 0) or a URL substring. "
             "Default: the most recently focused tab.",
    )
    parser.add_argument(
        "--full-page", action="store_true",
        help="Capture a full-length screenshot instead of just the viewport.",
    )
    parser.add_argument(
        "--index-path", default=str(SNAPSHOTS_INDEX_PATH),
        help="Path to the snapshot index JSON (default: data/snapshots.json).",
    )
    parser.add_argument(
        "--snapshots-dir", default=str(SNAPSHOTS_DIR),
        help="Root directory for per-snapshot artifact folders "
             "(default: data/snapshots/).",
    )
    parser.add_argument(
        "--list", action="store_true", dest="list_index",
        help="Print the current index grouped by domain and exit (no capture).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        help="Logging level (e.g. DEBUG, INFO, WARNING).",
    )
    return parser


def _print_index(index_path: str) -> None:
    index = SnapshotIndex.load(index_path)
    grouped = index.list_by_domain()
    if not grouped:
        print(f"(empty) no snapshots recorded in {index_path}")
        return
    print(f"Snapshot index: {index_path}  ({index.total_records()} record(s))")
    for domain, records in grouped.items():
        print(f"\n{domain}  ({len(records)})")
        for rec in records:
            print(f"  {rec.get('path', '/'):<24} {rec.get('timestamp', '')}  "
                  f"{rec.get('artifact_dir', '')}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.list_index:
        _print_index(args.index_path)
        return 0

    archiver = SnapshotArchiver(
        index_path=args.index_path,
        snapshots_dir=args.snapshots_dir,
        endpoint=args.cdp_endpoint,
    )
    result = archiver.capture(tab=args.tab, full_page=args.full_page)

    print(f"Captured: {result.record.url}")
    print(f"  title:    {result.record.title}")
    print(f"  artifacts: {result.artifact_dir}")
    print(f"  index:     {result.index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
