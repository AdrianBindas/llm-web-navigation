"""Module-level constants for the snapshot archiver.

Paths are anchored to the project root, resolved from this file's location
(``util/snapshot_archiver/constants.py``), so output does not depend on the
current working directory.
"""

from pathlib import Path

# Repo root: util/snapshot_archiver/constants.py -> parents[2].
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Index file: top-level object keyed by domain, each holding a list of records.
SNAPSHOTS_INDEX_PATH = PROJECT_ROOT / "data" / "snapshots.json"

# Root directory for per-snapshot artifact folders:
# data/snapshots/<domain>/<snapshot_id>/.
SNAPSHOTS_DIR = PROJECT_ROOT / "data" / "snapshots"

# Default Chrome DevTools Protocol endpoint. Launch Chrome with
# ``--remote-debugging-port=9222`` to expose this.
DEFAULT_CDP_ENDPOINT = "http://localhost:9222"

# Per-snapshot artifact filenames.
SCREENSHOT_FILENAME = "screenshot.png"
HTML_FILENAME = "page.html"
DOM_SNAPSHOT_FILENAME = "dom_snapshot.json"
METADATA_FILENAME = "metadata.json"

# Viewport used when the attached page does not report one. Mirrors the
# page_extractor default so snapshots are comparable.
DEFAULT_VIEWPORT = {"width": 1280, "height": 800}

# Computed styles requested from DOMSnapshot.captureSnapshot. Kept in sync with
# page_extractor.constants.COMPUTED_STYLE_KEYS so archived snapshots can be fed
# straight into the existing parser.
COMPUTED_STYLE_KEYS = ["display", "visibility", "opacity", "cursor", "background-image"]
