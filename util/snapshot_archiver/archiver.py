"""Orchestrator: attach to Chrome, gather the four artifacts, write them to a
per-snapshot folder, and append a record to the domain-grouped index.

The browser is supplied via a factory so the whole write path can be exercised
offline with a fake browser in tests.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .browser import AttachedBrowser
from .constants import (
    DEFAULT_CDP_ENDPOINT,
    DOM_SNAPSHOT_FILENAME,
    HTML_FILENAME,
    METADATA_FILENAME,
    SCREENSHOT_FILENAME,
    SNAPSHOTS_DIR,
    SNAPSHOTS_INDEX_PATH,
)
from .index import SnapshotIndex, SnapshotRecord, relative_to_project
from .naming import domain_of, path_of, snapshot_id

logger = logging.getLogger(__name__)


@dataclass
class SnapshotResult:
    """Outcome of a single capture: where artifacts landed and the record added."""

    artifact_dir: Path
    record: SnapshotRecord
    index_path: Path


def _default_browser_factory(endpoint, tab):
    return AttachedBrowser(endpoint=endpoint, tab=tab)


class SnapshotArchiver:
    """Capture the current page of an attached Chrome into the snapshot corpus."""

    def __init__(
        self,
        index_path=None,
        snapshots_dir=None,
        endpoint: str = DEFAULT_CDP_ENDPOINT,
        browser_factory=_default_browser_factory,
    ):
        self.index_path = Path(index_path) if index_path else Path(SNAPSHOTS_INDEX_PATH)
        self.snapshots_dir = (
            Path(snapshots_dir) if snapshots_dir else Path(SNAPSHOTS_DIR)
        )
        self.endpoint = endpoint
        self._browser_factory = browser_factory

    def capture(self, tab=None, full_page: bool = False) -> SnapshotResult:
        """Attach, gather artifacts, write them, and append an index record.

        ``tab`` selects which open tab to capture (see
        :func:`snapshot_archiver.browser.select_page`); ``full_page`` toggles a
        full-length screenshot.
        """
        when = datetime.now().astimezone()
        with self._browser_factory(self.endpoint, tab) as browser:
            html = browser.html()
            screenshot = browser.screenshot(full_page=full_page)
            dom_snapshot = browser.capture_dom_snapshot()
            metadata = browser.page_metadata(when=when)

        return self._write(html, screenshot, dom_snapshot, metadata, when)

    # --- internals --------------------------------------------------------

    def _write(self, html, screenshot, dom_snapshot, metadata, when) -> SnapshotResult:
        url = metadata.get("url", "")
        domain = domain_of(url)
        artifact_dir = self.snapshots_dir / domain / snapshot_id(url, when)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        (artifact_dir / SCREENSHOT_FILENAME).write_bytes(screenshot)
        (artifact_dir / HTML_FILENAME).write_text(html, encoding="utf-8")
        (artifact_dir / DOM_SNAPSHOT_FILENAME).write_text(
            json.dumps(dom_snapshot, ensure_ascii=False), encoding="utf-8"
        )
        (artifact_dir / METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        record = SnapshotRecord(
            url=url,
            path=path_of(url),
            timestamp=metadata.get("timestamp", when.isoformat(timespec="seconds")),
            artifact_dir=relative_to_project(artifact_dir),
            title=metadata.get("title", ""),
            viewport=metadata.get("viewport", {}),
            user_agent=metadata.get("user_agent", ""),
        )

        index = SnapshotIndex.load(self.index_path)
        index.add_record(record)
        index.save()

        logger.info("Archived %s -> %s", url, artifact_dir)
        return SnapshotResult(
            artifact_dir=artifact_dir,
            record=record,
            index_path=self.index_path,
        )
