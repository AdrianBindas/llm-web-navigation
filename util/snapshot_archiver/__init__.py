"""Snapshot archiver: attach to a running Chrome over CDP and archive the
current page (screenshot, raw HTML, DOM snapshot, metadata) into a
domain-grouped index for the web-navigation test corpus.
"""

from . import constants
from .archiver import SnapshotArchiver, SnapshotResult
from .browser import AttachedBrowser, TabSelectionError, select_page
from .index import SnapshotIndex, SnapshotRecord, relative_to_project
from .naming import (
    domain_of,
    path_of,
    slugify_path,
    snapshot_id,
    timestamp_token,
)

__all__ = [
    "AttachedBrowser",
    "SnapshotArchiver",
    "SnapshotIndex",
    "SnapshotRecord",
    "SnapshotResult",
    "TabSelectionError",
    "constants",
    "domain_of",
    "path_of",
    "relative_to_project",
    "select_page",
    "slugify_path",
    "snapshot_id",
    "timestamp_token",
]
