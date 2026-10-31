"""Pure naming helpers for the snapshot archiver.

These turn a page URL into a domain key, a human-readable sub-page slug, and a
filesystem-safe, time-stamped snapshot id. All functions are deterministic and
browser-free so they can be unit-tested in isolation.
"""

from __future__ import annotations

import re
from datetime import datetime
from urllib.parse import urlsplit

# Characters that are unsafe (or merely noisy) in a path segment on common
# filesystems; collapsed to single underscores.
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def domain_of(url: str) -> str:
    """Return the registrable host used as the index key, e.g.
    ``https://www.google.com/search`` -> ``google.com``.

    A leading ``www.`` is stripped and any port is dropped. Other subdomains are
    preserved (``mail.google.com`` stays ``mail.google.com``) so distinct apps
    do not collide. Falls back to ``"unknown"`` when no host is present.
    """
    host = urlsplit(url).hostname or ""
    host = host.lower()
    host = host.removeprefix("www.")
    return host or "unknown"


def slugify_path(url: str) -> str:
    """Return a readable slug for the sub-page portion of ``url``.

    The root path becomes ``"root"``; otherwise the path (and query, if any) is
    reduced to a compact, filesystem-safe token, e.g.
    ``/search?q=cats`` -> ``search_q-cats``. Long slugs are truncated.
    """
    parts = urlsplit(url)
    raw = parts.path or "/"
    if parts.query:
        raw = f"{raw}?{parts.query}"

    # Normalize separators to spaces, then collapse unsafe runs to underscores.
    token = raw.strip("/").replace("/", "-").replace("?", "_").replace("=", "-")
    token = _UNSAFE.sub("_", token).strip("_-")
    token = token or "root"
    return token[:60]


def path_of(url: str) -> str:
    """Return the URL path (without query/fragment), e.g. ``/search``.

    Used as the human-facing ``path`` field in an index record. The root is
    reported as ``"/"``.
    """
    return urlsplit(url).path or "/"


def timestamp_token(when: datetime | None = None) -> str:
    """Return a compact, sortable timestamp token, e.g. ``20261027-170215``.

    Uses timezone-aware local time so the token reflects the wall clock where
    the snapshot was captured.
    """
    when = when or datetime.now().astimezone()
    return when.strftime("%Y%m%d-%H%M%S")


def snapshot_id(url: str, when: datetime | None = None) -> str:
    """Return the artifact-folder name for a snapshot: ``<slug>_<timestamp>``.

    Combining the sub-page slug with a timestamp keeps repeated captures of the
    same page distinct and chronologically sortable.
    """
    return f"{slugify_path(url)}_{timestamp_token(when)}"
