"""The on-disk snapshot index: a JSON object grouping snapshot records by domain.

Shape of ``data/snapshots.json``::

    {
      "google.com": [
        {
          "url": "https://www.google.com/search?q=cats",
          "path": "/search",
          "timestamp": "2026-10-27T17:02:15",
          "artifact_dir": "data/snapshots/google.com/search_20261027-170215",
          "title": "cats - Google Search",
          "viewport": {"width": 1280, "height": 800},
          "user_agent": "Mozilla/5.0 ..."
        }
      ]
    }

Records are grouped under :func:`snapshot_archiver.naming.domain_of` keys so a
domain and its sub-pages stay together. Writes are atomic (temp file +
``os.replace``) so a crash never leaves a half-written index.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .constants import PROJECT_ROOT, SNAPSHOTS_INDEX_PATH
from .naming import domain_of


@dataclass
class SnapshotRecord:
    """One archived page. ``artifact_dir`` is stored relative to the project
    root so the index stays portable across machines."""

    url: str
    path: str
    timestamp: str
    artifact_dir: str
    title: str = ""
    viewport: dict = field(default_factory=dict)
    user_agent: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SnapshotRecord:
        known = {f: data.get(f) for f in cls.__dataclass_fields__}
        return cls(**known)


class SnapshotIndex:
    """Load/modify/persist the domain-grouped snapshot index."""

    def __init__(self, path: os.PathLike | str | None = None, data: dict | None = None):
        self.path = Path(path) if path is not None else Path(SNAPSHOTS_INDEX_PATH)
        # domain -> list[dict]
        self._data: dict[str, list[dict]] = data if data is not None else {}

    # --- construction -----------------------------------------------------

    @classmethod
    def load(cls, path: os.PathLike | str | None = None) -> SnapshotIndex:
        """Load the index from ``path``, or return an empty one if it does not
        exist yet. A malformed/empty file is treated as empty."""
        p = Path(path) if path is not None else Path(SNAPSHOTS_INDEX_PATH)
        if not p.exists():
            return cls(path=p, data={})
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError):
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        return cls(path=p, data=raw)

    # --- mutation ---------------------------------------------------------

    def add_record(self, record: SnapshotRecord) -> None:
        """Append ``record`` to its domain bucket (created on first use)."""
        domain = domain_of(record.url)
        self._data.setdefault(domain, []).append(record.to_dict())

    # --- queries ----------------------------------------------------------

    def domains(self) -> list[str]:
        return sorted(self._data.keys())

    def records_for(self, domain: str) -> list[dict]:
        return list(self._data.get(domain, []))

    def list_by_domain(self) -> dict[str, list[dict]]:
        """Return a plain dict (domain -> records) in sorted domain order."""
        return {d: list(self._data[d]) for d in self.domains()}

    def total_records(self) -> int:
        return sum(len(v) for v in self._data.values())

    def as_dict(self) -> dict:
        return {d: list(self._data[d]) for d in self._data}

    # --- persistence ------------------------------------------------------

    def save(self) -> Path:
        """Atomically write the index to ``self.path`` (pretty-printed UTF-8).

        Returns the path written. Parent directories are created as needed.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = json.dumps(self.as_dict(), indent=2, ensure_ascii=False)
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self.path)
        return self.path


def relative_to_project(path: os.PathLike | str) -> str:
    """Return ``path`` relative to the project root with forward slashes, for
    stable, portable storage in the index. Falls back to the absolute POSIX
    form if ``path`` is outside the project tree."""
    p = Path(path).resolve()
    try:
        rel = p.relative_to(Path(PROJECT_ROOT))
    except ValueError:
        return p.as_posix()
    return rel.as_posix()
