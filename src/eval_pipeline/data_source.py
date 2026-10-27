"""Data sources for the evaluation pipeline.

A :class:`DataSource` yields :class:`~eval_pipeline.models.WebsiteCase`
objects. :class:`JsonDataSource` reads the project's website-actions JSON
(a list of ``{"url", "lang", "type", "actions": [...]}`` records) and turns
each record into one :class:`WebsiteCase`. The pipeline later produces one
prediction per instruction in each case.

The interface is deliberately small (a single :meth:`load`) so alternative
sources -- a CSV reader, a database query, an in-memory list for tests -- can
be dropped in without touching the orchestrator.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path

from .constants import DEFAULT_SOURCE_PATH
from .models import WebsiteCase

logger = logging.getLogger(__name__)


class DataSource(ABC):
    """Interface for anything that yields website cases to evaluate."""

    @abstractmethod
    def load(self) -> list[WebsiteCase]:
        """Return the list of :class:`WebsiteCase` to evaluate."""


class JsonDataSource(DataSource):
    """
    Load website cases from a JSON list of website-action records.

    Each record must have a ``url`` and an ``actions`` list. Every other
    scalar key (e.g. ``lang``, ``type``, or anything a future dataset adds) is
    collected into the case's ``tags`` map and carried through for
    per-category reporting -- the source hard-wires no particular metadata
    field. Records whose ``actions`` list is empty are skipped (with a
    warning), so a file like ``website_samples.json`` -- same schema but no
    actions yet -- loads cleanly to an empty set rather than raising.

    ``max_sites`` optionally caps how many cases are returned (applied after
    skipping empty-action records), keeping smoke-test runs fast. ``None``
    (the default) returns every case.
    """

    # Keys consumed directly by the loader; everything else becomes a tag.
    _RESERVED_KEYS = ("url", "actions")

    def __init__(self, path: str | Path = DEFAULT_SOURCE_PATH, max_sites: int | None = None):
        self.path = Path(path)
        self.max_sites = max_sites

    def load(self) -> list[WebsiteCase]:
        with open(self.path, encoding="utf-8") as f:
            records = json.load(f)

        if not isinstance(records, list):
            # ValueError (not TypeError): malformed file *content*, not a bad
            # argument type passed by a caller.
            raise ValueError(  # noqa: TRY004
                f"{self.path}: expected a JSON list of records, got {type(records).__name__}"
            )

        cases: list[WebsiteCase] = []
        for i, record in enumerate(records):
            url = record.get("url")
            if not url:
                logger.warning("%s: record %d has no 'url'; skipping.", self.path, i)
                continue
            instructions = record.get("actions") or []
            if not instructions:
                logger.warning(
                    "%s: %s has no actions; skipping.", self.path, url
                )
                continue
            tags = {
                key: str(value)
                for key, value in record.items()
                if key not in self._RESERVED_KEYS and value is not None
            }
            cases.append(
                WebsiteCase(
                    url=url,
                    instructions=list(instructions),
                    tags=tags,
                )
            )

        if self.max_sites is not None:
            cases = cases[: self.max_sites]

        logger.info("Loaded %d website case(s) from %s", len(cases), self.path)
        return cases
