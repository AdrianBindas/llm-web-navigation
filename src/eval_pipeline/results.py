"""Result persistence and run-level summary for the evaluation pipeline.

:func:`summarize` turns a list of :class:`~eval_pipeline.models.PredictionRecord`
into a :class:`~eval_pipeline.models.RunSummary` (status tallies, per-tag
grouping, and an error-only breakdown ordered most-common first).

:class:`ResultSink` writes a run to a fresh timestamped directory under the
output root: ``results.json`` (every record), ``summary.json`` (the aggregate
statistics), and ``config.json`` (the resolved run configuration, with secrets
referenced by name only -- never a key value).
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .constants import DEFAULT_OUTPUT_ROOT, ERROR_STATUSES
from .models import PredictionRecord, RunSummary, TimingStats

logger = logging.getLogger(__name__)

RESULTS_FILENAME = "results.json"
SUMMARY_FILENAME = "summary.json"
CONFIG_FILENAME = "config.json"


def _timing_stats(values: list[float]) -> TimingStats:
    """Build a :class:`TimingStats` from a list of second measurements.

    Values are rounded to milliseconds. Returns an empty (count=0) stats block
    when there are no measurements.
    """
    if not values:
        return TimingStats()
    total = sum(values)
    return TimingStats(
        count=len(values),
        total=round(total, 3),
        mean=round(total / len(values), 3),
        min=round(min(values), 3),
        max=round(max(values), 3),
    )


def summarize(records: list[PredictionRecord]) -> RunSummary:
    """
    Aggregate records into a :class:`RunSummary`.

    ``counts_by_status`` counts every status seen. ``counts_by_tag`` groups
    counts as ``{tag_key: {tag_value: count}}`` over whichever tag keys appear.
    ``error_breakdown`` keeps only the error statuses, ordered most-common
    first (ties fall back to the canonical ``ERROR_STATUSES`` order).

    ``timing`` holds two :class:`TimingStats` blocks:

    * ``"extraction"`` -- over *unique* live-fetched sites. One extraction
      serves all of a site's instructions, so the site's ``extraction_seconds``
      is counted once (not once per instruction); cache hits (``None``) are
      excluded.
    * ``"prediction"`` -- over every record where the predictor actually ran
      (``prediction_seconds`` not ``None``).
    """
    status_counts: Counter[str] = Counter()
    tag_counts: dict[str, Counter[str]] = defaultdict(Counter)

    # Extraction time is per-site; dedupe by URL so a multi-instruction site is
    # counted once. First non-null extraction_seconds seen for a URL wins.
    extraction_by_url: dict[str, float] = {}
    prediction_values: list[float] = []

    for rec in records:
        status_counts[rec.status] += 1
        for key, value in rec.tags.items():
            tag_counts[key][value] += 1
        if rec.extraction_seconds is not None and rec.url not in extraction_by_url:
            extraction_by_url[rec.url] = rec.extraction_seconds
        if rec.prediction_seconds is not None:
            prediction_values.append(rec.prediction_seconds)

    error_order = {status: i for i, status in enumerate(ERROR_STATUSES)}
    error_items = [
        (status, count)
        for status, count in status_counts.items()
        if status in error_order
    ]
    # Sort by count desc, then by canonical category order for stable ties.
    error_items.sort(key=lambda kv: (-kv[1], error_order[kv[0]]))

    return RunSummary(
        total=len(records),
        counts_by_status=dict(status_counts),
        counts_by_tag={key: dict(counter) for key, counter in tag_counts.items()},
        error_breakdown=dict(error_items),
        timing={
            "extraction": _timing_stats(list(extraction_by_url.values())),
            "prediction": _timing_stats(prediction_values),
        },
    )


class ResultSink:
    """
    Write a run's records, summary, and config to a timestamped directory.

    The directory is ``<output_root>/<timestamp>/`` (created on first write).
    ``run_dir`` is resolved eagerly in :meth:`__init__` so the caller can log
    or print the path before results exist.
    """

    def __init__(self, output_root: str | Path | None = None, timestamp: str | None = None):
        root = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
        stamp = timestamp or datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        self.run_dir = root / stamp

    def write(
        self,
        records: list[PredictionRecord],
        summary: RunSummary | None = None,
        config: dict | None = None,
    ) -> RunSummary:
        """Persist records (+ summary + optional config); return the summary."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        summary = summary or summarize(records)

        self._dump(RESULTS_FILENAME, [asdict(r) for r in records])
        self._dump(SUMMARY_FILENAME, asdict(summary))
        if config is not None:
            self._dump(CONFIG_FILENAME, config)

        logger.info("Wrote %d record(s) to %s", len(records), self.run_dir)
        return summary

    def _dump(self, filename: str, payload) -> None:
        path = self.run_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
