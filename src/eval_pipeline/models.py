"""Data models for the action-predictor evaluation pipeline.

Three dataclasses carry data through the pipeline:

* :class:`WebsiteCase` -- one website plus the natural-language instruction(s)
  to evaluate against it (produced by a ``DataSource``).
* :class:`PredictionRecord` -- the outcome of a single (website x instruction)
  evaluation: the predicted action, its status/error, artifact paths, and a
  ``ground_truth`` slot (``None`` until ground truth is available).
* :class:`RunSummary` -- run-level aggregate statistics, including the count of
  each error category and a timing block (:class:`TimingStats` for extraction
  and prediction).

All are plain dataclasses so they serialize to JSON via
``dataclasses.asdict``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WebsiteCase:
    """
    One website and the instructions to evaluate against it.

    ``instructions`` is the list of natural-language actions authored for the
    site (e.g. "Search for 'funny cat'"); the pipeline produces one prediction
    per instruction. ``tags`` is a free-form metadata map carried through from
    the dataset (e.g. ``{"lang": "english", "type": "news"}``) and used for
    per-category reporting; the pipeline makes no assumption about which keys
    are present.
    """

    url: str
    instructions: list[str]
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class PredictionRecord:
    """
    The outcome of evaluating a single instruction against a single website.

    ``status`` is one of the ``STATUS_*`` values in
    :mod:`eval_pipeline.constants`. On success ``predicted_action`` holds the
    serialized :class:`~action_predictor.models.Action` and ``error`` is
    ``None``; on failure ``predicted_action`` is ``None`` and ``error`` holds
    the message. ``tags`` carries the originating case's metadata (e.g. lang,
    type) for grouping. ``ground_truth`` is reserved for future labelled data
    and defaults to ``None``. ``artifacts`` maps artifact names to their saved
    paths (relative to the project root where possible).
    """

    url: str
    instruction: str
    status: str
    tags: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    predicted_action: dict | None = None
    ground_truth: dict | None = None
    num_candidates: int = 0
    artifacts: dict[str, str] = field(default_factory=dict)
    # Wall-clock seconds. ``extraction_seconds`` is set only on a live fetch
    # (``None`` on a cache hit or when extraction never ran);
    # ``prediction_seconds`` is set only when the predictor actually ran
    # (``None`` for cache/empty/extraction-failure records).
    extraction_seconds: float | None = None
    prediction_seconds: float | None = None


@dataclass
class TimingStats:
    """Summary timing aggregates (seconds) over a set of measurements.

    ``count`` is how many measurements contributed; the rest are ``None`` when
    ``count`` is 0.
    """

    count: int = 0
    total: float | None = None
    mean: float | None = None
    min: float | None = None
    max: float | None = None


@dataclass
class RunSummary:
    """
    Run-level aggregate statistics over a list of :class:`PredictionRecord`.

    ``counts_by_status`` tallies every status (success and each error
    category). ``counts_by_tag`` groups counts by tag: a nested map of
    ``{tag_key: {tag_value: count}}`` computed over whichever tag keys appear
    in the records. ``error_breakdown`` is the subset of ``counts_by_status``
    restricted to error categories (success excluded), ordered most-common
    first for a quick read of the dominant failure modes.

    ``timing`` holds ``{"extraction": TimingStats, "prediction": TimingStats}``:
    extraction aggregated over unique live-fetched sites (cache hits excluded),
    prediction aggregated over every (site x instruction) pair the predictor
    actually ran on.
    """

    total: int = 0
    counts_by_status: dict[str, int] = field(default_factory=dict)
    counts_by_tag: dict[str, dict[str, int]] = field(default_factory=dict)
    error_breakdown: dict[str, int] = field(default_factory=dict)
    timing: dict[str, TimingStats] = field(default_factory=dict)
