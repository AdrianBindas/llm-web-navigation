"""Pipeline orchestrator for action-predictor evaluation.

:class:`Pipeline` wires the swappable stages together: a
:class:`~eval_pipeline.data_source.DataSource` yields website cases, an
:class:`~eval_pipeline.extraction.ExtractionProvider` turns each URL into
pseudo-HTML (cached), and an ``action_predictor.ActionPredictor`` predicts an
action per instruction. Every (website x instruction) pair becomes one
:class:`~eval_pipeline.models.PredictionRecord`; failures are caught and
recorded with a status category (continue-and-record) unless ``strict`` is
set. Results and a summary are written via a
:class:`~eval_pipeline.results.ResultSink`.

:class:`PipelineConfig` holds the swappable pieces and run options. The model
is a single reusable ``DecisionModel`` *instance* (built once by the caller and
reused across every prediction and across repeated runs), so an expensive
backend such as Qwen is loaded only once; building it eagerly also fails fast
on a misconfiguration (missing API key, absent model). The extractor is a
provider instance for the same reason.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .constants import (
    STATUS_EMPTY_CANDIDATES,
    STATUS_EXTRACTION_ERROR,
    STATUS_EXTRACTION_TIMEOUT,
    STATUS_OK,
    STATUS_PREDICTOR_ERROR,
    STATUS_UNPARSEABLE_OUTPUT,
)
from .data_source import DataSource
from .extraction import (
    CachedExtractor,
    ExtractionProvider,
    ExtractionTimeout,
)
from .models import PredictionRecord, RunSummary, WebsiteCase
from .results import ResultSink, summarize

logger = logging.getLogger(__name__)

# Signature of a ground-truth lookup: (url, instruction) -> optional label dict.
GroundTruthLookup = Callable[[str, str], dict | None]


def _default_model():
    """Build the default decision model instance (offline, deterministic)."""
    from action_predictor import RandomModel

    return RandomModel(seed=0)


def _default_extractor_provider() -> ExtractionProvider:
    """Build the default extraction provider (cached, lazy PageExtractor)."""
    return CachedExtractor()


@dataclass
class PipelineConfig:
    """
    Configuration for a :class:`Pipeline` run.

    * ``source`` -- the :class:`DataSource` to evaluate (required).
    * ``extraction_provider`` -- the :class:`ExtractionProvider`; defaults to a
      cached ``PageExtractor``.
    * ``model`` -- a ``DecisionModel`` *instance*, built once by the caller and
      reused across all predictions (and across repeated ``run()`` calls).
      Defaults to ``RandomModel(seed=0)``. Passing an instance (rather than a
      factory) means a heavy backend such as Qwen is loaded once, and any
      construction error surfaces eagerly (fail-fast) rather than mid-run.
    * ``output_root`` -- where timestamped run dirs are written (``None`` ->
      the package default ``results/``).
    * ``strict`` -- if ``True``, re-raise the first error instead of recording
      it and continuing.
    * ``ground_truth`` -- optional ``(url, instruction) -> label`` lookup;
      attached to each record (``None`` when absent).
    * ``config_metadata`` -- extra key/values recorded in ``config.json``
      (e.g. the chosen model name). Never put secrets here.
    """

    source: DataSource
    extraction_provider: ExtractionProvider = field(default_factory=_default_extractor_provider)
    model: object = field(default_factory=_default_model)
    output_root: object = None
    strict: bool = False
    ground_truth: GroundTruthLookup | None = None
    config_metadata: dict = field(default_factory=dict)


class Pipeline:
    """Run the evaluation end-to-end and persist results."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def run(self) -> RunSummary:
        """Execute the pipeline and return the run :class:`RunSummary`."""
        cfg = self.config
        cases = cfg.source.load()
        logger.info("Evaluating %d website case(s).", len(cases))

        # The model is a single reusable instance; wrap it in a predictor once
        # and reuse across every prediction.
        from action_predictor import ActionPredictor

        predictor = ActionPredictor(model=cfg.model)

        records: list[PredictionRecord] = []
        for case in cases:
            records.extend(self._evaluate_case(case, predictor))

        summary = summarize(records)
        sink = ResultSink(output_root=cfg.output_root)
        sink.write(records, summary=summary, config=self._resolved_config(len(cases)))
        logger.info("Run complete: %s", sink.run_dir)
        self.run_dir = sink.run_dir
        return summary

    def _evaluate_case(
        self, case: WebsiteCase, predictor
    ) -> list[PredictionRecord]:
        """Extract the page once, then predict for each instruction."""
        cfg = self.config

        # Extraction is per-site; a failure fails all of that site's
        # instructions with the same status.
        start = time.perf_counter()
        try:
            extraction = cfg.extraction_provider.extract(case.url)
        except ExtractionTimeout as exc:
            return self._all_failed(case, STATUS_EXTRACTION_TIMEOUT, str(exc))
        except Exception as exc:
            if cfg.strict:
                raise
            return self._all_failed(case, STATUS_EXTRACTION_ERROR, str(exc))
        elapsed = time.perf_counter() - start

        # Record extraction time only for a live fetch; a cache hit's load time
        # is not a meaningful parse cost (see summary aggregation).
        extraction_seconds = None if getattr(extraction, "from_cache", False) else elapsed

        records = []
        for instruction in case.instructions:
            records.append(
                self._predict_one(
                    case, instruction, extraction, predictor, extraction_seconds
                )
            )
        return records

    def _predict_one(
        self, case: WebsiteCase, instruction: str, extraction, predictor,
        extraction_seconds: float | None = None,
    ) -> PredictionRecord:
        from dataclasses import asdict

        from action_predictor import ActionParseError

        base = self._record(case, instruction, STATUS_OK, extraction)
        base.extraction_seconds = extraction_seconds
        num_candidates = _count_candidates(extraction.pseudo_html)
        base.num_candidates = num_candidates

        # Page extracted but nothing interactible to target: record and skip
        # the predictor (an element-targeting prediction is not meaningful).
        if num_candidates == 0:
            base.status = STATUS_EMPTY_CANDIDATES
            base.error = "No interactible candidates in extracted pseudo-HTML."
            return base

        start = time.perf_counter()
        try:
            action = predictor.predict(extraction.pseudo_html, instruction)
        except ActionParseError as exc:
            base.prediction_seconds = time.perf_counter() - start
            base.status = STATUS_UNPARSEABLE_OUTPUT
            base.error = str(exc)
            return base
        except Exception as exc:
            if self.config.strict:
                raise
            base.prediction_seconds = time.perf_counter() - start
            base.status = STATUS_PREDICTOR_ERROR
            base.error = str(exc)
            return base

        base.prediction_seconds = time.perf_counter() - start
        base.predicted_action = asdict(action)
        return base

    def _all_failed(
        self, case: WebsiteCase, status: str, error: str
    ) -> list[PredictionRecord]:
        return [
            self._record(case, instruction, status, extraction=None, error=error)
            for instruction in case.instructions
        ]

    def _record(
        self, case: WebsiteCase, instruction: str, status: str, extraction, error=None
    ) -> PredictionRecord:
        ground_truth = None
        if self.config.ground_truth is not None:
            ground_truth = self.config.ground_truth(case.url, instruction)
        return PredictionRecord(
            url=case.url,
            instruction=instruction,
            status=status,
            tags=dict(case.tags),
            error=error,
            ground_truth=ground_truth,
            num_candidates=getattr(extraction, "num_boxes", 0) if extraction else 0,
            artifacts=dict(extraction.artifacts) if extraction else {},
        )

    def _resolved_config(self, num_cases: int) -> dict:
        cfg = self.config
        resolved = {
            "num_cases": num_cases,
            "strict": cfg.strict,
            "has_ground_truth": cfg.ground_truth is not None,
            "extraction_provider": type(cfg.extraction_provider).__name__,
        }
        resolved.update(cfg.config_metadata)
        return resolved


def _count_candidates(pseudo_html: str) -> int:
    """Count interactible candidate lines (matches parse_candidates' rule)."""
    from action_predictor import parse_candidates

    return len(parse_candidates(pseudo_html))
