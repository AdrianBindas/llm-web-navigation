"""Action-predictor evaluation pipeline.

Fetches each website's page via the ``page_extractor`` (caching artifacts),
runs each site's natural-language instruction through the ``action_predictor``,
and records per-run results plus error/summary statistics. Every stage (data
source, extractor config, decision-model backend) is swappable.
"""

from . import constants
from .data_source import DataSource, JsonDataSource
from .extraction import (
    CachedExtractor,
    Extraction,
    ExtractionError,
    ExtractionFailure,
    ExtractionProvider,
    ExtractionTimeout,
    slugify_url,
)
from .models import PredictionRecord, RunSummary, TimingStats, WebsiteCase
from .pipeline import Pipeline, PipelineConfig
from .results import ResultSink, summarize

__all__ = [
    "CachedExtractor",
    "DataSource",
    "Extraction",
    "ExtractionError",
    "ExtractionFailure",
    "ExtractionProvider",
    "ExtractionTimeout",
    "JsonDataSource",
    "Pipeline",
    "PipelineConfig",
    "PredictionRecord",
    "ResultSink",
    "RunSummary",
    "TimingStats",
    "WebsiteCase",
    "constants",
    "slugify_url",
    "summarize",
]
