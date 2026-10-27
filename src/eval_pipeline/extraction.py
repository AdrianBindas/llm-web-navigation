"""Page extraction for the evaluation pipeline, with a shared on-disk cache.

An :class:`ExtractionProvider` turns a URL into an :class:`Extraction` (the
pseudo-HTML the action predictor consumes, plus saved artifact paths and the
candidate-box count). :class:`CachedExtractor` wraps the project's
``page_extractor.PageExtractor`` and caches each site's artifacts under
``results/_cache/<url-slug>/`` so a site is only fetched once across runs
unless ``force_refresh`` is set.

Failures are surfaced as typed exceptions -- :class:`ExtractionTimeout` and
:class:`ExtractionFailure` -- so the orchestrator can categorize them
(timeout vs. other error) without depending on Playwright's exception types.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from .constants import CACHE_DIR_NAME, DEFAULT_OUTPUT_ROOT, PROJECT_ROOT

logger = logging.getLogger(__name__)

# Filename the pseudo-HTML is cached under inside each site's cache dir. Its
# presence is the cache-hit signal.
PSEUDO_HTML_FILENAME = "pseudo_html.txt"
# Annotated screenshot filename (written by the extractor via OutputConfig).
ANNOTATED_FILENAME = "annotated_screenshot.png"


class ExtractionError(Exception):
    """Base class for extraction failures surfaced by an ExtractionProvider."""


class ExtractionTimeout(ExtractionError):
    """The browser timed out loading/extracting the page."""


class ExtractionFailure(ExtractionError):
    """Any non-timeout failure during extraction."""


@dataclass
class Extraction:
    """
    Result of extracting one page.

    ``pseudo_html`` is the filtered pseudo-HTML fed to the action predictor.
    ``artifacts`` maps artifact names to saved paths (project-root-relative
    where possible, else absolute). ``num_boxes`` is the number of bounding
    boxes found (a rough richness signal). ``from_cache`` records whether this
    came from the on-disk cache rather than a live fetch.
    """

    pseudo_html: str
    artifacts: dict[str, str] = field(default_factory=dict)
    num_boxes: int = 0
    from_cache: bool = False


class ExtractionProvider(ABC):
    """Interface for anything that turns a URL into an :class:`Extraction`."""

    @abstractmethod
    def extract(self, url: str) -> Extraction:
        """Extract ``url``.

        Must raise :class:`ExtractionTimeout` on a load/extract timeout and
        :class:`ExtractionFailure` on any other extraction error.
        """


def slugify_url(url: str) -> str:
    """
    Turn a URL into a filesystem-safe, stable slug for its cache directory.

    Drops the scheme, keeps host + path, and replaces every run of
    non-alphanumeric characters with a single underscore (trimmed). Falls back
    to the raw URL if parsing yields nothing.
    """
    parsed = urlparse(url if "://" in url else f"//{url}")
    base = (parsed.netloc + parsed.path) or url
    slug = re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_").lower()
    return slug or "site"


def _relativize(path: Path) -> str:
    """Return ``path`` relative to the project root when possible, else absolute."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


class CachedExtractor(ExtractionProvider):
    """
    Extract pages via ``PageExtractor``, caching artifacts per site on disk.

    ``extractor_factory`` is a zero-arg callable returning an object with a
    ``run(url)`` method (the real ``PageExtractor`` by default, or a stub in
    tests). It is only invoked on a cache miss (or when ``force_refresh`` is
    set), so a fully cached run touches neither the browser nor the network.

    Artifacts for a site live under ``<cache_root>/<slug>/``: the pseudo-HTML
    (``pseudo_html.txt``) and the annotated screenshot
    (``annotated_screenshot.png``). The pseudo-HTML file's presence is the
    cache-hit signal.
    """

    def __init__(
        self,
        extractor_factory=None,
        cache_root: str | Path | None = None,
        force_refresh: bool = False,
    ):
        if extractor_factory is None:
            # Imported lazily so importing this module stays cheap and does not
            # require Playwright until an actual (live) extraction is needed.
            def extractor_factory():
                from page_extractor import PageExtractor

                return PageExtractor()

        self.extractor_factory = extractor_factory
        self.cache_root = Path(cache_root) if cache_root is not None else (
            DEFAULT_OUTPUT_ROOT / CACHE_DIR_NAME
        )
        self.force_refresh = force_refresh

    def _site_dir(self, url: str) -> Path:
        return self.cache_root / slugify_url(url)

    def extract(self, url: str) -> Extraction:
        site_dir = self._site_dir(url)
        pseudo_path = site_dir / PSEUDO_HTML_FILENAME

        if pseudo_path.exists() and not self.force_refresh:
            logger.info("Cache hit for %s (%s)", url, site_dir)
            return self._load_from_cache(site_dir, pseudo_path)

        logger.info("Cache miss for %s; extracting live.", url)
        return self._extract_live(url, site_dir)

    def _load_from_cache(self, site_dir: Path, pseudo_path: Path) -> Extraction:
        pseudo_html = pseudo_path.read_text(encoding="utf-8")
        artifacts = {"pseudo_html": _relativize(pseudo_path)}
        annotated = site_dir / ANNOTATED_FILENAME
        if annotated.exists():
            artifacts["annotated_screenshot"] = _relativize(annotated)
        return Extraction(
            pseudo_html=pseudo_html,
            artifacts=artifacts,
            num_boxes=_count_boxes(pseudo_html),
            from_cache=True,
        )

    def _extract_live(self, url: str, site_dir: Path) -> Extraction:
        site_dir.mkdir(parents=True, exist_ok=True)
        extractor = self.extractor_factory()
        self._configure_output(extractor, site_dir)

        try:
            result = extractor.run(url)
        except Exception as exc:
            if _is_timeout(exc):
                raise ExtractionTimeout(f"Timeout extracting {url}: {exc}") from exc
            raise ExtractionFailure(f"Failed extracting {url}: {exc}") from exc

        pseudo_html = getattr(result, "html", None)
        if pseudo_html is None:
            raise ExtractionFailure(
                f"Extractor returned no html for {url}: {result!r}"
            )

        # The extractor writes pseudo_html.txt / annotated_screenshot.png via
        # its OutputConfig; make sure the pseudo-HTML is persisted even if a
        # stub extractor did not write it.
        pseudo_path = site_dir / PSEUDO_HTML_FILENAME
        if not pseudo_path.exists():
            pseudo_path.write_text(pseudo_html, encoding="utf-8")

        artifacts = {"pseudo_html": _relativize(pseudo_path)}
        annotated = site_dir / ANNOTATED_FILENAME
        if annotated.exists():
            artifacts["annotated_screenshot"] = _relativize(annotated)

        boxes = getattr(result, "boxes", None)
        num_boxes = len(boxes) if boxes is not None else _count_boxes(pseudo_html)

        return Extraction(
            pseudo_html=pseudo_html,
            artifacts=artifacts,
            num_boxes=num_boxes,
            from_cache=False,
        )

    @staticmethod
    def _configure_output(extractor, site_dir: Path) -> None:
        """Point the extractor's OutputWriter at this site's cache dir.

        Best-effort: the real PageExtractor exposes ``output`` (an
        OutputWriter) with a ``config``; redirect its paths so artifacts land
        under the cache dir. Silently skipped for stubs without this shape.
        """
        output = getattr(extractor, "output", None)
        config = getattr(output, "config", None)
        if config is None:
            return
        try:
            config.output_dir = site_dir
            config.html_path = PSEUDO_HTML_FILENAME
            config.annotated_path = ANNOTATED_FILENAME
        except Exception:
            logger.debug("Could not configure extractor output paths.", exc_info=True)


def _count_boxes(pseudo_html: str) -> int:
    """Count ``data-bounds`` occurrences as a cheap bounding-box tally."""
    return pseudo_html.count("data-bounds=")


def _is_timeout(exc: Exception) -> bool:
    """Heuristically detect a Playwright (or generic) timeout exception.

    Avoids importing Playwright here: matches by class name so the dependency
    is not required to classify an error.
    """
    name = type(exc).__name__.lower()
    if "timeout" in name:
        return True
    return "timeout" in str(exc).lower()
