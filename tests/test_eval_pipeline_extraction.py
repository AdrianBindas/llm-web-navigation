"""Tests for eval_pipeline.extraction.CachedExtractor (Task 3).

Uses fake extractor factories (no Playwright, no network). The cache root is a
pytest tmp_path so nothing touches the real results/ dir.
"""

import pytest

from eval_pipeline.extraction import (
    ANNOTATED_FILENAME,
    PSEUDO_HTML_FILENAME,
    CachedExtractor,
    ExtractionFailure,
    ExtractionTimeout,
    slugify_url,
)

SAMPLE_HTML = (
    '<body data-bounds="0,0,1280,900" data-interactible="true">\n'
    ' <a data-bounds="48,24,28,16" data-interactible="true" href="/home">Home</a>\n'
    '</body>\n'
)


class _FakeResult:
    def __init__(self, html, boxes):
        self.html = html
        self.boxes = boxes


class _FakeExtractor:
    """Stand-in for PageExtractor.run that records invocations.

    When ``write_dir`` is set it mimics the real extractor by writing the
    pseudo-HTML file into the configured output dir; otherwise it leaves the
    provider to persist it.
    """

    def __init__(self, counter, html=SAMPLE_HTML, boxes=None, write=False):
        self._counter = counter
        self._html = html
        self._boxes = boxes if boxes is not None else [(0, 0, 10, 10), (1, 1, 5, 5)]
        self._write = write
        # Mimic PageExtractor.output.config shape so _configure_output works.
        self.output = type("O", (), {})()
        self.output.config = type("C", (), {})()

    def run(self, url):
        self._counter["calls"] += 1
        if self._write:
            cfg = self.output.config
            from pathlib import Path

            out = Path(cfg.output_dir) / cfg.html_path
            out.write_text(self._html, encoding="utf-8")
        return _FakeResult(self._html, self._boxes)


def test_cache_miss_then_hit_does_not_reinvoke(tmp_path):
    counter = {"calls": 0}
    extractor = CachedExtractor(
        extractor_factory=lambda: _FakeExtractor(counter),
        cache_root=tmp_path,
    )

    first = extractor.extract("https://example.com/")
    assert first.from_cache is False
    assert counter["calls"] == 1
    assert first.pseudo_html == SAMPLE_HTML
    # num_boxes comes from the result's boxes list.
    assert first.num_boxes == 2

    # pseudo_html.txt was persisted under the slug dir.
    slug_dir = tmp_path / slugify_url("https://example.com/")
    assert (slug_dir / PSEUDO_HTML_FILENAME).exists()

    # Second call is a cache hit; the factory/run is not invoked again.
    second = extractor.extract("https://example.com/")
    assert second.from_cache is True
    assert counter["calls"] == 1
    assert second.pseudo_html == SAMPLE_HTML


def test_force_refresh_reinvokes(tmp_path):
    counter = {"calls": 0}
    url = "https://example.com/"

    CachedExtractor(
        extractor_factory=lambda: _FakeExtractor(counter),
        cache_root=tmp_path,
    ).extract(url)
    assert counter["calls"] == 1

    # A fresh provider with force_refresh re-runs despite the existing cache.
    refreshed = CachedExtractor(
        extractor_factory=lambda: _FakeExtractor(counter),
        cache_root=tmp_path,
        force_refresh=True,
    ).extract(url)
    assert counter["calls"] == 2
    assert refreshed.from_cache is False


def test_extractor_that_writes_output_is_respected(tmp_path):
    # When the extractor itself writes pseudo_html.txt (like the real one via
    # OutputConfig), the provider should not overwrite and should pick it up.
    counter = {"calls": 0}
    extractor = CachedExtractor(
        extractor_factory=lambda: _FakeExtractor(counter, write=True),
        cache_root=tmp_path,
    )
    result = extractor.extract("https://writer.example/")
    assert result.pseudo_html == SAMPLE_HTML
    slug_dir = tmp_path / slugify_url("https://writer.example/")
    assert (slug_dir / PSEUDO_HTML_FILENAME).read_text(encoding="utf-8") == SAMPLE_HTML


def test_timeout_is_translated(tmp_path):
    class _TimeoutExtractor:
        def run(self, url):
            raise RuntimeError("Navigation Timeout exceeded")

    provider = CachedExtractor(
        extractor_factory=lambda: _TimeoutExtractor(),
        cache_root=tmp_path,
    )
    with pytest.raises(ExtractionTimeout):
        provider.extract("https://slow.example/")


def test_timeout_by_exception_classname(tmp_path):
    class TimeoutError_(Exception):
        pass

    class _TimeoutExtractor:
        def run(self, url):
            raise TimeoutError_("boom")

    provider = CachedExtractor(
        extractor_factory=lambda: _TimeoutExtractor(),
        cache_root=tmp_path,
    )
    with pytest.raises(ExtractionTimeout):
        provider.extract("https://slow.example/")


def test_generic_failure_is_translated(tmp_path):
    class _BrokenExtractor:
        def run(self, url):
            raise ValueError("DNS exploded")

    provider = CachedExtractor(
        extractor_factory=lambda: _BrokenExtractor(),
        cache_root=tmp_path,
    )
    with pytest.raises(ExtractionFailure):
        provider.extract("https://broken.example/")


def test_annotated_artifact_recorded_when_present(tmp_path):
    counter = {"calls": 0}
    url = "https://pics.example/"
    provider = CachedExtractor(
        extractor_factory=lambda: _FakeExtractor(counter),
        cache_root=tmp_path,
    )
    provider.extract(url)
    # Simulate the annotated image the real extractor would have written.
    slug_dir = tmp_path / slugify_url(url)
    (slug_dir / ANNOTATED_FILENAME).write_bytes(b"\x89PNG")

    hit = provider.extract(url)
    assert hit.from_cache is True
    assert "annotated_screenshot" in hit.artifacts


def test_slugify_url_is_filesystem_safe():
    assert slugify_url("https://www.youtube.com/") == "www_youtube_com"
    assert slugify_url("https://dennikn.sk/minuta/") == "dennikn_sk_minuta"
    # No path separators or scheme punctuation survive.
    slug = slugify_url("https://a.b/c?d=e&f=g")
    assert "/" not in slug and ":" not in slug and "?" not in slug
