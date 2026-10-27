"""End-to-end tests for eval_pipeline.pipeline (Task 5).

Uses stub DataSource / ExtractionProvider and the offline RandomModel, so no
browser and no network are involved. Results are written to a tmp_path.
"""

import json

from action_predictor import RandomModel
from eval_pipeline import (
    DataSource,
    Extraction,
    ExtractionProvider,
    Pipeline,
    PipelineConfig,
    WebsiteCase,
)
from eval_pipeline.constants import (
    STATUS_EMPTY_CANDIDATES,
    STATUS_EXTRACTION_ERROR,
    STATUS_EXTRACTION_TIMEOUT,
    STATUS_OK,
)
from eval_pipeline.extraction import ExtractionFailure, ExtractionTimeout
from eval_pipeline.results import RESULTS_FILENAME, SUMMARY_FILENAME

PSEUDO_HTML = (
    '<body data-bounds="0,0,1280,900" data-interactible="true">\n'
    ' <a data-bounds="48,24,28,16" data-interactible="true" href="/home">Home</a>\n'
    ' <input data-bounds="456,12,300,40" data-interactible="true" placeholder="Search" type="text"></input>\n'
    ' <button data-bounds="800,12,40,40" data-interactible="true">Go</button>\n'
    '</body>\n'
)


class _StubSource(DataSource):
    def __init__(self, cases):
        self._cases = cases

    def load(self):
        return self._cases


class _StubExtractor(ExtractionProvider):
    """Returns canned extractions keyed by URL; may raise typed errors."""

    def __init__(self, by_url):
        self._by_url = by_url
        self.calls = []

    def extract(self, url):
        self.calls.append(url)
        outcome = self._by_url[url]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _run(tmp_path, source, extractor, **kwargs):
    cfg = PipelineConfig(
        source=source,
        extraction_provider=extractor,
        model=RandomModel(seed=0),
        output_root=tmp_path,
        **kwargs,
    )
    pipeline = Pipeline(cfg)
    summary = pipeline.run()
    return summary, pipeline.run_dir


def test_one_record_per_instruction_and_deterministic(tmp_path):
    case = WebsiteCase(
        url="https://a.com/",
        instructions=["Click a link", "Search cats", "Scroll down"],
        tags={"lang": "english", "type": "news"},
    )
    extractor = _StubExtractor(
        {"https://a.com/": Extraction(pseudo_html=PSEUDO_HTML, num_boxes=4)}
    )
    summary, run_dir = _run(tmp_path, _StubSource([case]), extractor)

    results = json.loads((run_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    # One record per instruction.
    assert len(results) == 3
    assert all(r["status"] == STATUS_OK for r in results)
    # Each OK record carries a predicted action and the case tags.
    assert all(r["predicted_action"] is not None for r in results)
    assert all(r["tags"] == {"lang": "english", "type": "news"} for r in results)
    assert summary.total == 3
    # RandomModel(seed=0) is deterministic: a second run yields identical actions.
    extractor2 = _StubExtractor(
        {"https://a.com/": Extraction(pseudo_html=PSEUDO_HTML, num_boxes=4)}
    )
    _, run_dir2 = _run(tmp_path / "second", _StubSource([case]), extractor2)
    results2 = json.loads((run_dir2 / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert [r["predicted_action"] for r in results] == [
        r["predicted_action"] for r in results2
    ]


def test_extraction_called_once_per_site(tmp_path):
    case = WebsiteCase(url="https://a.com/", instructions=["i1", "i2", "i3"])
    extractor = _StubExtractor(
        {"https://a.com/": Extraction(pseudo_html=PSEUDO_HTML, num_boxes=4)}
    )
    _run(tmp_path, _StubSource([case]), extractor)
    # Extraction happens once for the site, not once per instruction.
    assert extractor.calls == ["https://a.com/"]


def test_timeout_marks_all_instructions(tmp_path):
    case = WebsiteCase(url="https://slow.com/", instructions=["i1", "i2"])
    extractor = _StubExtractor({"https://slow.com/": ExtractionTimeout("timed out")})
    summary, run_dir = _run(tmp_path, _StubSource([case]), extractor)
    results = json.loads((run_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert len(results) == 2
    assert all(r["status"] == STATUS_EXTRACTION_TIMEOUT for r in results)
    assert all(r["predicted_action"] is None for r in results)
    assert summary.counts_by_status[STATUS_EXTRACTION_TIMEOUT] == 2


def test_extraction_failure_recorded(tmp_path):
    case = WebsiteCase(url="https://bad.com/", instructions=["i1"])
    extractor = _StubExtractor({"https://bad.com/": ExtractionFailure("dns")})
    summary, _ = _run(tmp_path, _StubSource([case]), extractor)
    assert summary.counts_by_status[STATUS_EXTRACTION_ERROR] == 1


def test_empty_candidates_when_no_interactibles(tmp_path):
    # Pseudo-HTML with no data-interactible markers -> no candidates.
    html = '<div data-bounds="0,0,10,10">just text</div>\n'
    case = WebsiteCase(url="https://empty.com/", instructions=["do it"])
    extractor = _StubExtractor(
        {"https://empty.com/": Extraction(pseudo_html=html, num_boxes=1)}
    )
    _summary, run_dir = _run(tmp_path, _StubSource([case]), extractor)
    results = json.loads((run_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert results[0]["status"] == STATUS_EMPTY_CANDIDATES
    assert results[0]["predicted_action"] is None
    assert results[0]["num_candidates"] == 0


def test_mixed_run_summary_and_files(tmp_path):
    cases = [
        WebsiteCase(url="https://ok.com/", instructions=["a", "b"], tags={"type": "x"}),
        WebsiteCase(url="https://slow.com/", instructions=["c"], tags={"type": "y"}),
    ]
    extractor = _StubExtractor(
        {
            "https://ok.com/": Extraction(pseudo_html=PSEUDO_HTML, num_boxes=4),
            "https://slow.com/": ExtractionTimeout("t"),
        }
    )
    summary, run_dir = _run(tmp_path, _StubSource(cases), extractor)
    assert summary.total == 3
    assert summary.counts_by_status[STATUS_OK] == 2
    assert summary.counts_by_status[STATUS_EXTRACTION_TIMEOUT] == 1
    assert summary.counts_by_tag["type"] == {"x": 2, "y": 1}
    # error_breakdown excludes ok.
    assert STATUS_OK not in summary.error_breakdown
    assert (run_dir / SUMMARY_FILENAME).exists()


def test_ground_truth_attached_when_available(tmp_path):
    case = WebsiteCase(url="https://a.com/", instructions=["click home"])
    extractor = _StubExtractor(
        {"https://a.com/": Extraction(pseudo_html=PSEUDO_HTML, num_boxes=4)}
    )

    def gt(url, instruction):
        if (url, instruction) == ("https://a.com/", "click home"):
            return {"action_type": "click", "element": {"index": 0}}
        return None

    _, run_dir = _run(tmp_path, _StubSource([case]), extractor, ground_truth=gt)
    results = json.loads((run_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert results[0]["ground_truth"] == {
        "action_type": "click",
        "element": {"index": 0},
    }


def test_strict_reraises_on_extraction_error(tmp_path):
    import pytest

    case = WebsiteCase(url="https://bad.com/", instructions=["i1"])
    extractor = _StubExtractor({"https://bad.com/": ExtractionFailure("boom")})
    cfg = PipelineConfig(
        source=_StubSource([case]),
        extraction_provider=extractor,
        model=RandomModel(seed=0),
        output_root=tmp_path,
        strict=True,
    )
    with pytest.raises(ExtractionFailure):
        Pipeline(cfg).run()


def test_timing_recorded_for_live_extraction_and_prediction(tmp_path):
    case = WebsiteCase(url="https://a.com/", instructions=["i1", "i2"])
    # from_cache defaults to False -> live fetch.
    extractor = _StubExtractor(
        {"https://a.com/": Extraction(pseudo_html=PSEUDO_HTML, num_boxes=4)}
    )
    _summary, run_dir = _run(tmp_path, _StubSource([case]), extractor)
    results = json.loads((run_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    # Live extraction -> every record for the site carries a non-null,
    # non-negative extraction_seconds; OK predictions carry prediction_seconds.
    for r in results:
        assert r["extraction_seconds"] is not None
        assert r["extraction_seconds"] >= 0.0
        assert r["prediction_seconds"] is not None
        assert r["prediction_seconds"] >= 0.0


def test_extraction_seconds_null_on_cache_hit(tmp_path):
    case = WebsiteCase(url="https://a.com/", instructions=["i1"])
    extractor = _StubExtractor(
        {
            "https://a.com/": Extraction(
                pseudo_html=PSEUDO_HTML, num_boxes=4, from_cache=True
            )
        }
    )
    _summary, run_dir = _run(tmp_path, _StubSource([case]), extractor)
    results = json.loads((run_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    # Cache hit -> extraction_seconds is null; prediction still timed.
    assert results[0]["extraction_seconds"] is None
    assert results[0]["prediction_seconds"] is not None


def test_prediction_seconds_null_when_predictor_skipped(tmp_path):
    # empty_candidates: predictor never runs -> prediction_seconds stays None.
    html = '<div data-bounds="0,0,10,10">just text</div>\n'
    case = WebsiteCase(url="https://empty.com/", instructions=["do it"])
    extractor = _StubExtractor(
        {"https://empty.com/": Extraction(pseudo_html=html, num_boxes=1)}
    )
    _summary, run_dir = _run(tmp_path, _StubSource([case]), extractor)
    results = json.loads((run_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert results[0]["status"] == STATUS_EMPTY_CANDIDATES
    assert results[0]["prediction_seconds"] is None
    # Live fetch still recorded an extraction time.
    assert results[0]["extraction_seconds"] is not None


def test_timing_null_on_extraction_failure(tmp_path):
    case = WebsiteCase(url="https://slow.com/", instructions=["i1"])
    extractor = _StubExtractor({"https://slow.com/": ExtractionTimeout("t")})
    _summary, run_dir = _run(tmp_path, _StubSource([case]), extractor)
    results = json.loads((run_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    # Extraction never produced a result -> both timings null.
    assert results[0]["extraction_seconds"] is None
    assert results[0]["prediction_seconds"] is None
