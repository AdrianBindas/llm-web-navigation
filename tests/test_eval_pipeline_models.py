"""Tests for the eval_pipeline data models and constants (Task 1).

Pure-Python, no browser or network: constructs each dataclass and asserts
``dataclasses.asdict`` round-trips fields and defaults.
"""

from dataclasses import asdict

from eval_pipeline import (
    PredictionRecord,
    RunSummary,
    TimingStats,
    WebsiteCase,
    constants,
)


def test_website_case_fields_and_defaults():
    case = WebsiteCase(url="https://example.com/", instructions=["Click a link"])
    assert case.url == "https://example.com/"
    assert case.instructions == ["Click a link"]
    # tags defaults to an empty dict.
    assert case.tags == {}
    assert asdict(case) == {
        "url": "https://example.com/",
        "instructions": ["Click a link"],
        "tags": {},
    }


def test_website_case_full():
    case = WebsiteCase(
        url="https://youtube.com/",
        instructions=["Click a video", "Search for 'funny cat'"],
        tags={"lang": "english", "type": "multimedia"},
    )
    assert asdict(case)["instructions"] == ["Click a video", "Search for 'funny cat'"]
    assert case.tags == {"lang": "english", "type": "multimedia"}


def test_website_case_tags_independent():
    a = WebsiteCase(url="u", instructions=["x"])
    b = WebsiteCase(url="v", instructions=["y"])
    a.tags["lang"] = "slovak"
    # Separate instances must not share the default tags dict.
    assert b.tags == {}


def test_prediction_record_defaults():
    rec = PredictionRecord(
        url="https://example.com/",
        instruction="Click a link",
        status=constants.STATUS_OK,
    )
    # Unspecified optional fields take their documented defaults.
    assert rec.error is None
    assert rec.predicted_action is None
    assert rec.ground_truth is None
    assert rec.num_candidates == 0
    assert rec.artifacts == {}
    assert rec.tags == {}
    assert rec.extraction_seconds is None
    assert rec.prediction_seconds is None
    # Round-trips to a plain dict.
    assert asdict(rec) == {
        "url": "https://example.com/",
        "instruction": "Click a link",
        "status": "ok",
        "tags": {},
        "error": None,
        "predicted_action": None,
        "ground_truth": None,
        "num_candidates": 0,
        "artifacts": {},
        "extraction_seconds": None,
        "prediction_seconds": None,
    }


def test_prediction_record_populated():
    action = {
        "action_type": "click",
        "element": {"index": 2, "text": "<a href='/x'>X</a>"},
        "text": None,
        "direction": None,
        "key": None,
    }
    rec = PredictionRecord(
        url="https://example.com/",
        instruction="Click X",
        status=constants.STATUS_OK,
        tags={"lang": "english", "type": "news"},
        predicted_action=action,
        num_candidates=5,
        artifacts={"pseudo_html": "results/_cache/example/pseudo_html.txt"},
    )
    d = asdict(rec)
    assert d["predicted_action"]["element"]["index"] == 2
    assert d["num_candidates"] == 5
    assert d["tags"] == {"lang": "english", "type": "news"}
    assert d["artifacts"]["pseudo_html"].endswith("pseudo_html.txt")
    # Separate instances must not share the default artifacts dict.
    other = PredictionRecord(url="u", instruction="i", status=constants.STATUS_OK)
    assert other.artifacts == {}


def test_run_summary_defaults_independent():
    s1 = RunSummary()
    s2 = RunSummary()
    assert s1.total == 0
    assert s1.counts_by_status == {}
    assert s1.counts_by_tag == {}
    assert s1.error_breakdown == {}
    assert s1.timing == {}
    # Mutating one default dict must not leak into another instance.
    s1.counts_by_status["ok"] = 1
    assert s2.counts_by_status == {}


def test_timing_stats_defaults():
    t = TimingStats()
    assert t.count == 0
    assert t.total is None
    assert t.mean is None
    assert t.min is None
    assert t.max is None
    assert asdict(t) == {
        "count": 0,
        "total": None,
        "mean": None,
        "min": None,
        "max": None,
    }


def test_status_constants_consistency():
    # STATUS_OK is not an error; ERROR_STATUSES are exactly the non-ok ones.
    assert constants.STATUS_OK == "ok"
    assert constants.STATUS_OK not in constants.ERROR_STATUSES
    assert set(constants.ALL_STATUSES) == {constants.STATUS_OK, *constants.ERROR_STATUSES}
    # No duplicates and a stable, success-first ordering.
    assert constants.ALL_STATUSES[0] == constants.STATUS_OK
    assert len(set(constants.ALL_STATUSES)) == len(constants.ALL_STATUSES)
