"""Tests for eval_pipeline.results (Task 4): summarize() and ResultSink."""

import json

from eval_pipeline import PredictionRecord
from eval_pipeline.constants import (
    STATUS_EXTRACTION_ERROR,
    STATUS_EXTRACTION_TIMEOUT,
    STATUS_OK,
    STATUS_PREDICTOR_ERROR,
    STATUS_UNPARSEABLE_OUTPUT,
)
from eval_pipeline.results import (
    CONFIG_FILENAME,
    RESULTS_FILENAME,
    SUMMARY_FILENAME,
    ResultSink,
    summarize,
)


def _rec(status, **tags):
    return PredictionRecord(url="u", instruction="i", status=status, tags=tags)


def test_summarize_counts_by_status_and_total():
    records = [
        _rec(STATUS_OK),
        _rec(STATUS_OK),
        _rec(STATUS_EXTRACTION_TIMEOUT),
        _rec(STATUS_PREDICTOR_ERROR),
    ]
    s = summarize(records)
    assert s.total == 4
    assert s.counts_by_status == {
        STATUS_OK: 2,
        STATUS_EXTRACTION_TIMEOUT: 1,
        STATUS_PREDICTOR_ERROR: 1,
    }


def test_summarize_error_breakdown_excludes_ok_and_orders_by_count():
    records = (
        [_rec(STATUS_OK)] * 3
        + [_rec(STATUS_EXTRACTION_ERROR)] * 1
        + [_rec(STATUS_UNPARSEABLE_OUTPUT)] * 4
        + [_rec(STATUS_EXTRACTION_TIMEOUT)] * 2
    )
    s = summarize(records)
    # OK excluded; most-common error first.
    assert STATUS_OK not in s.error_breakdown
    assert list(s.error_breakdown.items()) == [
        (STATUS_UNPARSEABLE_OUTPUT, 4),
        (STATUS_EXTRACTION_TIMEOUT, 2),
        (STATUS_EXTRACTION_ERROR, 1),
    ]


def test_summarize_groups_by_tag():
    records = [
        _rec(STATUS_OK, lang="english", type="news"),
        _rec(STATUS_OK, lang="slovak", type="news"),
        _rec(STATUS_EXTRACTION_ERROR, lang="english", type="travel"),
    ]
    s = summarize(records)
    assert s.counts_by_tag["lang"] == {"english": 2, "slovak": 1}
    assert s.counts_by_tag["type"] == {"news": 2, "travel": 1}


def test_summarize_empty():
    s = summarize([])
    assert s.total == 0
    assert s.counts_by_status == {}
    assert s.counts_by_tag == {}
    assert s.error_breakdown == {}
    # Timing blocks present but empty.
    assert s.timing["extraction"].count == 0
    assert s.timing["extraction"].mean is None
    assert s.timing["prediction"].count == 0


def _timed(url, status, extraction_seconds=None, prediction_seconds=None):
    return PredictionRecord(
        url=url,
        instruction="i",
        status=status,
        extraction_seconds=extraction_seconds,
        prediction_seconds=prediction_seconds,
    )


def test_summarize_extraction_timing_counts_unique_sites():
    # Site A: two instructions share one live extraction (0.5s); site B: one
    # instruction (1.5s). Extraction must be counted once per site, not per
    # record -> n=2, not 3.
    records = [
        _timed("https://a.com/", STATUS_OK, extraction_seconds=0.5, prediction_seconds=0.1),
        _timed("https://a.com/", STATUS_OK, extraction_seconds=0.5, prediction_seconds=0.2),
        _timed("https://b.com/", STATUS_OK, extraction_seconds=1.5, prediction_seconds=0.3),
    ]
    s = summarize(records)
    ext = s.timing["extraction"]
    assert ext.count == 2
    assert ext.total == 2.0  # 0.5 + 1.5
    assert ext.mean == 1.0
    assert ext.min == 0.5
    assert ext.max == 1.5


def test_summarize_prediction_timing_over_all_predicted_pairs():
    records = [
        _timed("https://a.com/", STATUS_OK, extraction_seconds=0.5, prediction_seconds=0.1),
        _timed("https://a.com/", STATUS_OK, extraction_seconds=0.5, prediction_seconds=0.3),
        _timed("https://b.com/", STATUS_OK, extraction_seconds=1.5, prediction_seconds=0.2),
    ]
    s = summarize(records)
    pred = s.timing["prediction"]
    # All three predictions counted.
    assert pred.count == 3
    assert pred.total == 0.6
    assert pred.mean == 0.2
    assert pred.min == 0.1
    assert pred.max == 0.3


def test_summarize_timing_excludes_cache_and_skipped():
    # Cache hit: extraction_seconds None; empty_candidates: prediction None.
    records = [
        _timed("https://cached.com/", STATUS_OK, extraction_seconds=None, prediction_seconds=0.4),
        PredictionRecord(
            url="https://empty.com/",
            instruction="i",
            status="empty_candidates",
            extraction_seconds=0.7,
            prediction_seconds=None,
        ),
    ]
    s = summarize(records)
    # Only the one live site contributes to extraction; only the one real
    # prediction contributes to prediction.
    assert s.timing["extraction"].count == 1
    assert s.timing["extraction"].total == 0.7
    assert s.timing["prediction"].count == 1
    assert s.timing["prediction"].total == 0.4


def test_result_sink_writes_all_files_and_roundtrips(tmp_path):
    records = [
        _rec(STATUS_OK, lang="english"),
        _rec(STATUS_UNPARSEABLE_OUTPUT, lang="slovak"),
    ]
    sink = ResultSink(output_root=tmp_path, timestamp="20260101_000000")
    assert sink.run_dir == tmp_path / "20260101_000000"
    # run_dir known before writing; not yet created.
    assert not sink.run_dir.exists()

    summary = sink.write(records, config={"model": "random", "max_sites": None})

    run_dir = tmp_path / "20260101_000000"
    assert (run_dir / RESULTS_FILENAME).exists()
    assert (run_dir / SUMMARY_FILENAME).exists()
    assert (run_dir / CONFIG_FILENAME).exists()

    loaded_results = json.loads((run_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert len(loaded_results) == 2
    assert loaded_results[0]["status"] == STATUS_OK
    assert loaded_results[0]["tags"] == {"lang": "english"}

    loaded_summary = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert loaded_summary["total"] == 2
    assert loaded_summary["counts_by_status"][STATUS_OK] == 1

    loaded_config = json.loads((run_dir / CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert loaded_config["model"] == "random"

    # write() returns the computed summary.
    assert summary.total == 2


def test_result_sink_without_config_omits_config_file(tmp_path):
    sink = ResultSink(output_root=tmp_path, timestamp="20260101_000001")
    sink.write([_rec(STATUS_OK)])
    run_dir = tmp_path / "20260101_000001"
    assert (run_dir / RESULTS_FILENAME).exists()
    assert not (run_dir / CONFIG_FILENAME).exists()


def test_result_sink_preserves_unicode(tmp_path):
    # Non-ASCII instruction text must survive the JSON round-trip unescaped.
    rec = PredictionRecord(url="u", instruction="Hľadať mačku 猫", status=STATUS_OK)
    sink = ResultSink(output_root=tmp_path, timestamp="20260101_000002")
    sink.write([rec])
    raw = (tmp_path / "20260101_000002" / RESULTS_FILENAME).read_text(encoding="utf-8")
    assert "Hľadať mačku 猫" in raw
