"""Unit tests for snapshot_archiver.index (pure I/O, tmp_path only)."""

import json

from snapshot_archiver.index import (
    SnapshotIndex,
    SnapshotRecord,
    relative_to_project,
)


def _rec(url, artifact_dir, **kw):
    return SnapshotRecord(
        url=url,
        path=kw.get("path", "/"),
        timestamp=kw.get("timestamp", "2026-10-27T17:02:15"),
        artifact_dir=artifact_dir,
        title=kw.get("title", ""),
        viewport=kw.get("viewport", {"width": 1280, "height": 800}),
        user_agent=kw.get("user_agent", "UA"),
    )


def test_load_missing_returns_empty(tmp_path):
    idx = SnapshotIndex.load(tmp_path / "snapshots.json")
    assert idx.as_dict() == {}
    assert idx.total_records() == 0


def test_add_groups_same_domain(tmp_path):
    idx = SnapshotIndex(path=tmp_path / "snapshots.json")
    idx.add_record(_rec("https://www.google.com/", "data/snapshots/google.com/root_1"))
    idx.add_record(
        _rec("https://google.com/search?q=cats", "data/snapshots/google.com/search_2",
             path="/search")
    )
    grouped = idx.list_by_domain()
    assert set(grouped) == {"google.com"}
    assert len(grouped["google.com"]) == 2


def test_separate_domains_stay_separate(tmp_path):
    idx = SnapshotIndex(path=tmp_path / "snapshots.json")
    idx.add_record(_rec("https://www.google.com/", "d/google"))
    idx.add_record(_rec("https://www.bing.com/", "d/bing"))
    assert idx.domains() == ["bing.com", "google.com"]
    assert idx.total_records() == 2


def test_save_and_reload_roundtrip(tmp_path):
    path = tmp_path / "snapshots.json"
    idx = SnapshotIndex(path=path)
    idx.add_record(
        _rec("https://www.google.com/search", "d/g", path="/search", title="Search")
    )
    written = idx.save()
    assert written == path
    assert path.exists()

    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert "google.com" in on_disk
    assert on_disk["google.com"][0]["title"] == "Search"
    assert on_disk["google.com"][0]["path"] == "/search"

    reloaded = SnapshotIndex.load(path)
    assert reloaded.total_records() == 1
    assert reloaded.records_for("google.com")[0]["url"] == (
        "https://www.google.com/search"
    )


def test_save_is_atomic_no_tmp_left(tmp_path):
    path = tmp_path / "snapshots.json"
    idx = SnapshotIndex(path=path)
    idx.add_record(_rec("https://www.google.com/", "d/g"))
    idx.save()
    # The temp file must not survive a successful write.
    assert not (tmp_path / "snapshots.json.tmp").exists()
    # Result must be valid JSON.
    json.loads(path.read_text(encoding="utf-8"))


def test_load_malformed_treated_as_empty(tmp_path):
    path = tmp_path / "snapshots.json"
    path.write_text("not json {", encoding="utf-8")
    idx = SnapshotIndex.load(path)
    assert idx.as_dict() == {}


def test_record_roundtrip_dict():
    rec = _rec("https://www.google.com/", "d/g", title="Home")
    again = SnapshotRecord.from_dict(rec.to_dict())
    assert again == rec


def test_relative_to_project_posix():
    from snapshot_archiver.constants import PROJECT_ROOT

    rel = relative_to_project(PROJECT_ROOT / "data" / "snapshots" / "x")
    assert rel == "data/snapshots/x"
