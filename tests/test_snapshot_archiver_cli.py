"""Tests for the snapshot_archiver_demo CLI (offline)."""

import importlib

import pytest
from snapshot_archiver.index import SnapshotIndex, SnapshotRecord

cli = importlib.import_module("snapshot_archiver_demo")


def test_parser_defaults():
    args = cli.build_parser().parse_args([])
    assert args.cdp_endpoint.startswith("http://")
    assert args.tab is None
    assert args.full_page is False
    assert args.list_index is False


def test_parser_flags():
    args = cli.build_parser().parse_args(
        ["--tab", "google", "--full-page", "--cdp-endpoint", "http://localhost:9333"]
    )
    assert args.tab == "google"
    assert args.full_page is True
    assert args.cdp_endpoint == "http://localhost:9333"


def test_list_prints_grouped(tmp_path, capsys):
    index_path = tmp_path / "snapshots.json"
    idx = SnapshotIndex(path=index_path)
    idx.add_record(
        SnapshotRecord(
            url="https://www.google.com/search",
            path="/search",
            timestamp="2026-10-27T17:02:15",
            artifact_dir="data/snapshots/google.com/search_x",
            title="Search",
        )
    )
    idx.save()

    rc = cli.main(["--list", "--index-path", str(index_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "google.com" in out
    assert "/search" in out


def test_list_empty(tmp_path, capsys):
    rc = cli.main(["--list", "--index-path", str(tmp_path / "none.json")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "empty" in out.lower()


def test_capture_path_invokes_archiver(tmp_path, capsys, monkeypatch):
    calls = {}

    class FakeResult:
        def __init__(self):
            self.record = SnapshotRecord(
                url="https://www.example.com/",
                path="/",
                timestamp="t",
                artifact_dir="data/snapshots/example.com/root_x",
                title="Example",
            )
            self.artifact_dir = "data/snapshots/example.com/root_x"
            self.index_path = tmp_path / "snapshots.json"

    class FakeArchiver:
        def __init__(self, **kw):
            calls["init"] = kw

        def capture(self, tab=None, full_page=False):
            calls["capture"] = {"tab": tab, "full_page": full_page}
            return FakeResult()

    monkeypatch.setattr(cli, "SnapshotArchiver", FakeArchiver)

    rc = cli.main(["--tab", "1", "--full-page", "--index-path", str(tmp_path / "s.json")])
    out = capsys.readouterr().out
    assert rc == 0
    assert calls["capture"] == {"tab": "1", "full_page": True}
    assert "Captured: https://www.example.com/" in out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
