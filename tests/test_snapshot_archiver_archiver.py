"""Offline tests for SnapshotArchiver: full write path with a fake browser."""

import json

from snapshot_archiver.archiver import SnapshotArchiver
from snapshot_archiver.index import SnapshotIndex


class FakeBrowser:
    """Stand-in for AttachedBrowser: returns canned artifacts, no Playwright."""

    def __init__(self, endpoint, tab, *, url, title="Fake Title"):
        self.endpoint = endpoint
        self.tab = tab
        self._url = url
        self._title = title
        self.full_page_requested = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def html(self):
        return "<html><body><h1>hello</h1></body></html>"

    def screenshot(self, full_page=False):
        self.full_page_requested = full_page
        return b"\x89PNG\r\n\x1a\nFAKE"

    def capture_dom_snapshot(self):
        return {"strings": ["html", "body"], "documents": [{"nodes": {}}]}

    def page_metadata(self, when=None):
        return {
            "url": self._url,
            "title": self._title,
            "viewport": {"width": 1280, "height": 800},
            "user_agent": "FakeUA/1.0",
            "timestamp": (when.isoformat(timespec="seconds") if when else "t"),
        }


def _archiver(tmp_path, url, **browser_kw):
    def factory(endpoint, tab):
        return FakeBrowser(endpoint, tab, url=url, **browser_kw)

    return SnapshotArchiver(
        index_path=tmp_path / "snapshots.json",
        snapshots_dir=tmp_path / "snapshots",
        browser_factory=factory,
    )


def test_capture_writes_four_artifacts(tmp_path):
    archiver = _archiver(tmp_path, "https://www.google.com/search?q=cats")
    result = archiver.capture()

    d = result.artifact_dir
    assert (d / "screenshot.png").read_bytes().startswith(b"\x89PNG")
    assert "hello" in (d / "page.html").read_text(encoding="utf-8")

    dom = json.loads((d / "dom_snapshot.json").read_text(encoding="utf-8"))
    assert dom["strings"] == ["html", "body"]

    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    assert meta["url"] == "https://www.google.com/search?q=cats"
    assert meta["title"] == "Fake Title"


def test_capture_appends_grouped_index_record(tmp_path):
    archiver = _archiver(tmp_path, "https://www.google.com/search?q=cats")
    result = archiver.capture()

    idx = SnapshotIndex.load(tmp_path / "snapshots.json")
    assert idx.total_records() == 1
    rec = idx.records_for("google.com")[0]
    assert rec["path"] == "/search"
    assert rec["url"] == "https://www.google.com/search?q=cats"
    # artifact_dir is stored relative with forward slashes.
    assert rec["artifact_dir"].startswith("snapshots/google.com/") or (
        "snapshots/google.com/" in rec["artifact_dir"]
    )
    assert result.record.title == "Fake Title"


def test_two_captures_same_domain_grouped(tmp_path):
    def factory_for(url):
        def factory(endpoint, tab):
            return FakeBrowser(endpoint, tab, url=url)
        return factory

    archiver = SnapshotArchiver(
        index_path=tmp_path / "snapshots.json",
        snapshots_dir=tmp_path / "snapshots",
        browser_factory=factory_for("https://www.google.com/"),
    )
    archiver.capture()
    archiver._browser_factory = factory_for("https://www.google.com/search")
    archiver.capture()

    idx = SnapshotIndex.load(tmp_path / "snapshots.json")
    assert set(idx.domains()) == {"google.com"}
    assert len(idx.records_for("google.com")) == 2


def test_full_page_flag_forwarded(tmp_path):
    captured = {}

    def factory(endpoint, tab):
        b = FakeBrowser(endpoint, tab, url="https://e.com/")
        captured["browser"] = b
        return b

    archiver = SnapshotArchiver(
        index_path=tmp_path / "snapshots.json",
        snapshots_dir=tmp_path / "snapshots",
        browser_factory=factory,
    )
    archiver.capture(full_page=True)
    assert captured["browser"].full_page_requested is True
