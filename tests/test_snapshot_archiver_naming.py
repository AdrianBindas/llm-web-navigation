"""Unit tests for snapshot_archiver.naming (pure, browser-free)."""

from datetime import UTC, datetime

import pytest
from snapshot_archiver.naming import (
    domain_of,
    path_of,
    slugify_path,
    snapshot_id,
    timestamp_token,
)


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.google.com/search?q=cats", "google.com"),
        ("https://google.com/", "google.com"),
        ("http://WWW.Google.COM/AI", "google.com"),
        ("https://mail.google.com/mail/u/0", "mail.google.com"),
        ("https://example.com:8443/path", "example.com"),
        ("not-a-url", "unknown"),
        ("", "unknown"),
    ],
)
def test_domain_of(url, expected):
    assert domain_of(url) == expected


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.google.com/", "root"),
        ("https://www.google.com", "root"),
        ("https://www.google.com/search", "search"),
        ("https://www.google.com/a/b/c", "a-b-c"),
    ],
)
def test_slugify_path_basic(url, expected):
    assert slugify_path(url) == expected


def test_slugify_path_includes_query_and_is_safe():
    slug = slugify_path("https://www.google.com/search?q=cats&hl=en")
    # No path separators or unsafe characters survive.
    assert "/" not in slug
    assert "?" not in slug
    assert "&" not in slug
    assert "=" not in slug
    assert slug.startswith("search")
    assert "cats" in slug


def test_slugify_path_is_truncated():
    long_url = "https://e.com/" + "x" * 200
    assert len(slugify_path(long_url)) <= 60


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.google.com/", "/"),
        ("https://www.google.com", "/"),
        ("https://www.google.com/search?q=cats", "/search"),
    ],
)
def test_path_of(url, expected):
    assert path_of(url) == expected


def test_timestamp_token_format():
    token = timestamp_token(datetime(2026, 10, 27, 17, 2, 15, tzinfo=UTC))
    assert token == "20261027-170215"


def test_snapshot_id_combines_slug_and_timestamp():
    when = datetime(2026, 10, 27, 17, 2, 15, tzinfo=UTC)
    sid = snapshot_id("https://www.google.com/search?q=cats", when)
    assert sid.endswith("_20261027-170215")
    assert sid.startswith("search")
