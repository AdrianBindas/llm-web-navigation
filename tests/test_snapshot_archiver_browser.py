"""Unit tests for snapshot_archiver.browser tab selection (offline).

A real CDP attach is covered by an opt-in test gated behind ``--run-cdp``
(see conftest); the default suite exercises only the pure selection logic
against fake page objects.
"""

import pytest
from snapshot_archiver.browser import TabSelectionError, select_page


class FakePage:
    def __init__(self, url):
        self.url = url  # plain attribute (Playwright exposes `url` as a property)


def _pages(*urls):
    return [FakePage(u) for u in urls]


def test_select_default_returns_last_page():
    pages = _pages("https://a.com/", "https://b.com/")
    assert select_page(pages).url == "https://b.com/"


def test_select_by_index():
    pages = _pages("https://a.com/", "https://b.com/", "https://c.com/")
    assert select_page(pages, 0).url == "https://a.com/"
    assert select_page(pages, "1").url == "https://b.com/"


def test_select_by_negative_index():
    pages = _pages("https://a.com/", "https://b.com/")
    assert select_page(pages, -1).url == "https://b.com/"


def test_select_by_url_substring_case_insensitive():
    pages = _pages("https://www.google.com/search", "https://bing.com/")
    assert select_page(pages, "GOOGLE").url == "https://www.google.com/search"


def test_select_index_out_of_range_raises():
    with pytest.raises(TabSelectionError):
        select_page(_pages("https://a.com/"), 5)


def test_select_substring_no_match_raises():
    with pytest.raises(TabSelectionError):
        select_page(_pages("https://a.com/"), "nope")


def test_select_empty_raises():
    with pytest.raises(TabSelectionError):
        select_page([])


def test_select_supports_callable_url():
    class CallableUrlPage:
        def url(self):
            return "https://callable.com/"

    pages = [CallableUrlPage()]
    assert select_page(pages, "callable") is pages[0]
