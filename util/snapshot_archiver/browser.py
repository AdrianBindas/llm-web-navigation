"""Attach to an already-running Chrome over the DevTools Protocol and read the
current page, without disturbing the user's browser.

Launch Chrome first with remote debugging enabled, e.g.::

    chrome.exe --remote-debugging-port=9222

Then :class:`AttachedBrowser` connects over CDP, selects a tab, and exposes the
raw artifacts the archiver needs. Exiting the context manager disconnects the
Playwright client only -- it never closes the user's Chrome or any tab.

The tab-selection logic (:func:`select_page`) is a pure function over a list of
"page-like" objects so it can be unit-tested without a real browser.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Self

from .constants import (
    COMPUTED_STYLE_KEYS,
    DEFAULT_CDP_ENDPOINT,
    DEFAULT_VIEWPORT,
)

logger = logging.getLogger(__name__)


class TabSelectionError(RuntimeError):
    """Raised when no tab matches the requested selector."""


def _page_url(page) -> str:
    """Best-effort page URL (``page.url`` may be a property or a method)."""
    url = getattr(page, "url", "")
    return url() if callable(url) else (url or "")


def select_page(pages, tab=None):
    """Return the chosen page from ``pages`` given a ``tab`` selector.

    ``tab`` may be:
      * ``None`` -> the last page (the most recently opened/focused tab);
      * an ``int`` (or digit string) -> zero-based index into ``pages``;
      * any other string -> the first page whose URL contains it (case-insensitive).

    Raises :class:`TabSelectionError` if ``pages`` is empty or nothing matches.
    """
    pages = list(pages)
    if not pages:
        raise TabSelectionError("No open tabs found in the attached browser.")

    if tab is None:
        return pages[-1]

    # Integer index (accept actual ints and digit strings like "0").
    if isinstance(tab, int) or (isinstance(tab, str) and tab.lstrip("-").isdigit()):
        index = int(tab)
        try:
            return pages[index]
        except IndexError as exc:
            raise TabSelectionError(
                f"Tab index {index} out of range (0..{len(pages) - 1})."
            ) from exc

    needle = str(tab).lower()
    for page in pages:
        if needle in _page_url(page).lower():
            return page
    raise TabSelectionError(f"No open tab's URL contains {tab!r}.")


class AttachedBrowser:
    """Context manager that attaches to a running Chrome over CDP."""

    def __init__(
        self,
        endpoint: str = DEFAULT_CDP_ENDPOINT,
        tab=None,
        computed_style_keys=None,
    ):
        self.endpoint = endpoint
        self.tab = tab
        self.computed_style_keys = computed_style_keys or list(COMPUTED_STYLE_KEYS)

        self._playwright = None
        self._browser = None
        self.page = None

    # --- lifecycle --------------------------------------------------------

    def __enter__(self) -> Self:
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.connect_over_cdp(self.endpoint)
        self.page = select_page(self._all_pages(), self.tab)
        logger.info("Attached to tab: %s", _page_url(self.page))
        return self

    def __exit__(self, exc_type, exc, tb):
        # Disconnect only. Never close the user's Chrome or their tabs.
        try:
            if self._browser is not None:
                self._browser.close()
        finally:
            if self._playwright is not None:
                self._playwright.stop()
        return False

    def _all_pages(self):
        """Flatten pages across every context of the attached browser."""
        pages = []
        for context in self._browser.contexts:
            pages.extend(context.pages)
        return pages

    # --- capture ----------------------------------------------------------

    def html(self) -> str:
        """Return the live, fully-rendered HTML of the current page."""
        return self.page.content()

    def screenshot(self, full_page: bool = False) -> bytes:
        """Return a PNG screenshot of the current page as bytes."""
        return self.page.screenshot(full_page=full_page)

    def capture_dom_snapshot(self) -> dict:
        """Return the CDP ``DOMSnapshot.captureSnapshot`` dict for the page.

        Shape matches what ``page_extractor.SnapshotParser`` consumes, so an
        archived snapshot can be replayed through the existing pipeline.
        """
        client = self.page.context.new_cdp_session(self.page)
        return client.send(
            "DOMSnapshot.captureSnapshot",
            {"computedStyles": self.computed_style_keys},
        )

    def page_metadata(self, when: datetime | None = None) -> dict:
        """Return descriptive metadata about the current page.

        Includes the final (post-redirect) URL, title, viewport, user-agent and
        an ISO-8601 capture timestamp.
        """
        when = when or datetime.now().astimezone()
        viewport = self.page.viewport_size or dict(DEFAULT_VIEWPORT)
        try:
            user_agent = self.page.evaluate("() => navigator.userAgent")
        except Exception:  # noqa: BLE001 - metadata is best-effort.
            user_agent = ""
        return {
            "url": _page_url(self.page),
            "title": self.page.title(),
            "viewport": dict(viewport),
            "user_agent": user_agent,
            "timestamp": when.isoformat(timespec="seconds"),
        }
