import base64
import logging

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright
from playwright_stealth import Stealth

from .constants import (
    CHROME_ARGS,
    COMPUTED_STYLE_KEYS,
    DEFAULT_USER_AGENT,
    VIEWPORT,
)

logger = logging.getLogger(__name__)

# Clipboard helper: a blank tab with one text area, used to put text on the
# browser clipboard and read it back with real Ctrl+C / Ctrl+V.
CLIPBOARD_PAGE = "<textarea id='clipboard'></textarea>"


class BrowserSession:
    """
    Context manager around a Playwright Chrome session. Opens a browser and
    context (optionally stealthed), navigates, and exposes screenshot capture,
    DOM snapshot capture and the element at a viewport point.

    New tabs and popups are ignored, JavaScript dialogs are dismissed and
    downloads are cancelled.
    """

    def __init__(
        self,
        viewport=None,
        user_agent=DEFAULT_USER_AGENT,
        locale="en-US",
        timezone_id="Europe/Bratislava",
        extra_http_headers=None,
        headless=True,
        stealth=True,
        wait_until="load",
        timeout=60000,
        settle_ms=1500,
        network_idle_ms=3000,
        computed_style_keys=None,
    ):
        self.requested_viewport = viewport or dict(VIEWPORT)
        self.user_agent = user_agent
        self.locale = locale
        self.timezone_id = timezone_id
        self.extra_http_headers = extra_http_headers or {"Accept-Language": "en-US,en;q=0.9"}
        self.headless = headless
        self.stealth = stealth
        self.wait_until = wait_until
        self.timeout = timeout
        # Fixed delay after navigation to let JS render/hydrate (ms).
        self.settle_ms = settle_ms
        # Bounded, best-effort wait for the network to go idle (ms); never fatal.
        self.network_idle_ms = network_idle_ms
        self.computed_style_keys = computed_style_keys or list(COMPUTED_STYLE_KEYS)

        self._playwright = None
        self._browser = None
        self._context = None
        self._cdp = None
        self._clipboard_page = None
        self.page = None

    def __enter__(self):
        try:
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(
                headless=self.headless, channel="chrome", args=CHROME_ARGS,
            )
            # A headed page follows its window size, so the user can resize it;
            # the scale factor is fixed by CHROME_ARGS instead.
            size = {"viewport": self.requested_viewport, "device_scale_factor": 1} if self.headless                 else {"no_viewport": True}
            self._context = self._browser.new_context(
                **size,
                user_agent=self.user_agent,
                locale=self.locale,
                timezone_id=self.timezone_id,
                java_script_enabled=True,
                extra_http_headers=self.extra_http_headers,
                accept_downloads=False,
            )
            self.page = self._context.new_page()
            self.page.on("dialog", self._dismiss_dialog)
            if self.stealth:
                Stealth().apply_stealth_sync(self.page)
            self._cdp = self._context.new_cdp_session(self.page)
            if not self.headless:
                self._fit_window()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._browser is not None:
                self._browser.close()
        finally:
            if self._playwright is not None:
                self._playwright.stop()
        return False

    @property
    def viewport(self):
        """The page area in screenshot pixels; a headed page follows its window size."""
        if self.headless or self.page is None:
            return self.requested_viewport
        return self.page.evaluate("({width: Math.round(innerWidth * devicePixelRatio), "
                                  "height: Math.round(innerHeight * devicePixelRatio)})")

    @property
    def zoom(self):
        """
        Screenshot pixels per CSS pixel, the browser zoom (Ctrl +/-) of a headed
        page. The DOM snapshot and the screenshot are in zoomed pixels, while
        the mouse takes CSS pixels.
        """
        if self.headless or self.page is None:
            return 1
        # The device scale factor is fixed to 1 by CHROME_ARGS, so this is the zoom alone.
        return self.page.evaluate("devicePixelRatio")

    def _fit_window(self):
        """Size the window so that its page area is the requested viewport."""
        frame_width, frame_height = self.page.evaluate("[outerWidth - innerWidth, outerHeight - innerHeight]")
        window = self._cdp.send("Browser.getWindowForTarget")["windowId"]
        self._cdp.send("Browser.setWindowBounds", {"windowId": window, "bounds": {"windowState": "normal"}})
        self._cdp.send("Browser.setWindowBounds", {"windowId": window, "bounds": {
            "width": self.requested_viewport["width"] + frame_width,
            "height": self.requested_viewport["height"] + frame_height,
        }})

    @staticmethod
    def _dismiss_dialog(dialog):
        logger.info("Dismissed %s dialog: %s", dialog.type, dialog.message)
        dialog.dismiss()

    def open(self, url):
        """
        Navigate to url. Uses a non-idle wait strategy (default 'load') so pages
        with persistent connections do not hang, then waits for the page to
        settle (see settle).
        """
        self.page.goto(url, wait_until=self.wait_until, timeout=self.timeout)
        self.settle()

    def settle(self):
        """
        Best-effort, bounded wait for the network to go idle (never fatal),
        followed by a fixed delay to let client-side rendering finish.
        """
        if self.network_idle_ms:
            try:
                self.page.wait_for_load_state("networkidle", timeout=self.network_idle_ms)
            except PlaywrightTimeoutError:
                logger.info("Network did not fully idle within %d ms; continuing.",
                            self.network_idle_ms)
        if self.settle_ms:
            self.page.wait_for_timeout(self.settle_ms)

    def can_go_back(self):
        """Whether the history has an earlier page, other than the blank page a new tab starts on."""
        history = self._cdp.send("Page.getNavigationHistory")
        earlier = history["entries"][:history["currentIndex"]]
        return any(entry["url"] != "about:blank" for entry in earlier)

    def screenshot(self):
        """
        The viewport as PNG bytes. Playwright's page.screenshot crops a zoomed
        page to its size in CSS pixels, so the page is captured directly.
        """
        return base64.b64decode(self._cdp.send("Page.captureScreenshot")["data"])

    def capture_snapshot(self):
        return self._cdp.send(
            "DOMSnapshot.captureSnapshot",
            {"computedStyles": self.computed_style_keys},
        )

    def call_at(self, x, y, function, arg=None):
        """
        Call a JavaScript function on the element at point (x, y) in CSS pixels,
        the element a click there would hit (also inside iframes). The function gets
        the element as `this` and arg as its argument; its result is returned.
        """
        node = self._cdp.send("DOM.getNodeForLocation", {
            "x": round(x), "y": round(y), "ignorePointerEventsNone": True,
        })
        element = self._cdp.send("DOM.resolveNode", {"backendNodeId": node["backendNodeId"]})
        result = self._cdp.send("Runtime.callFunctionOn", {
            "objectId": element["object"]["objectId"],
            "functionDeclaration": function,
            "arguments": [{"value": arg}],
            "returnByValue": True,
        })
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"].get("exception", {}).get("description")
                               or result["exceptionDetails"]["text"])
        return result["result"].get("value")

    def write_clipboard(self, text):
        page = self._clipboard()
        page.fill("#clipboard", text)
        page.keyboard.press("ControlOrMeta+A")
        page.keyboard.press("ControlOrMeta+C")
        self.page.bring_to_front()

    def read_clipboard(self):
        page = self._clipboard()
        page.fill("#clipboard", "")
        page.keyboard.press("ControlOrMeta+V")
        text = page.input_value("#clipboard")
        self.page.bring_to_front()
        return text

    def _clipboard(self):
        if self._clipboard_page is None:
            self._clipboard_page = self._context.new_page()
            self._clipboard_page.set_content(CLIPBOARD_PAGE)
        return self._clipboard_page
