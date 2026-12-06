"""HTTP client for the browser server (docs/browser.md)."""

import requests


class BrowserError(RuntimeError):
    """The browser server refused a request or failed; the message says why."""


class BrowserClient:
    def __init__(self, server_url, timeout=120):
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method, path, **kwargs):
        response = requests.request(method, self.server_url + path, timeout=self.timeout, **kwargs)
        if not response.ok:
            try:
                error = response.json()["error"]
            except (ValueError, KeyError):
                error = response.text
            raise BrowserError(f"{method} {path} failed ({response.status_code}): {error}")
        return response

    def start(self, url):
        self._request("POST", "/session", json={"url": url})

    def snapshot(self):
        """The DOM snapshot with the viewport and computed style keys it was captured with."""
        return self._request("GET", "/snapshot").json()

    def screenshot(self):
        """The viewport as PNG bytes."""
        return self._request("GET", "/screenshot").content

    def execute(self, action):
        """
        Run an action (a dict in the browser's action schema). Return the
        response: ok, and error or the seconds of the action and of the wait
        for the page to settle (action_s, settle_s).
        """
        return self._request("POST", "/execute", json=action).json()

    def terminate(self):
        self._request("POST", "/terminate_session")
