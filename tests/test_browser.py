"""Tests of the browser HTTP API on local pages (tests/browser_pages).

Every element on page.html reports what happened to it in the URL hash. Tests
that open a page need Chrome and are skipped when it cannot be started.
"""

import functools
import socket
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

from browser.server import create_app

PAGES = Path(__file__).parent / "browser_pages"
# Centers of the elements on page.html.
CLICK, DOUBLE, RIGHT, HOVER, NAME, COLOR, QUOTE, DRAG, CONFIRM = (
    [110, top + 15] for top in range(10, 331, 40)
)


def closed_port_url():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}/"


CLOSED = closed_port_url()


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=PAGES))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture(scope="module")
def client():
    # Short waits: the local pages load nothing after their first load.
    with TestClient(create_app(settle_ms=300, network_idle_ms=0)) as client:
        yield client


def start(client, url):
    response = client.post("/session", json={"url": url})
    if response.status_code == 500 and "could not start the browser" in response.json()["error"]:
        pytest.skip(response.json()["error"])
    return response


@pytest.fixture
def page(client, site):
    response = start(client, f"{site}/page.html")
    assert response.json() == {"ok": True}
    yield client
    client.post("/terminate_session")


def execute(client, **action):
    response = client.post("/execute", json=action)
    assert response.status_code == 200, response.text
    return response.json()


def succeeded(result):
    return result["ok"] is True and result["action_s"] >= 0 and result["settle_s"] >= 0


def hash_of(client):
    return unquote(client.get("/url").json()["url"].partition("#")[2])


@pytest.mark.parametrize(("action", "error"), [
    ({"action_type": "click"}, "click requires a point"),
    ({"action_type": "back", "point": [1, 2]}, "back takes no point"),
    ({"action_type": "type", "point": [1, 2]}, "type requires text"),
    ({"action_type": "drag", "point": [1, 2]}, "drag requires motion"),
    ({"action_type": "press_key", "key": ""}, "press_key requires a non-empty key"),
    ({"action_type": "hover", "point": [1, 2], "text": "x"}, "hover takes no text"),
    ({"action_type": "fly"}, "action_type: Input should be"),
    ({"action_type": "click", "point": [1, 2], "button": "left"}, "button: Extra inputs are not permitted"),
    ({"action_type": "click", "point": [1]}, "point.1: Field required"),
])
def test_invalid_action_is_rejected(client, action, error):
    response = client.post("/execute", json=action)
    assert response.status_code == 422
    assert response.json()["ok"] is False
    assert error in response.json()["error"]


@pytest.mark.parametrize(("body", "error"), [
    ("not json", "the body is not valid JSON: "),
    ("", "the body is missing"),
    ("[1]", "body: Input should be a valid dictionary"),
])
def test_malformed_body_is_rejected(client, body, error):
    response = client.post("/execute", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"].startswith(error)


def test_endpoints_need_a_session(client):
    for method, path in [("get", "/url"), ("get", "/snapshot"), ("get", "/screenshot"),
                         ("post", "/terminate_session")]:
        response = getattr(client, method)(path)
        assert response.status_code == 409
        assert response.json() == {"ok": False, "error": "no active session; start one with POST /session"}
    response = client.post("/execute", json={"action_type": "finish"})
    assert response.status_code == 409


def test_unknown_path_has_error_body(client):
    response = client.get("/missing")
    assert response.status_code == 404
    assert response.json() == {"ok": False, "error": "Not Found"}


def test_session_lifecycle(page, site):
    assert page.get("/url").json() == {"ok": True, "url": f"{site}/page.html"}

    busy = page.post("/session", json={"url": f"{site}/page2.html"})
    assert busy.status_code == 409
    assert "already active" in busy.json()["error"]

    screenshot = page.get("/screenshot")
    assert screenshot.headers["content-type"] == "image/png"
    assert screenshot.content.startswith(b"\x89PNG")

    snapshot = page.get("/snapshot").json()
    assert snapshot["viewport"] == {"width": 1280, "height": 800}
    assert snapshot["computed_styles"] == ["display", "visibility", "opacity", "cursor", "background-image"]
    assert "documents" in snapshot["snapshot"] and "strings" in snapshot["snapshot"]

    assert page.post("/terminate_session").json() == {"ok": True}
    assert page.get("/url").status_code == 409


def test_unreachable_start_url_leaves_no_session(client):
    response = start(client, CLOSED)
    assert response.status_code == 502
    assert f"could not open {CLOSED}" in response.json()["error"]
    assert "ERR_CONNECTION_REFUSED" in response.json()["error"]
    assert client.get("/url").status_code == 409


@pytest.mark.parametrize(("action", "expected"), [
    ({"action_type": "click", "point": CLICK}, "clicked"),
    ({"action_type": "double_click", "point": DOUBLE}, "double"),
    ({"action_type": "right_click", "point": RIGHT}, "right"),
    ({"action_type": "hover", "point": HOVER}, "hovered"),
    ({"action_type": "type", "point": NAME, "text": "new value"}, "typed-new value"),
    ({"action_type": "paste", "point": NAME, "text": "pasted"}, "typed-oldpasted"),
    ({"action_type": "press_key", "point": NAME, "key": "Enter"}, "key-Enter"),
    ({"action_type": "select", "point": COLOR, "text": "Green"}, "selected-Green"),
    ({"action_type": "copy", "point": QUOTE, "text": "this text"}, "copied-this text"),
    ({"action_type": "drag", "point": DRAG, "motion": [50, 0]}, "dragged-50"),
    ({"action_type": "scroll", "motion": [0, 300]}, "scrolled-300"),
    ({"action_type": "click", "point": CONFIRM}, "confirm-false"),
])
def test_action(page, action, expected):
    assert succeeded(execute(page, **action))
    assert hash_of(page) == expected


def test_finish_changes_nothing(page, site):
    assert succeeded(execute(page, action_type="finish"))
    assert page.get("/url").json()["url"] == f"{site}/page.html"


def test_navigate_to_and_back(page, site):
    assert succeeded(execute(page, action_type="navigate_to", target_url=f"{site}/page2.html"))
    assert page.get("/url").json()["url"] == f"{site}/page2.html"
    assert succeeded(execute(page, action_type="back"))
    assert page.get("/url").json()["url"] == f"{site}/page.html"


@pytest.mark.parametrize(("action", "error"), [
    ({"action_type": "click", "point": [1280, 10]}, "click failed: point (1280, 10) is outside the viewport (1280x800)"),
    ({"action_type": "drag", "point": DRAG, "motion": [0, -500]}, "drag end (110, -195) is outside the viewport"),
    ({"action_type": "select", "point": CLICK, "text": "Red"}, "the element at the point is <button>, not a <select>"),
    ({"action_type": "select", "point": COLOR, "text": "Blue"}, 'the <select> has no option "Blue"; options: "Red", "Green"'),
    ({"action_type": "type", "point": CLICK, "text": "x"}, "the element at the point is <button>, not a text field"),
    ({"action_type": "paste", "point": HOVER, "text": "x"}, "the element at the point is <div>, not a text field"),
    ({"action_type": "copy", "point": QUOTE, "text": "missing"}, "does not contain the text"),
    ({"action_type": "press_key", "key": "NotAKey"}, 'press_key failed: Keyboard.press: Unknown key: "NotAKey"'),
    ({"action_type": "navigate_to", "target_url": CLOSED}, "navigate_to failed: Page.goto: net::ERR_CONNECTION_REFUSED"),
    ({"action_type": "back"}, "back failed: there is no previous page in the history"),
])
def test_action_error_is_reported(page, action, error):
    result = execute(page, **action)
    assert result["ok"] is False
    assert error in result["error"]
