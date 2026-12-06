"""HTTP API around one BrowserSession at a time.

Every error response has the body {"ok": false, "error": "<message>"}:
- 200: an action ran but failed on the page.
- 409: no active session, or POST /session while one is active.
- 422: an invalid request body.
- 500: the browser could not be started or failed.
- 502: the start URL of a new session could not be opened.
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from .actions import Action, ActionError, execute, first_line
from .browser_session import BrowserSession

logger = logging.getLogger(__name__)


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str


def create_app(**session_options):
    """Build the app; session_options are passed to every BrowserSession."""
    # Playwright's sync objects must stay on the thread that created them, so
    # every browser call runs on this one thread, which also runs them in order.
    browser_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="browser")
    state = {"session": None}

    async def on_browser(function, *args):
        return await asyncio.get_running_loop().run_in_executor(browser_thread, function, *args)

    async def on_page(error, function, *args, status=500):
        """Run function on the browser thread. A failure other than an
        ActionError becomes an HTTP error with the given message and status."""
        try:
            return await on_browser(function, *args)
        except ActionError:
            raise
        except Exception as exc:
            logger.exception(error)
            raise HTTPException(status, f"{error}: {first_line(exc)}") from exc

    def active_session():
        if state["session"] is None:
            raise HTTPException(409, "no active session; start one with POST /session")
        return state["session"]

    def close_quietly(session):
        try:
            session.__exit__(None, None, None)
        except Exception:
            logger.exception("The browser did not close cleanly.")

    @asynccontextmanager
    async def lifespan(app):
        yield
        if state["session"] is not None:
            await on_browser(close_quietly, state["session"])
        browser_thread.shutdown()

    app = FastAPI(title="Browser", lifespan=lifespan)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return JSONResponse({"ok": False, "error": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse({"ok": False, "error": _describe(exc.errors())}, status_code=422)

    @app.post("/session")
    async def start_session(request: SessionRequest):
        if state["session"] is not None:
            raise HTTPException(409, "a session is already active; end it with POST /terminate_session")
        session = BrowserSession(**session_options)
        await on_page("could not start the browser", session.__enter__)
        try:
            await on_page(f"could not open {request.url}", session.open, request.url, status=502)
        except HTTPException:
            await on_browser(close_quietly, session)
            raise
        state["session"] = session
        return {"ok": True}

    @app.get("/snapshot")
    async def snapshot():
        session = active_session()
        # A headed window can be resized, so the viewport is read with the snapshot.
        dom, viewport = await on_page("snapshot failed", lambda: (session.capture_snapshot(), session.viewport))
        # JSONResponse skips FastAPI's per-value encoding of the large snapshot.
        return JSONResponse({
            "ok": True,
            "snapshot": dom,
            "viewport": viewport,
            "computed_styles": session.computed_style_keys,
        })

    @app.get("/url")
    async def url():
        session = active_session()
        return {"ok": True, "url": await on_page("url failed", lambda: session.page.url)}

    @app.get("/screenshot")
    async def screenshot():
        session = active_session()
        return Response(await on_page("screenshot failed", session.screenshot), media_type="image/png")

    @app.post("/execute")
    async def execute_action(action: Action):
        session = active_session()
        try:
            timings = await on_page(f"{action.action_type} failed", execute, session, action)
        except ActionError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, **timings}

    @app.post("/terminate_session")
    async def terminate_session():
        session = active_session()
        state["session"] = None
        await on_page("the browser did not close cleanly", session.__exit__, None, None, None)
        return {"ok": True}

    return app


def _describe(errors):
    """One readable line from pydantic validation errors."""
    parts = []
    for error in errors:
        location = ".".join(str(part) for part in error["loc"] if part != "body")
        message = error["msg"].removeprefix("Value error, ")
        if error["type"] == "json_invalid":
            parts.append(f"the body is not valid JSON: {error.get('ctx', {}).get('error', message)}")
        elif location:
            parts.append(f"{location}: {message}")
        elif error["type"] == "missing":
            parts.append("the body is missing")
        elif error["type"] == "value_error":
            parts.append(message)
        else:
            parts.append(f"body: {message}")
    return "; ".join(parts)
