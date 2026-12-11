"""Actions the agent performs on a page, and how each one is carried out.

Points `[x, y]` and motions `[dx, dy]` are in viewport pixels, the pixels of the
screenshot; positive motion is right / down.
"""

import logging
import math
import time
from typing import Literal

from playwright.sync_api import Error as PlaywrightError
from pydantic import BaseModel, ConfigDict, model_validator

logger = logging.getLogger(__name__)

ActionType = Literal[
    "click", "double_click", "right_click", "hover", "type", "select", "copy", "paste",
    "drag", "scroll", "press_key", "navigate_to", "back", "finish",
]
POINT_REQUIRED = ("click", "double_click", "right_click", "hover", "type", "select", "copy", "paste", "drag")
POINT_OPTIONAL = ("scroll", "press_key")
# The argument each action requires; no action takes any other argument.
ARGUMENTS = {
    "type": "text", "select": "text", "copy": "text", "paste": "text",
    "drag": "motion", "scroll": "motion", "press_key": "key", "navigate_to": "target_url",
}
# type may be empty, which clears the field.
NON_EMPTY = ("select", "copy", "paste", "press_key", "navigate_to")
DRAG_STEPS = 10


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: ActionType
    point: tuple[float, float] | None = None
    text: str | None = None
    key: str | None = None
    target_url: str | None = None
    motion: tuple[float, float] | None = None

    @model_validator(mode="after")
    def check_arguments(self):
        name = self.action_type
        problems = []
        if self.point is None and name in POINT_REQUIRED:
            problems.append(f"{name} requires a point")
        if self.point is not None and name not in POINT_REQUIRED + POINT_OPTIONAL:
            problems.append(f"{name} takes no point")
        required = ARGUMENTS.get(name)
        for field in ("text", "key", "target_url", "motion"):
            value = getattr(self, field)
            if field == required and value is None:
                problems.append(f"{name} requires {field}")
            elif field == required and name in NON_EMPTY and not value:
                problems.append(f"{name} requires a non-empty {field}")
            elif field != required and value is not None:
                problems.append(f"{name} takes no {field}")
        for field in ("point", "motion"):
            value = getattr(self, field)
            if value is not None and not all(math.isfinite(v) for v in value):
                problems.append(f"{field} must be finite numbers")
        if problems:
            raise ValueError("; ".join(problems))
        return self


class ActionError(Exception):
    """An action that could not be carried out on the page; the message says why."""


# Functions run on the element at the point (see BrowserSession.call_at). They
# return an error message, or null when the element is usable.
EDITABLE_CHECK = """function() {
    const node = this.nodeType === 1 ? this : this.parentElement;
    const label = node && node.closest('label');
    const el = label && label.control ? label.control : node;
    const tag = el ? el.tagName.toLowerCase() : 'nothing';
    const textInput = el instanceof HTMLTextAreaElement || (el instanceof HTMLInputElement &&
        !['button', 'checkbox', 'color', 'file', 'hidden', 'image', 'radio', 'range', 'reset', 'submit'].includes(el.type));
    if (!textInput && !(el && el.isContentEditable)) return `the element at the point is <${tag}>, not a text field`;
    if (el.disabled) return `the <${tag}> at the point is disabled`;
    if (el.readOnly) return `the <${tag}> at the point is read-only`;
    return null;
}"""

SELECT_OPTION = """function(text) {
    const node = this.nodeType === 1 ? this : this.parentElement;
    const select = node && node.closest('select');
    if (!select) return `the element at the point is <${node ? node.tagName.toLowerCase() : 'nothing'}>, not a <select>`;
    if (select.disabled) return 'the <select> at the point is disabled';
    const normalize = s => s.replace(/\\s+/g, ' ').trim();
    const options = Array.from(select.options);
    const option = options.find(o => normalize(o.text) === normalize(text));
    if (!option) {
        const names = options.slice(0, 20).map(o => JSON.stringify(normalize(o.text)));
        if (options.length > 20) names.push(`... (${options.length} options)`);
        return `the <select> has no option ${JSON.stringify(text)}; options: ${names.join(', ') || 'none'}`;
    }
    if (option.disabled) return `the option ${JSON.stringify(text)} is disabled`;
    option.selected = true;
    select.dispatchEvent(new Event('input', {bubbles: true}));
    select.dispatchEvent(new Event('change', {bubbles: true}));
    return null;
}"""

# Selects the text inside the element at the point, or inside the nearest
# ancestor that contains it.
SELECT_TEXT = """function(text) {
    const node = this.nodeType === 1 ? this : this.parentElement;
    if (node instanceof HTMLInputElement || node instanceof HTMLTextAreaElement) {
        const start = node.value.indexOf(text);
        if (start < 0) return `the <${node.tagName.toLowerCase()}> at the point does not contain the text`;
        node.focus();
        node.setSelectionRange(start, start + text.length);
        return null;
    }
    let scope = node;
    while (scope && !scope.textContent.includes(text)) scope = scope.parentElement;
    if (!scope) return `the element at the point (<${node ? node.tagName.toLowerCase() : 'nothing'}>) does not contain the text`;
    const doc = scope.ownerDocument;
    const walker = doc.createTreeWalker(scope, NodeFilter.SHOW_TEXT);
    const start = scope.textContent.indexOf(text), end = start + text.length;
    const range = doc.createRange();
    let offset = 0;
    while (walker.nextNode()) {
        const length = walker.currentNode.data.length;
        if (start >= offset && start <= offset + length) range.setStart(walker.currentNode, start - offset);
        if (end >= offset && end <= offset + length) { range.setEnd(walker.currentNode, end - offset); break; }
        offset += length;
    }
    doc.defaultView.focus();
    const selection = doc.defaultView.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    return null;
}"""


def execute(session, action):
    """
    Carry out action in session; return the seconds the action took and the
    seconds spent waiting for the page to settle after it. Raises ActionError
    when it fails.
    """
    if session.page.is_closed():
        raise ActionError(f"{action.action_type} failed: the session page was closed; terminate the session")
    if action.action_type == "finish":
        return {"action_s": 0.0, "settle_s": 0.0}
    try:
        start = time.perf_counter()
        _perform(session, action)
        performed = time.perf_counter()
        session.settle()
    except (ActionError, PlaywrightError) as exc:
        logger.info("%s failed", action.action_type, exc_info=True)
        raise ActionError(f"{action.action_type} failed: {first_line(exc)}") from exc
    return {"action_s": performed - start, "settle_s": time.perf_counter() - performed}


def first_line(exc):
    # Playwright appends a multi-line call log to its messages.
    return (str(exc).strip() or type(exc).__name__).splitlines()[0]


def _perform(session, action):
    page, mouse, keyboard = session.page, session.page.mouse, session.page.keyboard
    match action.action_type:
        case "click":
            mouse.click(*_check_point(session, *action.point))
        case "double_click":
            mouse.dblclick(*_check_point(session, *action.point))
        case "right_click":
            mouse.click(*_check_point(session, *action.point), button="right")
        case "hover":
            mouse.move(*_check_point(session, *action.point))
        case "type":
            mouse.click(*_on_element(session, action, EDITABLE_CHECK))
            keyboard.press("ControlOrMeta+A")
            if action.text:
                keyboard.type(action.text)
            else:
                keyboard.press("Delete")
        case "select":
            _on_element(session, action, SELECT_OPTION, action.text)
        case "copy":
            _on_element(session, action, SELECT_TEXT, action.text)
            keyboard.press("ControlOrMeta+C")
            copied = session.read_clipboard()
            if copied != action.text:
                raise ActionError(f"the clipboard holds {copied!r} instead of the text "
                                  "(the page may block copying)")
        case "paste":
            point = _on_element(session, action, EDITABLE_CHECK)
            session.write_clipboard(action.text)
            mouse.click(*point)
            keyboard.press("ControlOrMeta+V")
        case "drag":
            (x, y), (dx, dy) = action.point, action.motion
            start = _check_point(session, x, y)
            end = _check_point(session, x + dx, y + dy, "drag end")
            mouse.move(*start)
            mouse.down()
            mouse.move(*end, steps=DRAG_STEPS)
            mouse.up()
        case "scroll":
            if action.point is None:
                mouse.move(*_check_point(session, session.viewport["width"] / 2, session.viewport["height"] / 2))
            else:
                mouse.move(*_check_point(session, *action.point))
            mouse.wheel(*(delta / session.zoom for delta in action.motion))
        case "press_key":
            if action.point is not None:
                mouse.click(*_check_point(session, *action.point))
            keyboard.press(action.key)
        case "navigate_to":
            page.goto(action.target_url, wait_until=session.wait_until, timeout=session.timeout)
        case "back":
            if not session.can_go_back():
                raise ActionError("there is no previous page in the history")
            page.go_back(wait_until=session.wait_until, timeout=session.timeout)


def _check_point(session, x, y, what="point"):
    """The point, given in screenshot pixels, in the CSS pixels the mouse takes."""
    width, height = session.viewport["width"], session.viewport["height"]
    if not (0 <= x < width and 0 <= y < height):
        raise ActionError(f"{what} ({x:g}, {y:g}) is outside the viewport ({width}x{height})")
    zoom = session.zoom
    return x / zoom, y / zoom


def _on_element(session, action, function, arg=None):
    """Run function on the element at the action's point; its message becomes an ActionError."""
    point = _check_point(session, *action.point)
    try:
        problem = session.call_at(*point, function, arg)
    except Exception as exc:
        raise ActionError("cannot reach the element at ({:g}, {:g}): {}".format(*action.point, first_line(exc))) from exc
    if problem:
        raise ActionError(problem)
    return point
