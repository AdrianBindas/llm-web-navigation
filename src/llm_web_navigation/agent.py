"""One turn: observe the page, ask the model, carry out its reply."""

import io
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PIL import Image
from pydantic import ValidationError

from browser.actions import Action
from page_extractor import OutputConfig, PageExtractor
from page_extractor.batch import crop_elements

from .prompt import build_messages

logger = logging.getLogger(__name__)

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


class TurnError(Exception):
    """A model reply that could not be carried out; the message says why."""


@dataclass
class Observation:
    tree_html: str
    # data-node-id -> (x, y, w, h) in viewport pixels
    bounds: dict
    viewport: dict
    # (data-node-id, crop path)
    crops: list = field(default_factory=list)


def parse_reply(raw):
    """The model's JSON object: {"answer": ...}, {"ask": ...} or an action with "action_type"."""
    match = _JSON_OBJECT_RE.search(raw)
    if not match:
        raise TurnError(f"no JSON object in the reply: {raw!r}")
    try:
        reply = json.loads(match.group(0))
    except json.JSONDecodeError:
        raise TurnError(f"invalid JSON in the reply: {raw!r}") from None
    if not isinstance(reply, dict) or not any(key in reply for key in ("answer", "ask", "action_type")):
        raise TurnError(f"the reply is not an answer, a question or an action: {raw!r}")
    return reply


def to_browser_action(reply, bounds, viewport):
    """The browser action for an action reply; the element becomes the center of its visible box."""
    payload = dict(reply)
    element = payload.pop("element", None)
    if element is not None:
        box = bounds.get(str(element))
        if box is None:
            raise TurnError(f"element {element} is not on the page")
        x, y, w, h = box
        left, top = max(x, 0), max(y, 0)
        right, bottom = min(x + w, viewport["width"]), min(y + h, viewport["height"])
        if right <= left or bottom <= top:
            raise TurnError(f"element {element} is not in the viewport")
        payload["point"] = ((left + right) / 2, (top + bottom) / 2)
    try:
        return Action(**payload)
    except ValidationError as exc:
        problems = [" ".join([*map(str, error["loc"]), error["msg"].removeprefix("Value error, ")])
                    for error in exc.errors()]
        raise TurnError(f"invalid action: {'; '.join(problems)}") from None


class Agent:
    """
    Turns user messages into one model reply each. The conversation is kept
    only while the model is asking for clarification: an answer or a
    successful action clears it, and after an error only the user's message
    is kept.
    """

    def __init__(self, client, model, output_dir, use_images=True):
        self.client = client
        self.model = model
        self.use_images = use_images and model.supports_vision
        if use_images and not model.supports_vision:
            logger.warning("%s does not accept images; element crops are not sent.", model.name)
        self.history = []
        self.session_dir = Path(output_dir) / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
        self.turns = 0

    def observe(self, turn_dir):
        snapshot = self.client.snapshot()
        screenshot = self.client.screenshot()
        (turn_dir / "screenshot.png").write_bytes(screenshot)

        extractor = PageExtractor(output_config=OutputConfig(html_path=None, annotated_path=None),
                                  computed_style_keys=snapshot["computed_styles"])
        result = extractor.extract(dom=snapshot["snapshot"], viewport=snapshot["viewport"])
        (turn_dir / "tree.html").write_text(result.html, encoding="utf-8")

        bounds = {tag["data-node-id"]: tuple(int(v) for v in tag["data-bounds"].split(","))
                  for tag in result.soup.find_all(attrs={"data-node-id": True, "data-bounds": True})}
        crops = []
        if self.use_images:
            crop_dir = turn_dir / "crops"
            with Image.open(io.BytesIO(screenshot)) as image:
                ids = crop_elements(image.convert("RGB"), result.soup, result.parser, crop_dir)
            crops = [(node_id, crop_dir / f"{node_id}.png") for node_id in ids]
        return Observation(result.html, bounds, snapshot["viewport"], crops)

    def turn(self, query):
        """Handle one user message; return the text to show the user."""
        turn_dir = self.session_dir / f"{self.turns:03d}"
        self.turns += 1
        turn_dir.mkdir(parents=True, exist_ok=True)
        page = self.observe(turn_dir)
        messages = build_messages(query, page.tree_html, page.crops, self.history)
        raw = self.model.generate(messages)
        log = {"query": query, "reply": raw}
        try:
            reply = parse_reply(raw)
            log["parsed"] = reply
            if "answer" in reply:
                self.history.clear()
                shown = f"[answer] {reply['answer']}"
            elif "ask" in reply:
                self.history += [("user", query), ("assistant", reply["ask"])]
                shown = f"[ask] {reply['ask']}"
            else:
                action = to_browser_action(reply, page.bounds, page.viewport)
                log["action"] = action.model_dump(exclude_none=True)
                ok, error = self.client.execute(log["action"])
                if not ok:
                    raise TurnError(error)
                self.history.clear()
                shown = f"[action] {json.dumps(log['action'])}"
        except TurnError as exc:
            self.history.append(("user", query))
            log["error"] = str(exc)
            shown = f"[error] {exc}"

        (turn_dir / "prompt.json").write_text(json.dumps(messages, indent=2), encoding="utf-8")
        (turn_dir / "result.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
        return shown
