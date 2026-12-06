"""Web agent without a model or a browser: reply parsing, element targeting, history."""

import io
import json
import logging

import pytest
from PIL import Image

from page_extractor.constants import COMPUTED_STYLE_KEYS
from web_agent import (
    Agent,
    Observation,
    TurnError,
    build_messages,
    parse_reply,
    to_browser_action,
)

VIEWPORT = {"width": 200, "height": 100}
LLM_STATS = {"preprocess_s": 0.01, "first_token_s": 0.1, "generate_s": 0.5,
             "prompt_tokens": 100, "reply_tokens": 10, "tokens_per_s": 22.5, "gpu_peak_gb": None}
EXECUTED = {"ok": True, "action_s": 0.1, "settle_s": 1.5}


class FakeModel:
    name = "fake"

    def __init__(self, replies, supports_vision=True):
        self.replies = list(replies)
        self.supports_vision = supports_vision
        self.prompts = []

    def generate(self, messages):
        self.prompts.append(json.dumps(messages))
        return self.replies.pop(0), LLM_STATS


class FakeClient:
    def __init__(self, snapshot=None, screenshot=None, execute_result=EXECUTED):
        self._snapshot = snapshot
        self._screenshot = screenshot
        self.execute_result = execute_result
        self.executed = []

    def snapshot(self):
        return self._snapshot

    def screenshot(self):
        return self._screenshot

    def execute(self, action):
        self.executed.append(action)
        return self.execute_result


# --- parse_reply -------------------------------------------------------------


@pytest.mark.parametrize("raw, expected", [
    ('{"answer": "42"}', {"answer": "42"}),
    ('{"ask": "Which one?"}', {"ask": "Which one?"}),
    ('Sure:\n{"action_type": "click", "element": "7"}\nDone.', {"action_type": "click", "element": "7"}),
])
def test_parse_reply(raw, expected):
    assert parse_reply(raw) == expected


@pytest.mark.parametrize("raw", ["click the button", '{"action_type": "click",', '{"element": "7"}', "[1, 2]"])
def test_parse_reply_rejects(raw):
    with pytest.raises(TurnError):
        parse_reply(raw)


# --- to_browser_action ---------------------------------------------------------


BOUNDS = {"7": (10, 20, 40, 20), "8": (180, 90, 40, 20), "9": (300, 10, 10, 10)}


def test_element_becomes_center_of_its_box():
    action = to_browser_action({"action_type": "type", "element": 7, "text": "cats"}, BOUNDS, VIEWPORT)
    assert action.model_dump(exclude_none=True) == {"action_type": "type", "point": (30, 30), "text": "cats"}


def test_element_partly_outside_the_viewport_uses_its_visible_part():
    assert to_browser_action({"action_type": "click", "element": "8"}, BOUNDS, VIEWPORT).point == (190, 95)


def test_action_without_element():
    action = to_browser_action({"action_type": "scroll", "motion": [0, 300]}, BOUNDS, VIEWPORT)
    assert action.point is None and action.motion == (0, 300)


@pytest.mark.parametrize("reply, message", [
    ({"action_type": "click", "element": "1"}, "element 1 is not on the page"),
    ({"action_type": "click", "element": "9"}, "element 9 is not in the viewport"),
    ({"action_type": "click"}, "click requires a point"),
    ({"action_type": "type", "element": "7"}, "type requires text"),
    ({"action_type": "back", "element": "7"}, "back takes no point"),
    ({"action_type": "fly"}, "action_type"),
])
def test_invalid_actions(reply, message):
    with pytest.raises(TurnError, match=message):
        to_browser_action(reply, BOUNDS, VIEWPORT)


# --- build_messages ------------------------------------------------------------


def test_messages_show_history_page_crops_and_query_in_order():
    messages = build_messages("the red one", "<button>Buy</button>", [("5", "crops/5.png")],
                              [("user", "buy it"), ("assistant", "Which one?")])
    texts = [block.get("text") or block.get("image") for block in messages[1]["content"]]
    assert texts == [
        "Earlier in this conversation:\nUser: buy it\nYou: Which one?",
        "Current page:\n<button>Buy</button>",
        "Images of elements on the page:",
        "element 5:",
        "crops/5.png",
        "User: the red one",
    ]


def test_messages_without_history_or_crops():
    texts = [block["text"] for block in build_messages("hi", "<p>x</p>")[1]["content"]]
    assert texts == ["Current page:\n<p>x</p>", "User: hi"]


# --- Agent ---------------------------------------------------------------------


def _agent(tmp_path, monkeypatch, replies, execute_result=EXECUTED):
    model = FakeModel(replies)
    client = FakeClient(execute_result=execute_result)
    agent = Agent(client, model, tmp_path)
    page = Observation("<button>Buy</button>", {"7": (10, 20, 40, 20)}, VIEWPORT)
    monkeypatch.setattr(agent, "observe", lambda turn_dir: page)
    return agent, model, client


def test_history_is_kept_while_the_model_asks(tmp_path, monkeypatch):
    agent, model, client = _agent(tmp_path, monkeypatch, [
        '{"ask": "Which one?"}',
        "not json",
        '{"action_type": "click", "element": "7"}',
        '{"answer": "Bought."}',
    ])
    assert agent.turn("buy it").splitlines()[0] == "[ask] Which one?"
    assert agent.history == [("user", "buy it"), ("assistant", "Which one?")]

    assert agent.turn("the red one").startswith("[error]")
    assert agent.history[-1] == ("user", "the red one")
    assert "Which one?" in model.prompts[1]

    assert agent.turn("the red one, please").startswith("[action]")
    assert client.executed == [{"action_type": "click", "point": (30.0, 30.0)}]
    assert "the red one" in model.prompts[2] and "not json" not in model.prompts[2]
    assert agent.history == []

    agent.turn("did it work?")
    assert "Earlier in this conversation" not in model.prompts[3]


def test_failed_action_keeps_only_the_user_message(tmp_path, monkeypatch):
    agent, _, _ = _agent(tmp_path, monkeypatch, ['{"action_type": "click", "element": "7"}'],
                         execute_result={"ok": False, "error": "click failed: page closed"})
    assert agent.turn("click buy").splitlines()[0] == "[error] click failed: page closed"
    assert agent.history == [("user", "click buy")]


def test_answer_clears_history(tmp_path, monkeypatch):
    agent, _, _ = _agent(tmp_path, monkeypatch, ['{"ask": "Which?"}', '{"answer": "It costs 5 EUR."}'])
    agent.turn("price?")
    assert agent.turn("the first").splitlines()[0] == "[answer] It costs 5 EUR."
    assert agent.history == []


def test_target_element_is_logged_and_shown(tmp_path, monkeypatch):
    agent, _, _ = _agent(tmp_path, monkeypatch, ['{"action_type": "click", "element": "7"}'])
    agent.observe = lambda turn_dir: Observation(
        "<button>Buy</button>", {"7": (10, 20, 40, 20)}, VIEWPORT,
        elements={"7": '<button data-node-id="7" data-bounds="10,20,40,20">Buy'})
    shown = agent.turn("buy").splitlines()
    assert shown[1] == '  element: <button data-node-id="7" data-bounds="10,20,40,20">Buy'
    log = json.loads((agent.session_dir / "000" / "result.json").read_text(encoding="utf-8"))
    assert log["element"] == '<button data-node-id="7" data-bounds="10,20,40,20">Buy'
    assert "22.5 tokens/s" in shown[2] and "execute " in shown[2] and "(action 0.10, settle 1.50)" in shown[2]
    assert {"llm_s", "execute_s", "action_s", "settle_s", "total_s", "ram_gb"} <= log["stats"].keys()


def test_turn_is_logged(tmp_path, monkeypatch):
    agent, _, _ = _agent(tmp_path, monkeypatch, ['{"answer": "Yes."}'])
    agent.turn("is there a buy button?")
    turn_dir = agent.session_dir / "000"
    log = json.loads((turn_dir / "result.json").read_text(encoding="utf-8"))
    stats = log.pop("stats")
    assert log == {"query": "is there a buy button?", "reply": '{"answer": "Yes."}', "parsed": {"answer": "Yes."}}
    assert stats["prompt_tokens"] == 100 and stats["total_s"] >= 0 and stats["ram_gb"] > 0
    assert json.loads((turn_dir / "prompt.json").read_text(encoding="utf-8"))[0]["role"] == "system"


def test_model_without_vision_gets_no_images(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        agent = Agent(FakeClient(), FakeModel([], supports_vision=False), tmp_path, use_images=True)
    assert agent.use_images is False
    assert "does not accept images" in caplog.text


def _page_snapshot(make_snapshot):
    spec = [
        {"name": "#document", "type": 9, "parent": -1},
        {"name": "body", "type": 1, "parent": 0},
        {"name": "button", "type": 1, "parent": 1},
        {"name": "#text", "type": 3, "parent": 2, "value": "Search"},
        {"name": "img", "type": 1, "parent": 1, "attrs": [("src", "logo.png"), ("alt", "logo")]},
    ]
    layout = {1: (0, 0, 200, 100), 2: (10, 10, 60, 20), 3: (12, 12, 40, 16), 4: (100, 10, 30, 30)}
    return {"snapshot": make_snapshot(spec, layout), "viewport": VIEWPORT,
            "computed_styles": list(COMPUTED_STYLE_KEYS)}


def _png():
    buffer = io.BytesIO()
    Image.new("RGB", (VIEWPORT["width"], VIEWPORT["height"]), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_observe_extracts_tree_bounds_and_crops(tmp_path, make_snapshot):
    client = FakeClient(_page_snapshot(make_snapshot), _png())
    agent = Agent(client, FakeModel([]), tmp_path)
    turn_dir = tmp_path / "turn"
    turn_dir.mkdir()
    page = agent.observe(turn_dir)
    assert {"snapshot_s", "screenshot_s", "extraction_s"} <= agent.stats.keys()

    assert "Search" in page.tree_html and "<img" in page.tree_html
    assert (10, 10, 60, 20) in page.bounds.values()
    [(img_id, crop_path)] = page.crops
    assert page.bounds[img_id] == (100, 10, 30, 30)
    assert Image.open(crop_path).size == (30, 30)
    button_id = next(node for node, box in page.bounds.items() if box == (10, 10, 60, 20))
    assert page.elements[button_id].startswith("<button") and page.elements[button_id].endswith(">Search")
    for name in ("tree.html", "screenshot.png", "annotated.png"):
        assert (turn_dir / name).exists()
