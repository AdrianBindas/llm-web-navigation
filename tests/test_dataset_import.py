import json

import pytest
from bs4 import BeautifulSoup
from dataset_import import aguvis, weblinx
from dataset_import.common import base_website, ground_truth, step_records, write_views
from dataset_import.webchain import (
    assign_missing_ids,
    assistant_turns,
    bbox_corners_to_xywh,
    opened_url,
    process_page,
    split_trace,
)


def test_base_website_strips_www_and_path_but_keeps_subdomain_and_suffix():
    assert base_website("https://www.rightmove.co.uk/buy?x=1") == "rightmove.co.uk"
    assert base_website("https://careers.walmart.com/") == "careers.walmart.com"


def test_bbox_corners_to_xywh():
    assert bbox_corners_to_xywh([0.1, 0.2, 0.4, 0.5]) == pytest.approx([0.1, 0.2, 0.3, 0.3])


def test_ground_truth_rejects_unknown_action_type():
    with pytest.raises(ValueError):
        ground_truth("jump")


def test_assign_missing_ids_numbers_above_existing():
    soup = BeautifulSoup('<div data-imean-axt-id="5"><span>a</span><b>b</b></div>', "html.parser")
    assert assign_missing_ids(soup)
    assert [e["data-imean-axt-id"] for e in soup.find_all(True)] == ["5", "6", "7"]
    assert not assign_missing_ids(soup)


def test_assign_missing_ids_renumbers_repeated_ids():
    soup = BeautifulSoup('<p data-imean-axt-id="2"><i data-imean-axt-id="2"></i></p>', "html.parser")
    assert assign_missing_ids(soup)
    assert [e["data-imean-axt-id"] for e in soup.find_all(True)] == ["2", "3"]


def test_process_page_maps_option_to_its_select(tmp_path):
    page = tmp_path / "page.html"
    page.write_text('<html lang="en_US"><select data-imean-axt-id="3" id="s">'
                    "<option>A</option><option>B</option></select></html>", encoding="utf-8")
    element_id, language = process_page(str(page), "#s > option:nth-child(2)", "select")
    assert (element_id, language) == (3, "en")


def _action(index, action_type, href="https://page/", rich_link=""):
    return {"source_step_index": str(index), "original_action_type": action_type, "href": href,
            "raw_step_json": json.dumps({"richLink": rich_link})}


def test_opened_url_falls_back_to_instruction_text():
    rich_link = json.dumps({"content": [{"type": "text", "text": "https://a.com/"}]})
    assert opened_url(_action(0, "launchApp", "", rich_link)) == "https://a.com/"
    assert opened_url(_action(0, "launchApp", "https://b.com/", rich_link)) == "https://b.com/"


def test_split_trace_uses_leading_opened_url_as_origin_and_keeps_later_ones():
    actions = [_action(0, "launchApp", "https://a.com/"), _action(1, "click"), _action(2, "copy"),
               _action(3, "back"), _action(4, "launchApp", "https://b.com/"), _action(5, "type")]
    origin_url, kept = split_trace(actions)
    assert origin_url == "https://a.com/"
    assert [a["original_action_type"] for a in kept] == ["click", "back", "launchApp", "type"]


def test_split_trace_without_opened_url_starts_on_first_page():
    origin_url, _ = split_trace([_action(0, "click", "https://first/")])
    assert origin_url == "https://first/"


def _trajectory(steps):
    return {
        "trajectory": "t", "dataset": "d", "split": "test", "query": "q", "base_website": "w.com",
        "origin_url": "https://w.com/", "tags": ["x"], "steps": steps,
    }


def _step(index, element_id=1, screenshot=True, action_type="click"):
    element = {"element_id": element_id, "bbox": None, "point": None}
    return {
        "step_index": index, "url": None, "language": "en",
        "ground_truth": ground_truth(action_type, element),
        "screenshot": {"path": "s.png", "width": 1, "height": 1} if screenshot else None,
        "html_path": "page.html", "ax_path": None, "dom_path": None,
    }


def test_step_records_carry_trajectory_fields():
    record = step_records(_trajectory([_step(0)]))[0]
    assert record["id"] == "t/000"
    assert record["query"] == "q" and record["tags"] == ["x"]
    assert record["rationale"] is None


def test_webchain_assistant_turns_in_order():
    segments = [{"type": "special_token", "text": "user\n"}, {"type": "text", "text": "task"},
                {"type": "special_token", "text": "assistant\n"}, {"type": "text", "text": "<gui_think>a</gui_think>"},
                {"type": "image"},
                {"type": "special_token", "text": "assistant\n"}, {"type": "text", "text": "<gui_think>b</gui_think>"}]
    assert assistant_turns(segments) == ["<gui_think>a</gui_think>", "<gui_think>b</gui_think>"]


def test_aguvis_rationale_is_observation_and_thought():
    text = "Observation: A form is open.\nThought: I need the date field.\nAction: Click 'Date'.\n"
    assert aguvis.parse_rationale(text) == "A form is open.\nI need the date field."
    assert aguvis.parse_rationale("Action: Click 'Date'.") is None


def test_single_turn_selects_trainable_steps(tmp_path):
    steps = [_step(0), _step(1, element_id=None), _step(2, screenshot=False),
             _step(3, element_id=None, action_type="press_key"),
             _step(4, screenshot=False, action_type="back"),
             _step(5, screenshot=False, action_type="navigate_to")]
    assert write_views(tmp_path, [_trajectory(steps)]) == (1, 3)


def _turn(intent, element=None, url="https://a.com/", mouse_x=10, **arguments):
    metadata = {"url": url, "mouseX": mouse_x, "viewportWidth": 1000, "zoomLevel": 1.25}
    return {"type": "browser", "state": {},
            "action": {"intent": intent, "arguments": {"metadata": metadata, "element": element, **arguments}}}


def _chat(utterance, speaker="instructor"):
    return {"type": "chat", "speaker": speaker, "utterance": utterance}


def test_weblinx_select_actions():
    html = {"tagName": "HTML", "bbox": {"x": 0, "y": -250}, "attributes": {}}
    turns = [
        _chat("Hi"), _chat("Open a.com"),
        _turn("load", properties={"transitionType": "typed"}),
        _chat("Sure", speaker="navigator"),
        _turn("click"), _turn("submit"),                      # submit caused by the click
        _chat("Search for b"),
        _turn("textInput", text="b"), _turn("paste", pasted="b"),  # same input twice
        _turn("load", url="https://a.com/r", properties={"transitionType": "link"}),
        _turn("copy"), _turn("click", element=html, mouse_x=995),  # scrollbar
        _turn("load", url="https://c.com/", properties={"transitionType": "typed"}),
    ]
    origin_url, actions = weblinx.select_actions(turns)
    assert origin_url == "https://a.com/"
    assert [a["action_type"] for a in actions] == ["click", "type", "scroll", "navigate_to"]
    assert [a["query"] for a in actions] == ["Open a.com", "Search for b", "Search for b", "Search for b"]
    assert weblinx.scroll_direction(actions[2]["turn"]["action"]) is None  # scrollbar drag


def test_weblinx_scroll_direction_is_the_sign_of_the_scrolled_amount():
    def direction(x, y):
        return weblinx.scroll_direction(_turn("scroll", scrollX=x, scrollY=y)["action"])
    assert direction(0, -200) == "up"
    assert direction(0, 100) == "down"
    assert direction(30, 0) == "right"
    assert direction(0, 0) is None


def test_weblinx_process_page_numbers_elements(tmp_path):
    page = tmp_path / "page.html"
    page.write_text('<head></head><body><p>Hello there, this is an English page.</p>'
                    '<a data-webtasks-id="u-1">link</a></body>', encoding="utf-8")
    assert weblinx.process_page(str(page), "u-1") == (4, "en")
    assert 'data-element-id="4"' in page.read_text(encoding="utf-8")
    assert weblinx.process_page(str(page), "missing")[0] is None
