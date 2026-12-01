import json

import pytest
from bs4 import BeautifulSoup
from dataset_import.common import base_website, ground_truth, step_records, write_views
from dataset_import.webchain import (
    assign_missing_ids,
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


def test_single_turn_selects_trainable_steps(tmp_path):
    steps = [_step(0), _step(1, element_id=None), _step(2, screenshot=False),
             _step(3, element_id=None, action_type="press_key"),
             _step(4, screenshot=False, action_type="back"),
             _step(5, screenshot=False, action_type="navigate_to")]
    assert write_views(tmp_path, [_trajectory(steps)]) == (1, 3)
