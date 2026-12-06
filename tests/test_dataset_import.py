import json

import polars as pl
import pytest
from bs4 import BeautifulSoup

from dataset_import import aguvis, mind2web, weblinx
from dataset_import.common import (
    base_website,
    element_in_tree,
    option_text,
    resolve_targets,
    steps_frame,
    unknown_paste_sources,
    write_outputs,
)
from dataset_import.view import stratified_sample
from dataset_import.webchain import (
    assign_missing_ids,
    assistant_turns,
    bbox_corners_to_xywh,
    locate_in_ax,
    normalized_location,
    opened_url,
    process_page,
    split_trace,
)


def test_base_website_strips_www_and_path_but_keeps_subdomain_and_suffix():
    assert base_website("https://www.rightmove.co.uk/buy?x=1") == "rightmove.co.uk"
    assert base_website("https://careers.walmart.com/") == "careers.walmart.com"


def test_bbox_corners_to_xywh():
    assert bbox_corners_to_xywh([0.1, 0.2, 0.4, 0.5]) == pytest.approx([0.1, 0.2, 0.3, 0.3])


def test_steps_frame_type_checks_rows():
    with pytest.raises(pl.exceptions.InvalidOperationError):
        steps_frame([{"trajectory": "t", "step_index": 0, "gt_action_type": "jump"}])
    with pytest.raises(ValueError, match="unknown step fields"):
        steps_frame([{"trajectory": "t", "step_index": 0, "query": "q"}])
    assert steps_frame([{"trajectory": "t", "step_index": 3, "gt_action_type": "back"}])["id"][0] == "t/003"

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
    assert process_page(str(page), "#s > option:nth-child(2)", "select", "A") == (3, "A", "en")


def test_option_text_matches_value_or_text_without_value():
    select = BeautifulSoup('<select><option value="YT">Yukon</option><option> 5:00  PM </option></select>',
                           "html.parser")
    assert option_text(select, "YT") == "Yukon"
    assert option_text(select, "5:00 PM") == "5:00 PM"
    assert option_text(select, "Yukon") is None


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


def _located(**fields):
    raw = {"bbox_source": "", "bbox_normalized": "", "point_source": "", "rect": "", "client_x": None,
           "client_y": None, "viewport": json.dumps({"width": 1000, "height": 500}),
           "image_width": 2000, "image_height": 1000, "raw_step_json": "{}"}
    return normalized_location({**raw, **fields})


def test_normalized_location_rescales_css_pixels_by_the_viewport():
    rect = json.dumps({"left": 100, "top": 50, "right": 300, "bottom": 150})
    corners, point = _located(bbox_source="image_size", point_source="bbox_center", rect=rect)
    assert corners == pytest.approx([0.1, 0.1, 0.3, 0.3])
    assert point == pytest.approx([0.2, 0.2])
    assert _located(point_source="client_xy_image_size", client_x=500.0, client_y=250.0)[1] == [0.5, 0.5]
    assert _located(point_source="client_xy_image_size", client_x=1010.0, client_y=250.0)[1] == [1.0, 0.5]


def test_normalized_location_keeps_img_mark_bbox_and_drops_unreliable_ones():
    bbox = json.dumps([0.1, 0.2, 0.3, 0.4])
    assert _located(bbox_source="imgMarkValue", bbox_normalized=bbox)[0] == [0.1, 0.2, 0.3, 0.4]
    stretched = json.dumps({"width": 1000, "height": 4000})  # screenshot is not the viewport
    assert _located(point_source="client_xy_image_size", client_x=5.0, client_y=5.0, viewport=stretched) == (None, None)
    in_iframe = json.dumps({"iframe": {"rect": {"x": 0, "y": 900}}})
    assert _located(bbox_source="imgMarkValue", bbox_normalized=bbox, raw_step_json=in_iframe) == (None, None)



def _step(index, trajectory="t", **fields):
    return {
        "trajectory": trajectory, "step_index": index, "dataset": "d", "split": "test",
        "trajectory_query": "task", "step_query": "do it", "gt_action_type": "click",
        "gt_html_element": "7", "gt_bbox": [0, 0, 1, 1], "screenshot_path": "s.png", "width": 1, "height": 1,
        "html_path": "page.html", **fields,
    }


def _write(tmp_path, steps):
    (tmp_path / "page.html").write_text('<a backend_node_id="7">x</a>', encoding="utf-8")
    counts = write_outputs(steps_frame(steps), tmp_path, "backend_node_id")
    invalid = pl.read_parquet(tmp_path / "invalid.parquet")
    return counts, {(row["id"], row["view"]): row["errors"] for row in invalid.iter_rows(named=True)}


def test_element_in_tree_reads_html_and_ax_json():
    assert element_in_tree('<a data-id="12">', "data-id", "12")
    assert element_in_tree('{"attributes":{"data-id":"12"}}', "data-id", "12")
    assert not element_in_tree('<a data-id="123">', "data-id", "12")


def test_write_outputs_splits_valid_and_invalid_steps(tmp_path):
    steps = [
        _step(0),
        _step(1, gt_action_type="type"),                          # no text
        _step(2, gt_html_element="8"),                            # not in the page
        _step(3, gt_bbox=None),                                   # screenshot without location
        _step(4, gt_html_element=None),                           # page without element
        _step(5, gt_action_type="back", gt_html_element=None, gt_bbox=None),
        _step(6, html_path=None, gt_html_element=None),           # no page representation
        _step(0, trajectory="u", step_query=None),
    ]
    counts, errors = _write(tmp_path, steps)
    assert counts == {"single_step": 2, "multi_step": 8, "invalid": 5}
    assert errors[("t/001", "single_step")] == ["missing_required_field"]
    assert errors[("t/002", "single_step")] == ["element_not_in_tree"]
    assert errors[("t/003", "single_step")] == ["screenshot_without_location"]
    assert errors[("t/004", "single_step")] == ["tree_without_element"]
    assert errors[("t/006", "single_step")] == ["no_page_representation"]
    assert "trajectory_query" not in pl.read_parquet(tmp_path / "single_step.parquet").columns
    # Multi-step keeps the trajectory; steps with errors are only marked as not trainable.
    multi = pl.read_parquet(tmp_path / "multi_step.parquet").filter(pl.col("trajectory") == "t")
    assert multi["trainable"].to_list() == [True, False, False, False, False, True, False]
    assert multi["errors"][1].to_list() == ["missing_required_field"]


def test_resolve_targets_moves_svg_parts_to_their_svg_and_drops_background(tmp_path):
    (tmp_path / "page.html").write_text(
        '<html backend_node_id="1"><body backend_node_id="2"><button backend_node_id="3">'
        '<svg backend_node_id="4"><g backend_node_id="5"><path backend_node_id="6"/></g></svg>'
        "</button></body></html>", encoding="utf-8")
    steps = steps_frame([_step(i, gt_html_element=element) for i, element in enumerate(["6", "4", "2", "3"])])
    assert resolve_targets(steps, tmp_path)["gt_html_element"].to_list() == ["4", "4", None, "3"]


def test_locate_in_ax_matches_one_element_and_skips_positions(tmp_path):
    ax = {"attributes": {"html_tag": "body", "data-imean-axt-id": "1"}, "children": [
        {"attributes": {"html_tag": "input", "id": "q", "data-imean-axt-id": "2"}},
        {"attributes": {"html_tag": "select", "data-imean-axt-id": "3"}, "children": [
            {"name": "Yukon", "attributes": {"html_tag": "option", "value": "YT", "data-imean-axt-id": "4"}}]},
    ]}
    path = tmp_path / "ax_tree.json"
    path.write_text(json.dumps(ax), encoding="utf-8")
    assert locate_in_ax(str(path), "#q", "click") == (2, None)
    assert locate_in_ax(str(path), "option", "select", "YT") == (3, "Yukon")
    assert locate_in_ax(str(path), "body > input:nth-child(1)", "click") == (None, None)
    assert locate_in_ax(str(path), "input:first-of-type", "click") == (None, None)
    assert locate_in_ax(str(path), "body > *", "click") == (None, None)  # not one element


def test_write_outputs_requires_motion_for_scroll_and_drag(tmp_path):
    steps = [_step(0, gt_action_type="scroll", gt_html_element=None, gt_bbox=None, gt_motion=[0, 250]),
             _step(1, gt_action_type="scroll", gt_html_element=None, gt_bbox=None),
             _step(2, gt_action_type="drag")]
    _, errors = _write(tmp_path, steps)
    assert ("t/000", "single_step") not in errors
    assert errors[("t/001", "single_step")] == ["missing_required_field"]
    assert errors[("t/002", "single_step")] == ["missing_required_field"]


def test_write_outputs_rejects_locations_outside_the_screenshot(tmp_path):
    steps = [_step(0, gt_bbox=[0, -50, 1, 20], width=100, height=100),
             _step(1, gt_point=[50, 120], width=100, height=100),
             _step(2, gt_bbox=[90, -10, 20, 20], width=100, height=100)]  # partly visible
    _, errors = _write(tmp_path, steps)
    assert errors[("t/000", "single_step")] == ["location_outside_screenshot"]
    assert errors[("t/001", "single_step")] == ["location_outside_screenshot"]
    assert ("t/002", "single_step") not in errors


def test_steps_frame_drops_zero_size_bbox():
    frame = steps_frame([_step(0, gt_bbox=[0, 0, 0, 0], gt_point=[5, 6]), _step(1)])
    assert frame["gt_bbox"].to_list() == [None, [0, 0, 1, 1]]
    assert frame["gt_point"][0].to_list() == [5, 6]


def test_write_outputs_marks_zero_motion(tmp_path):
    scroll = {"gt_action_type": "scroll", "gt_html_element": None, "gt_bbox": None}
    _, errors = _write(tmp_path, [_step(0, **scroll, gt_motion=[0, 0])])
    assert errors[("t/000", "single_step")] == ["zero_motion"]
    assert pl.read_parquet(tmp_path / "multi_step.parquet")["trainable"].to_list() == [False]


def test_unknown_paste_sources_depend_on_the_visible_context():
    steps = steps_frame([
        _step(0, gt_action_type="type", gt_text="Doha", step_query="Fly from Doha"),
        _step(1, gt_action_type="paste", gt_text="Doha", step_query="Search"),
        _step(2, gt_action_type="paste", gt_text="KEG24", step_query="Password: KEG24"),
        _step(3, gt_action_type="paste", gt_text="copied text", step_query="Paste it"),
        _step(4, gt_action_type="copy", gt_text="page text", step_query="Copy it"),
        _step(5, gt_action_type="paste", gt_text="page text", step_query="Paste it"),
    ])
    assert unknown_paste_sources(steps, multi=False) == {"t/001", "t/003", "t/005"}
    assert unknown_paste_sources(steps, multi=True) == {"t/003"}


def test_multi_step_navigation_needs_no_page(tmp_path):
    no_page = {"html_path": None, "gt_html_element": None, "gt_bbox": None, "screenshot_path": None}
    steps = [_step(0), _step(1, gt_action_type="navigate_to", gt_target_url="https://b.com/", **no_page),
             _step(2, gt_action_type="back", **no_page), _step(0, trajectory="u", **no_page)]
    counts, errors = _write(tmp_path, steps)
    assert ("t/001", "multi_step") not in errors and ("t/002", "multi_step") not in errors
    assert errors[("t/001", "single_step")] == ["no_page_representation"]
    # A click with neither page nor screenshot has no observation: its trajectory is invalid.
    assert errors[("u/000", "multi_step")] == ["no_page_representation", "no_observation"]
    assert counts["multi_step"] == 3


def test_write_outputs_rejects_step_index_gaps(tmp_path):
    counts, errors = _write(tmp_path, [_step(0), _step(2)])
    assert counts["multi_step"] == 0 and counts["single_step"] == 2
    assert errors[("t/000", "multi_step")] == ["step_index_gap"]


def test_stratified_sample_covers_every_combination():
    steps = steps_frame([_step(i, gt_action_type=a, ax_path=ax)
                         for i, (a, ax) in enumerate([("click", None), ("click", "ax.json"), ("hover", None)] * 3)])
    sample = stratified_sample(steps)
    assert sorted(zip(sample["gt_action_type"], sample["representation"])) == [
        ("click", "ax"), ("click", "html"), ("click", "screenshot"), ("hover", "html"), ("hover", "screenshot")]


def test_webchain_assistant_turns_in_order():
    segments = [{"type": "special_token", "text": "user\n"}, {"type": "text", "text": "task"},
                {"type": "special_token", "text": "assistant\n"}, {"type": "text", "text": "<gui_think>a</gui_think>"},
                {"type": "image"},
                {"type": "special_token", "text": "assistant\n"}, {"type": "text", "text": "<gui_think>b</gui_think>"}]
    assert assistant_turns(segments) == ["<gui_think>a</gui_think>", "<gui_think>b</gui_think>"]


def test_aguvis_answer_gives_observation_thought_and_instruction():
    text = "Observation: A form is open.\nThought: I need the date field.\nAction: Click 'Date'.\n"
    assert aguvis.parse_answer(text) == {
        "observation": "A form is open.", "thought": "I need the date field.", "action": "Click 'Date'."}
    assert aguvis.parse_answer("Action: Click 'Date'.") is None


def _turn(intent, element=None, url="https://a.com/", mouse_x=10, **arguments):
    metadata = {"url": url, "mouseX": mouse_x, "viewportWidth": 1000, "zoomLevel": 1.25}
    return {"type": "browser", "state": {},
            "action": {"intent": intent, "arguments": {"metadata": metadata, "element": element, **arguments}}}


def _chat(utterance, speaker="instructor"):
    return {"type": "chat", "speaker": speaker, "utterance": utterance}


def test_weblinx_select_actions():
    html = {"tagName": "HTML", "bbox": {"x": 0, "y": -250}, "attributes": {}}
    select = {"tagName": "SELECT", "bbox": {}, "attributes": {}}
    turns = [
        _chat("Hi"), _chat("Open a.com"),
        _turn("load", properties={"transitionType": "typed"}),
        _chat("Sure", speaker="navigator"),
        _turn("click"), _turn("submit"),                      # submit caused by the click
        _chat("Search for b"),
        _turn("textInput", text="b"), _turn("paste", pasted="b"),  # same input twice
        _turn("load", url="https://a.com/r", properties={"transitionType": "link"}),
        _turn("copy", selected="b"), _turn("click", element=html, mouse_x=995),
        _turn("scroll", scrollX=0, scrollY=0),
        _turn("change", element=select, value="2"),
        _turn("load", url="https://c.com/", properties={"transitionType": "typed"}),
    ]
    origin_url, actions = weblinx.select_actions(turns)
    assert origin_url == "https://a.com/"
    assert [a["action_type"] for a in actions] == ["click", "type", "copy", "click", "scroll", "select", "navigate_to"]
    assert [a["query"] for a in actions] == ["Open a.com"] + ["Search for b"] * 6


def test_weblinx_scroll_motion_is_the_scrolled_amount():
    assert weblinx.scroll_motion(_turn("scroll", scrollX=30, scrollY=-242)["action"]) == [30.0, -242.0]


def test_weblinx_process_page_numbers_elements(tmp_path):
    page = tmp_path / "page.html"
    page.write_text('<head></head><body><p>Hello there, this is an English page.</p>'
                    '<a data-webtasks-id="u-1">link</a></body>', encoding="utf-8")
    missing_bboxes = str(tmp_path / "bboxes-1.json")
    assert weblinx.process_page(str(page), "u-1", missing_bboxes) == (4, "en")
    assert 'data-element-id="4"' in page.read_text(encoding="utf-8")
    assert weblinx.process_page(str(page), "missing", missing_bboxes)[0] is None


def test_weblinx_process_page_adds_recorded_boxes(tmp_path):
    page = tmp_path / "page.html"
    page.write_text('<body><a data-webtasks-id="u-1">link</a><p data-webtasks-id="u-2">off</p></body>',
                    encoding="utf-8")
    bboxes = tmp_path / "bboxes-1.json"
    bboxes.write_text('{"u-1": {"x": 10, "y": 20.5, "width": 30, "height": 40}}', encoding="utf-8")
    weblinx.process_page(str(page), None, str(bboxes))
    html = page.read_text(encoding="utf-8")
    assert '<a bounding_box_rect="10,20.5,30,40"' in html
    assert html.count("bounding_box_rect") == 1


def test_weblinx_process_page_scales_boxes_to_screenshot_pixels(tmp_path):
    page = tmp_path / "page.html"
    page.write_text('<body><a data-webtasks-id="u-1">link</a></body>', encoding="utf-8")
    bboxes = tmp_path / "bboxes-1.json"
    bboxes.write_text('{"u-1": {"x": 10, "y": 20, "width": 30, "height": 40}}', encoding="utf-8")
    weblinx.process_page(str(page), None, str(bboxes), zoom=1.5)
    assert 'bounding_box_rect="15.0,30.0,45.0,60.0"' in page.read_text(encoding="utf-8")


def test_weblinx_process_page_skips_boxes_of_another_page(tmp_path):
    page = tmp_path / "page.html"
    page.write_text('<body><a data-webtasks-id="u-1">link</a></body>', encoding="utf-8")
    bboxes = tmp_path / "bboxes-1.json"
    box = {"x": 0, "y": 0, "width": 1, "height": 1}
    bboxes.write_text(json.dumps({"u-1": box, "other-1": box, "other-2": box}), encoding="utf-8")
    weblinx.process_page(str(page), None, str(bboxes))
    assert "bounding_box_rect" not in page.read_text(encoding="utf-8")


def test_weblinx_bboxes_name():
    assert weblinx.bboxes_name("page-3-1.html") == "bboxes-3.json"


def test_mind2web_leaves_out_trajectories_aguvis_keeps(tmp_path):
    assert mind2web.aguvis_trajectories(tmp_path) == []
    (tmp_path / "aguvis").mkdir()
    pl.DataFrame({"trajectory": ["a", "a", "b"]}).write_parquet(tmp_path / "aguvis" / "multi_step.parquet")
    assert sorted(mind2web.aguvis_trajectories(tmp_path)) == ["a", "b"]


def test_mind2web_convert_reports_steps_left_out_for_aguvis(tmp_path, monkeypatch, caplog):
    (tmp_path / "aguvis").mkdir()
    pl.DataFrame({"trajectory": ["a"]}).write_parquet(tmp_path / "aguvis" / "multi_step.parquet")
    raw = pl.DataFrame({"annotation_id": ["a", "a", "b"], "target_action_index": [0, 1, 0]})
    monkeypatch.setattr(mind2web, "load", lambda raw_dir, full: raw.lazy())
    monkeypatch.setattr(mind2web, "step", lambda row, out_dir: {
        "trajectory": row["annotation_id"], "step_index": row["target_action_index"], "gt_action_type": "click"})
    with caplog.at_level("INFO"):
        steps = mind2web.convert(tmp_path / "raw", tmp_path / "mind2web")
    assert steps["trajectory"].to_list() == ["b"]
    assert "convert Aguvis first" in caplog.text
    assert "Left out 2 steps in 1 trajectories that Aguvis has." in caplog.text
