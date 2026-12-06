"""
Deterministic tests for the page_extractor pipeline.

Uses synthetic DOMSnapshots (see conftest.py) so the parser, builder, and rules
can be exercised without a browser.
"""

import pytest

from page_extractor import (
    HtmlBuilder,
    KeepAttrs,
    OutputConfig,
    OutputWriter,
    RemoveInvisible,
    Rule,
    SnapshotParser,
    UnwrapUninformative,
    informativeness,
    interactibility,
    visibility,
)
from page_extractor.constants import MAX_ATTR_LEN
from page_extractor.page_extractor import apply_rules, default_rules

DOCUMENT = {"name": "#document", "type": 9, "parent": -1}


# --- Parser ----------------------------------------------------------------


def test_styles_map_built_without_computed_styles_key(make_snapshot):
    # Regression: the styles map must come from layout.styles even when the
    # snapshot has no nodes.computedStyles array.
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0, "styles": {"display": "none"}},
        {"name": "div", "type": 1, "parent": 0, "styles": {"cursor": "pointer"}},
    ]
    snap = make_snapshot(spec, {1: (10, 10, 100, 30), 2: (10, 50, 100, 30)})
    assert "computedStyles" not in snap["documents"][0]["nodes"]
    parser = SnapshotParser(snap)
    assert parser.styles_map, "styles map should not be empty"
    assert parser.styles_map[1]["display"] == "none"
    assert parser.styles_map[2]["cursor"] == "pointer"
    assert parser.is_style_hidden(1) is True
    assert parser.is_style_hidden(2) is False
    assert visibility(parser, 1) is False   # display:none
    assert visibility(parser, 2) is True


def test_parser_is_structural_only():
    # Filtering predicates must NOT live on the parser.
    assert not hasattr(SnapshotParser, "is_interactible")
    assert not hasattr(SnapshotParser, "has_direct_content")


def test_boxes_are_moved_by_the_scroll_offset(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0},
        {"name": "div", "type": 1, "parent": 0},
    ]
    snap = make_snapshot(spec, {1: (10, 100, 100, 30), 2: (10, 1000, 100, 30)})
    snap["documents"][0]["scrollOffsetY"] = 900
    parser = SnapshotParser(snap, viewport={"width": 1280, "height": 800})
    assert parser.visible_map[1] == (10, -800, 100, 30)
    assert parser.visible_map[2] == (10, 100, 100, 30)
    assert visibility(parser, 1) is False
    assert visibility(parser, 2) is True


# --- Labels on a DOM snapshot ----------------------------------------------


LABELLED_PAGE = [
    DOCUMENT,
    {"name": "button", "type": 1, "parent": 0},                                  # 1
    {"name": "div", "type": 1, "parent": 0, "attrs": [("role", "button")]},      # 2
    {"name": "div", "type": 1, "parent": 0, "styles": {"cursor": "pointer"}},    # 3
    {"name": "span", "type": 1, "parent": 3, "styles": {"cursor": "pointer"}},   # 4 inherited cursor
    {"name": "img", "type": 1, "parent": 0, "attrs": [("src", "a.png")]},        # 5
    {"name": "div", "type": 1, "parent": 0},                                     # 6 plain
    {"name": "div", "type": 1, "parent": 0, "attrs": [("aria-hidden", "true")]},  # 7
    {"name": "#text", "type": 3, "parent": 7, "value": "decor"},                 # 8
    {"name": "ul", "type": 1, "parent": 0},                                      # 9
    {"name": "div", "type": 1, "parent": 0, "attrs": [("tabindex", "0")]},       # 10
    {"name": "div", "type": 1, "parent": 0},                                     # 11 off screen
    {"name": "svg", "type": 1, "parent": 0, "attrs": [("aria-label", "Close")]},  # 12
    {"name": "path", "type": 1, "parent": 12},                                   # 13
]


@pytest.mark.parametrize(
    "node, label, expected",
    [
        (1, interactibility, True),     # control tag
        (2, interactibility, True),     # role=button
        (3, interactibility, True),     # pointer cursor starts here
        (4, interactibility, False),    # pointer cursor inherited from the parent
        (6, interactibility, False),    # DOM records handlers and cursors
        (10, interactibility, True),    # tabindex=0
        (13, interactibility, False),   # part of an svg drawing
        (5, informativeness, True),     # media
        (6, informativeness, False),
        (7, informativeness, False),    # aria-hidden, despite its text
        (9, informativeness, True),     # list structure
        (12, informativeness, True),    # labelled svg
        (13, informativeness, False),
        (6, visibility, True),
        (11, visibility, False),        # box outside the viewport
    ],
)
def test_dom_labels(make_snapshot, node, label, expected):
    layout = {i: (0, 10 * i, 40, 10) for i in range(1, 14)}
    layout[11] = (0, 5000, 40, 10)
    assert label(SnapshotParser(make_snapshot(LABELLED_PAGE, layout)), node) is expected

# --- Full pipeline ---------------------------------------------------------


def test_pipeline_pruning(make_snapshot, filtered_soup, boxes_of):
    # wrapper div -> unwrapped; button (text) kept; text-div kept; empty div
    # dropped; div with direct img child kept.
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0},        # 1 wrapper
        {"name": "button", "type": 1, "parent": 1},     # 2
        {"name": "#text", "type": 3, "parent": 2, "value": "Click"},  # 3
        {"name": "div", "type": 1, "parent": 1},        # 4 text wrapper
        {"name": "#text", "type": 3, "parent": 4, "value": "Hello"},  # 5
        {"name": "div", "type": 1, "parent": 1},        # 6 empty decorative
        {"name": "div", "type": 1, "parent": 1},        # 7 img wrapper
        {"name": "img", "type": 1, "parent": 7, "attrs": [("src", "a.png")]},  # 8
    ]
    # Element nodes AND laid-out text nodes (3, 5) carry their own bounds.
    layout = {i: (10 * i, 10 * i, 50 + i, 20 + i) for i in (1, 2, 3, 4, 5, 6, 7, 8)}
    soup, _ = filtered_soup(make_snapshot(spec, layout))
    tags = [t.name for t in soup.find_all(True)]
    assert "button" in tags
    assert "img" in tags
    # Text survives and is positioned (text carries its own bounds).
    assert "Click" in soup.get_text()
    assert "Hello" in soup.get_text()
    # No orphan text at the top level: every text run lives in a bounded element.
    for text in soup.find_all(string=True):
        if text.strip():
            assert text.parent.get("data-bounds") is not None
    # Empty decorative div (node 6) dropped.
    assert (60, 60, 56, 26) not in boxes_of(soup)


def test_background_image_counts_as_content(make_snapshot, filtered_soup, boxes_of):
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0, "styles": {"background-image": "url(icon.png)"}},
        {"name": "div", "type": 1, "parent": 0, "styles": {"background-image": "none"}},
    ]
    soup, _ = filtered_soup(make_snapshot(spec, {1: (10, 10, 40, 40), 2: (60, 10, 40, 40)}))
    boxes = boxes_of(soup)
    assert (10, 10, 40, 40) in boxes
    assert (60, 10, 40, 40) not in boxes


def test_attribute_value_truncated(make_snapshot, filtered_soup):
    js = ";(function(){ var x = 1; " + "a" * 400 + " })()"
    spec = [
        DOCUMENT,
        {"name": "input", "type": 1, "parent": 0, "attrs": [("value", js)]},
    ]
    soup, _ = filtered_soup(make_snapshot(spec, {1: (10, 10, 100, 20)}))
    html = str(soup)
    assert "value=" in html
    assert len(js) > MAX_ATTR_LEN
    assert "a" * (MAX_ATTR_LEN + 1) not in html
    assert "..." in html


@pytest.mark.parametrize(
    "box, kept",
    [
        ((0, 0, 50, 10), True),    # form
        ((0, 20, 50, 10), True),   # canvas
        ((0, 40, 50, 10), True),   # role=search
        ((0, 60, 50, 10), False),  # plain div
    ],
)
def test_extended_keep_tags_and_roles(make_snapshot, filtered_soup, boxes_of, box, kept):
    spec = [
        DOCUMENT,
        {"name": "form", "type": 1, "parent": 0, "attrs": [("action", "/go")]},
        {"name": "canvas", "type": 1, "parent": 0},
        {"name": "div", "type": 1, "parent": 0, "attrs": [("role", "search")]},
        {"name": "div", "type": 1, "parent": 0},  # plain -> dropped
    ]
    layout = {1: (0, 0, 50, 10), 2: (0, 20, 50, 10),
              3: (0, 40, 50, 10), 4: (0, 60, 50, 10)}
    soup, _ = filtered_soup(make_snapshot(spec, layout))
    boxes = boxes_of(soup)
    assert (box in boxes) is kept


def test_every_output_element_keeps_its_node_id(make_snapshot, filtered_soup):
    spec = [
        DOCUMENT,
        {"name": "button", "type": 1, "parent": 0},
        {"name": "#text", "type": 3, "parent": 1, "value": "Go"},
    ]
    soup, _ = filtered_soup(make_snapshot(spec, {1: (0, 0, 40, 10), 2: (2, 2, 20, 8)}))
    assert [t.get("data-node-id") for t in soup.find_all(True)] == ["1"]


def test_node_ids_are_backend_node_ids(make_snapshot, filtered_soup):
    spec = [
        DOCUMENT,
        {"name": "button", "type": 1, "parent": 0},
        {"name": "#text", "type": 3, "parent": 1, "value": "Go"},
    ]
    snap = make_snapshot(spec, {1: (0, 0, 40, 10), 2: (2, 2, 20, 8)})
    snap["documents"][0]["nodes"]["backendNodeId"] = [5, 17, 18]
    soup, _ = filtered_soup(snap)
    assert soup.find("button")["data-node-id"] == "17"


# --- Custom rule injection -------------------------------------------------


def test_custom_rule_injection(make_snapshot, filtered_soup):
    class DropButtons(Rule):
        def __call__(self, soup, parser):
            for t in soup.find_all("button"):
                t.decompose()
            return soup

    spec = [
        DOCUMENT,
        {"name": "button", "type": 1, "parent": 0},
        {"name": "#text", "type": 3, "parent": 1, "value": "Go"},
    ]
    snap = make_snapshot(spec, {1: (0, 0, 40, 10)})
    rules = [
        RemoveInvisible(), UnwrapUninformative(), DropButtons(), KeepAttrs(),
    ]
    soup, _ = filtered_soup(snap, rules)
    assert "button" not in [t.name for t in soup.find_all(True)]


def test_output_writer_unique_boxes(make_snapshot):
    writer = OutputWriter(OutputConfig(unique_boxes=True))
    spec = [
        DOCUMENT,
        {"name": "button", "type": 1, "parent": 0},
        {"name": "#text", "type": 3, "parent": 1, "value": "A"},
        {"name": "button", "type": 1, "parent": 0},
        {"name": "#text", "type": 3, "parent": 3, "value": "B"},
    ]
    # identical bounds on both buttons -> unique collapses to 1
    snap = make_snapshot(spec, {1: (5, 5, 10, 10), 3: (5, 5, 10, 10)})
    parser = SnapshotParser(snap)
    soup = apply_rules(HtmlBuilder(parser).to_soup(), parser, default_rules())
    assert len(writer.extract_boxes(soup)) == 1



# --- Text positioning ------------------------------------------------------


def test_text_node_wrapped_with_own_bounds(make_snapshot):
    # A laid-out text node is emitted as a span carrying its own bounds.
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0},
        {"name": "#text", "type": 3, "parent": 1, "value": "Hi"},
    ]
    # Text node (2) has its own tight box, distinct from the div (1).
    snap = make_snapshot(spec, {1: (0, 0, 100, 40), 2: (5, 12, 20, 16)})
    parser = SnapshotParser(snap)
    soup = HtmlBuilder(parser).to_soup()
    text_span = soup.find(string="Hi").parent
    assert text_span.get("data-bounds") == "5,12,20,16"


def test_orphan_text_without_bounds_dropped(make_snapshot):
    # Text with no layout box (not on screen) must not appear as loose text.
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0},
        {"name": "#text", "type": 3, "parent": 1, "value": "hover-only"},
    ]
    # Only the div has bounds; the text node has none.
    snap = make_snapshot(spec, {1: (0, 0, 100, 40)})
    parser = SnapshotParser(snap)
    soup = HtmlBuilder(parser).to_soup()
    assert "hover-only" not in soup.get_text()


def test_hidden_text_with_bounds_dropped(make_snapshot):
    # Text may have its own layout box yet be visibility:hidden (e.g. tooltip
    # labels). Such text is not on screen and must not be emitted.
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0},
        {"name": "#text", "type": 3, "parent": 1, "value": "tooltip",
         "styles": {"visibility": "hidden"}},
    ]
    snap = make_snapshot(spec, {1: (0, 0, 100, 40), 2: (5, 12, 40, 16)})
    parser = SnapshotParser(snap)
    soup = HtmlBuilder(parser).to_soup()
    assert "tooltip" not in soup.get_text()


# --- Filtering ---------------------------------------------------------------


def prune(make_snapshot, spec, layout):
    parser = SnapshotParser(make_snapshot(spec, layout))
    return apply_rules(HtmlBuilder(parser).to_soup(), parser, default_rules())


def test_plain_wrapper_is_unwrapped(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0},
        {"name": "span", "type": 1, "parent": 1},
        {"name": "#text", "type": 3, "parent": 2, "value": "label"},
    ]
    soup = prune(make_snapshot, spec, {1: (0, 0, 30, 20), 2: (2, 2, 26, 16), 3: (2, 2, 26, 16)})
    assert soup.find_all("div") == []
    assert soup.find("span").get_text() == "label"


def test_link_keeps_its_text(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "a", "type": 1, "parent": 0, "attrs": [("href", "/x")]},
        {"name": "span", "type": 1, "parent": 1},
        {"name": "#text", "type": 3, "parent": 2, "value": "go"},
    ]
    soup = prune(make_snapshot, spec, {1: (0, 0, 40, 20), 2: (2, 2, 36, 16), 3: (2, 2, 36, 16)})
    a = soup.find("a")
    assert a.get("href") == "/x"
    assert a.find(string="go") is not None


def test_nested_controls_both_kept_with_their_bounds(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "a", "type": 1, "parent": 0, "attrs": [("href", "/x")]},
        {"name": "button", "type": 1, "parent": 1},
        {"name": "#text", "type": 3, "parent": 2, "value": "buy"},
    ]
    soup = prune(make_snapshot, spec, {1: (0, 0, 50, 30), 2: (5, 5, 40, 20), 3: (7, 7, 30, 14)})
    a, button = soup.find("a"), soup.find("button")
    assert a.find("button") is button
    assert a.get("data-bounds") == "0,0,50,30"
    assert button.get("data-bounds") == "5,5,40,20"
    assert a.get("data-interactible") == button.get("data-interactible") == "true"


def test_invisible_subtree_removed_but_visible_child_kept(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0, "attrs": [("title", "menu")]},  # 1 no box
        {"name": "span", "type": 1, "parent": 1, "attrs": [("title", "a")]},   # 2 no box
        {"name": "div", "type": 1, "parent": 0, "attrs": [("title", "card")]},  # 3 no box
        {"name": "button", "type": 1, "parent": 3},                             # 4 shown
    ]
    soup = prune(make_snapshot, spec, {4: (0, 0, 40, 20)})
    assert [t.get("data-node-id") for t in soup.find_all(True)] == ["3", "4"]


def test_aria_hidden_element_unwrapped_but_text_kept(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0, "attrs": [("aria-hidden", "true")]},
        {"name": "#text", "type": 3, "parent": 1, "value": "4.5 stars"},
    ]
    soup = prune(make_snapshot, spec, {1: (0, 0, 40, 20), 2: (0, 0, 40, 20)})
    assert soup.find_all(True) == []
    assert "4.5 stars" in soup.get_text()


def test_svg_is_kept_like_an_image_without_its_drawing(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "button", "type": 1, "parent": 0},
        {"name": "svg", "type": 1, "parent": 1},
        {"name": "path", "type": 1, "parent": 2, "attrs": [("d", "M0 0")]},
    ]
    soup = prune(make_snapshot, spec, {1: (0, 0, 20, 20), 2: (2, 2, 16, 16), 3: (2, 2, 16, 16)})
    assert [t.name for t in soup.find_all(True)] == ["button", "svg"]


def test_mark_interactible_stamps_flag(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0, "styles": {"cursor": "pointer"}},
        {"name": "#text", "type": 3, "parent": 1, "value": "x"},
    ]
    soup = prune(make_snapshot, spec, {1: (0, 0, 40, 20), 2: (2, 2, 20, 14)})
    assert soup.find("div").get("data-interactible") == "true"


def test_extract_boxes_with_flags_reports_interactibility(make_snapshot):
    # A button (interactible) and a plain text div: the flag distinguishes them
    # so annotate can color interactible boxes differently.
    spec = [
        DOCUMENT,
        {"name": "button", "type": 1, "parent": 0},
        {"name": "#text", "type": 3, "parent": 1, "value": "A"},
        {"name": "div", "type": 1, "parent": 0},
        {"name": "#text", "type": 3, "parent": 3, "value": "B"},
    ]
    snap = make_snapshot(
        spec,
        {1: (0, 0, 20, 10), 2: (1, 1, 18, 8), 3: (0, 20, 20, 10), 4: (1, 21, 18, 8)},
    )
    parser = SnapshotParser(snap)
    soup = apply_rules(HtmlBuilder(parser).to_soup(), parser, default_rules())
    pairs = OutputWriter().extract_boxes_with_flags(soup)
    flags = {box: inter for box, inter in pairs}
    # The button's box is flagged interactible; the plain text box is not.
    assert flags.get((0, 0, 20, 10)) is True
    assert any(not inter for _, inter in pairs)



def test_js_clickable_detected_via_is_clickable(make_snapshot):
    # A div with no interactible tag/role and cursor:auto, but flagged by CDP's
    # isClickable (a JS @click handler), must be detected as interactible.
    # Mirrors bilibili's login entry.
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0, "styles": {"cursor": "auto"}},
        {"name": "#text", "type": 3, "parent": 1, "value": "login"},
    ]
    snap = make_snapshot(spec, {1: (0, 0, 40, 20), 2: (5, 5, 30, 14)})
    # Inject CDP's isClickable rare-boolean flagging the div (node 1).
    snap["documents"][0]["nodes"]["isClickable"] = {"index": [1]}

    parser = SnapshotParser(snap)
    # Without the flag it would not be interactible (cursor:auto, plain div).
    assert parser.is_clickable(1) is True
    soup = apply_rules(HtmlBuilder(parser).to_soup(), parser, default_rules())
    marked = [t for t in soup.find_all(True) if t.get("data-interactible") == "true"]
    assert marked, "JS-clickable div should be marked interactible"



def test_inherited_pointer_does_not_mark_the_child(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "a", "type": 1, "parent": 0,
         "attrs": [("href", "/x")], "styles": {"cursor": "pointer"}},
        {"name": "span", "type": 1, "parent": 1, "styles": {"cursor": "pointer"}},
        {"name": "#text", "type": 3, "parent": 2, "value": "home"},
    ]
    soup = prune(make_snapshot, spec, {1: (0, 0, 52, 64), 2: (10, 24, 28, 16), 3: (10, 24, 28, 16)})
    assert soup.find("a").get("data-interactible") == "true"
    assert soup.find("span").get("data-interactible") is None


def test_leaf_elements_rendered_on_single_line(make_snapshot):
    # A leaf (text-only) element prints on one line; a parent with child
    # elements spans multiple lines. Also: no [document] wrapper leaks out.
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0},          # 1 wrapper (has child el)
        {"name": "button", "type": 1, "parent": 1},       # 2 leaf (text only)
        {"name": "#text", "type": 3, "parent": 2, "value": "Go"},  # 3
    ]
    snap = make_snapshot(
        spec,
        {1: (0, 0, 40, 20), 2: (2, 2, 36, 16), 3: (2, 2, 36, 16)},
    )
    parser = SnapshotParser(snap)
    soup = apply_rules(HtmlBuilder(parser).to_soup(), parser, default_rules())
    text = OutputWriter()._pretty(soup)

    assert "[document]" not in text
    # The leaf button is on a single line with its text inline.
    button_lines = [ln for ln in text.splitlines() if "<button" in ln]
    assert button_lines, "button not found in output"
    assert all(ln.rstrip().endswith("</button>") and "Go" in ln for ln in button_lines)


# --- Snapshot details --------------------------------------------------------


def test_attribute_without_value_reads_as_empty(make_snapshot):
    spec = [DOCUMENT, {"name": "input", "type": 1, "parent": 0}]
    snap = make_snapshot(spec, {1: (0, 0, 40, 10)})
    snap["strings"] += ["disabled", "last string of the table"]
    snap["documents"][0]["nodes"]["attributes"][1] = [len(snap["strings"]) - 2, -1]
    assert SnapshotParser(snap).attrs[1] == {"disabled": ""}


def test_pseudo_elements_are_not_written(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "div", "type": 1, "parent": 0},
        {"name": "::before", "type": 1, "parent": 1},
        {"name": "#text", "type": 3, "parent": 1, "value": "Menu"},
    ]
    snap = make_snapshot(spec, {1: (0, 0, 40, 10), 2: (0, 0, 8, 8), 3: (10, 0, 30, 10)})
    html = HtmlBuilder(SnapshotParser(snap)).build()
    assert "::before" not in html and "Menu" in html


def test_current_form_state_is_written_as_attributes(make_snapshot):
    spec = [
        DOCUMENT,
        {"name": "input", "type": 1, "parent": 0, "attrs": [("value", "default")]},  # 1
        {"name": "input", "type": 1, "parent": 0, "attrs": [("type", "checkbox")]},  # 2
        {"name": "select", "type": 1, "parent": 0},                                  # 3
        {"name": "option", "type": 1, "parent": 3, "attrs": [("selected", "")]},     # 4
        {"name": "#text", "type": 3, "parent": 4, "value": "Small"},                 # 5
        {"name": "option", "type": 1, "parent": 3},                                  # 6
        {"name": "#text", "type": 3, "parent": 6, "value": "Large"},                 # 7
    ]
    snap = make_snapshot(spec, {1: (0, 0, 40, 10), 2: (0, 20, 10, 10), 3: (0, 40, 40, 10)})
    snap["strings"].append("typed")
    nodes = snap["documents"][0]["nodes"]
    nodes["inputValue"] = {"index": [1, 2], "value": [len(snap["strings"]) - 1, -1]}
    nodes["inputChecked"] = {"index": [2]}
    nodes["optionSelected"] = {"index": [6]}
    soup = apply_rules(HtmlBuilder(SnapshotParser(snap)).to_soup(), SnapshotParser(snap), default_rules())
    inputs = soup.find_all("input")
    assert inputs[0]["value"] == "typed"
    assert "checked" in inputs[1].attrs
    assert soup.find("select")["value"] == "Large"


def _with_frame(make_snapshot, page_spec, page_layout, frame_node, frame_spec, frame_layout):
    """A snapshot whose node `frame_node` (an iframe) shows a second document."""
    page = make_snapshot(page_spec, page_layout)
    frame = make_snapshot(frame_spec, frame_layout)
    shift = len(page["strings"])
    nodes = frame["documents"][0]["nodes"]
    nodes["nodeName"] = [i + shift for i in nodes["nodeName"]]
    nodes["nodeValue"] = [-1 if i == -1 else i + shift for i in nodes["nodeValue"]]
    nodes["attributes"] = [[i + shift for i in a] for a in nodes["attributes"]]
    frame["documents"][0]["layout"]["styles"] = [
        [-1 if i == -1 else i + shift for i in row] for row in frame["documents"][0]["layout"]["styles"]]
    page["strings"] += frame["strings"]
    page["documents"] += frame["documents"]
    page["documents"][0]["nodes"]["contentDocumentIndex"] = {"index": [frame_node], "value": [1]}
    return page


def test_iframe_content_is_attached_in_page_coordinates(make_snapshot):
    page = [DOCUMENT, {"name": "iframe", "type": 1, "parent": 0}]
    frame = [
        DOCUMENT,
        {"name": "button", "type": 1, "parent": 0},                    # 1 inside the frame
        {"name": "#text", "type": 3, "parent": 1, "value": "Accept"},  # 2
        {"name": "button", "type": 1, "parent": 0},                    # 3 scrolled out of the frame
        {"name": "#text", "type": 3, "parent": 3, "value": "Hidden"},  # 4
    ]
    snap = _with_frame(make_snapshot, page, {1: (100, 200, 300, 50)}, 1, frame,
                       {1: (10, 10, 80, 20), 2: (12, 12, 60, 16), 3: (10, 400, 80, 20), 4: (12, 402, 60, 16)})
    parser = SnapshotParser(snap)
    first_button = parser.tags.index("button")
    assert parser.visible_map[first_button] == (110, 210, 80, 20)
    soup = apply_rules(HtmlBuilder(parser).to_soup(), parser, default_rules())
    assert "Accept" in soup.get_text() and "Hidden" not in soup.get_text()
    assert soup.find("iframe") is None
