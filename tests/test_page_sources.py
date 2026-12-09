"""Tests for building page trees from HTML and WebChain AX trees."""

import io
import json

import pytest
from PIL import Image

from page_extractor import OutputConfig, PageExtractor, informative, interactible, load_page, pruned_soup, shown


def prune(**sources):
    return pruned_soup(load_page(**sources))


def ids(soup):
    return [t["data-node-id"] for t in soup.find_all(True)]


# --- HTML without layout ---------------------------------------------------


def test_html_without_layout_keeps_text_and_dataset_ids():
    soup = prune(html='<body data-element-id="1"><p data-element-id="2">Hello</p>'
                      '<a data-element-id="3" href="/x">Go</a></body>')
    assert soup.find("p").get_text() == "Hello"
    assert soup.find("a")["data-node-id"] == "3"
    assert soup.find("a")["data-interactible"] == "true"


def test_html_inline_hiding_hides_the_subtree():
    soup = prune(html='<div style="display: none"><p>secret</p></div>'
                      '<div hidden><p>secret</p></div>'
                      '<div style="visibility:hidden"><span>secret</span></div><p>shown</p>')
    assert "secret" not in soup.get_text()
    assert "shown" in soup.get_text()


@pytest.mark.parametrize("html", [
    # visibility is inherited, and a descendant can set it back.
    '<div style="visibility:hidden"><a href="/x" style="visibility:visible">shown</a> gone</div>',
    # A display set by the page, or a box showing the element was rendered,
    # overrides the browser's default display:none.
    '<div hidden style="display:block">shown</div><div hidden>gone</div>',
    '<title style="display:block">shown</title><title>gone</title>',
    '<div hidden bounding_box_rect="0,0,100,20">shown</div><div hidden>gone</div>',
    # hidden="until-found" hides the content whatever the display.
    '<p>shown</p><div hidden="until-found" style="display:block">gone</div>',
    # Opacity has no effect without a box of the element's own.
    '<div style="display:contents;opacity:0">shown</div><div style="opacity:0%">gone</div>',
    '<p>shown</p><div style="DISPLAY: NONE">gone</div>',
    # A closed <details> shows only its first summary.
    '<details><summary>shown</summary>gone</details>',
    '<details><summary>shown</summary><summary>gone</summary></details>',
    '<details open><summary>s</summary>shown</details><details><summary>s</summary><p>gone</p></details>',
    # visibility:collapse on a row hides its cells whatever their visibility.
    '<table><tr><td>shown</td></tr><tr style="visibility:collapse"><td style="visibility:visible">gone</td></tr></table>',
])
def test_html_hiding_follows_the_browser(html):
    text = prune(html=html).get_text(" ")
    assert "shown" in text
    assert "gone" not in text


def test_html_aria_hidden_unwraps_only_the_element():
    # Same as for a DOM snapshot: aria-hidden drops the element, not its text.
    soup = prune(html='<div aria-hidden="true"><button>Go</button> note</div>')
    assert soup.find("button") is not None
    assert "note" in soup.get_text()


def test_html_hidden_input_and_inline_click_handler():
    soup = prune(html='<form><input type="hidden" name="csrf" value="x">'
                      '<div onclick="go()">Slot 9:00</div></form>')
    assert soup.find("input") is None
    assert soup.find("div", attrs={"data-interactible": "true"}).get_text() == "Slot 9:00"


def test_ampersands_in_attributes_survive():
    soup = prune(html='<a href="/x?a=1&amp;copy=2&amp;region=3">AT&amp;T</a>')
    assert soup.find("a")["href"] == "/x?a=1&copy=2&region=3"
    assert soup.find("a").get_text() == "AT&T"


# --- HTML with boxes (Mind2Web dialect, WebLINX import) ----------------------


MIND2WEB = """
<html backend_node_id="1" bounding_box_rect="0,0,1280,3000">
 <body backend_node_id="2" bounding_box_rect="0,0,1280,3000">
  <a backend_node_id="3" bounding_box_rect="10,10,80,20" is_clickable="true" aria_label="Home">
   <text backend_node_id="4" bounding_box_rect="12,12,40,16">Home</text>
  </a>
  <div backend_node_id="5" bounding_box_rect="0,40,0,0"><text backend_node_id="6" bounding_box_rect="0,40,0,0">gone</text></div>
  <p backend_node_id="7" bounding_box_rect="0,2000,500,20"><text backend_node_id="8" bounding_box_rect="0,2000,200,20">Footer</text></p>
 </body>
</html>"""


def test_mind2web_text_elements_become_text_nodes_with_ids_and_bounds():
    tree = load_page(html=MIND2WEB, viewport={"width": 1280, "height": 3000})
    footer = tree.index_by_id["8"]
    assert tree.text_of(footer) == "Footer"
    assert tree.visible_map[footer] == (0, 2000, 200, 20)
    soup = prune(html=MIND2WEB, viewport={"width": 1280, "height": 3000})
    a = soup.find("a")
    assert a["data-node-id"] == "3" and a["aria-label"] == "Home"
    assert a["data-interactible"] == "true"
    assert "gone" not in soup.get_text()
    assert soup.find("p")["data-node-id"] == "7"


def test_boxes_outside_the_viewport_are_not_shown():
    soup = prune(html=MIND2WEB, viewport={"width": 1280, "height": 800})
    assert "Footer" not in soup.get_text()
    assert "Home" in soup.get_text()


def test_partial_boxes_keep_elements_without_one():
    # Boxes may cover only some elements, so a missing box decides nothing.
    soup = prune(html='<div data-element-id="1" bounding_box_rect="0,0,100,20">shown</div>'
                      '<div data-element-id="2">unknown</div>')
    assert soup.get_text(strip=True) == "shownunknown"
    assert ids(soup) == ["1", "2"]


def test_weblinx_element_without_box_is_off_screen():
    # WebLINX recorded the box of every element in the viewport.
    soup = prune(html='<div data-webtasks-id="a" data-element-id="1" bounding_box_rect="0,0,100,20">shown</div>'
                      '<div data-webtasks-id="b" data-element-id="2">off screen</div>')
    assert soup.get_text(strip=True) == "shown"
    assert ids(soup) == ["1"]
    # A page without boxes (its box file was recorded for another page) tells nothing.
    soup = prune(html='<div data-webtasks-id="b" data-element-id="2">unknown</div>')
    assert soup.get_text(strip=True) == "unknown"


def test_zero_size_box_hides_the_element_but_not_its_text():
    # A box of zero height paints nothing itself; its text overflows unless clipped.
    tree = load_page(html='<div data-element-id="1" bounding_box_rect="0,0,100,0">overflow</div>')
    div = tree.index_by_id["1"]
    assert shown(tree, div) is False
    assert shown(tree, tree.children[div][0]) is None


# --- AX tree -----------------------------------------------------------------


def ax_node(axt_id, tag, role="generic", name="", children=(), size=(100, 20), **attrs):
    return {
        "role": role, "name": name,
        "attributes": {"data-imean-axt-id": axt_id, "html_tag": tag, **attrs},
        "offsetWidth": size[0], "offsetHeight": size[1],
        "children": list(children),
    }


WEBCHAIN_HTML = """
<html data-imean-axt-id="1"><body data-imean-axt-id="2">
 <nav data-imean-axt-id="3" class="menu"><a data-imean-axt-id="4" href="/sale">Sale</a></nav>
 <label data-imean-axt-id="5" for="q">Search</label>
 <input data-imean-axt-id="6" id="q">
 <button data-imean-axt-id="7"><svg data-imean-axt-id="8"></svg></button>
 <div data-imean-axt-id="9">collapsed</div>
</body></html>"""

WEBCHAIN_AX = ax_node("1", "html", children=[ax_node("2", "body", children=[
    ax_node("5", "label", name="Search"),
    ax_node("6", "input", role="textbox", name="Search products"),
    ax_node("7", "button", role="button", name="Close", children=[ax_node("8", "svg", role="svg")]),
    ax_node("9", "div", size=(0, 0)),
])])


def test_ax_hides_elements_without_size_but_not_left_out_ones():
    # The AX tree also leaves out shown elements (aria-hidden, decoration).
    tree = load_page(html=WEBCHAIN_HTML, ax=WEBCHAIN_AX)
    assert shown(tree, tree.index_by_id["3"]) is None   # nav left out of the AX tree
    assert shown(tree, tree.index_by_id["9"]) is False  # zero offset size


def test_ax_names_label_controls_without_text():
    soup = prune(html=WEBCHAIN_HTML, ax=json.dumps(WEBCHAIN_AX))
    assert soup.find("input")["aria-label"] == "Search products"
    assert soup.find("button")["aria-label"] == "Close"


def test_ax_name_not_added_when_text_contains_it():
    html = '<a data-imean-axt-id="1" href="/">Sign in</a>'
    soup = prune(html=html, ax=ax_node("1", "a", role="link", name="Sign in"))
    assert "aria-label" not in soup.find("a").attrs


def test_ax_tree_alone_uses_leaf_names_as_text():
    ax = ax_node("1", "body", children=[
        ax_node("2", "a", role="link", name="Sale", href="/sale"),
        ax_node("3", "img", role="img", name="Logo", src="logo.png", alt="Logo"),
    ])
    soup = prune(ax=ax)
    assert soup.find("a").get_text() == "Sale"
    assert soup.find("img").get_text() == ""
    assert soup.find("img")["data-node-id"] == "3"


def test_ax_tree_alone_hides_elements_without_size():
    tree = load_page(ax=ax_node("1", "body", children=[
        ax_node("2", "div", size=(0, 0)), ax_node("3", "div"), ax_node("4", "span", size=(0, 18))]))
    assert shown(tree, tree.index_by_id["2"]) is False
    assert shown(tree, tree.index_by_id["3"]) is None
    assert shown(tree, tree.index_by_id["4"]) is False   # one side of 0: no area


def test_ax_tree_alone_writes_the_selected_option_as_value():
    ax = ax_node("1", "select", role="combobox", children=[
        ax_node("2", "option", role="option", name="One"),
        ax_node("3", "option", role="option", name="Two", selected=""),
    ])
    assert prune(ax=ax).find("select")["value"] == "Two"


# --- Entry points -------------------------------------------------------------


def test_load_page_needs_a_source():
    with pytest.raises(ValueError):
        load_page()


def test_extract_takes_the_viewport_from_the_screenshot():
    image = io.BytesIO()
    Image.new("RGB", (1280, 3000)).save(image, format="PNG")
    extractor = PageExtractor(output_config=OutputConfig(html_path=None, annotated_path=None))
    result = extractor.extract(html=MIND2WEB, screenshot=image.getvalue())
    assert "Footer" in result.html
    assert result.annotated_image.size == (1280, 3000)


def test_html_keeps_elements_that_may_have_a_click_handler():
    # Without a DOM snapshot a plain element may have a JS click handler, so it
    # is kept even when empty or aria-hidden; parts of an svg drawing go.
    soup = prune(html='<div><span></span><i aria-hidden="true"></i>'
                      '<svg aria-label="Menu"><path d="M0 0"></path></svg></div>')
    assert [t.name for t in soup.find_all(True)] == ["div", "span", "i", "svg"]
    assert interactible(load_page(html="<div></div>"), 1) is None
    assert shown(load_page(html="<div>text</div>"), 1) is None


def test_mind2web_form_state_attributes():
    soup = prune(html='<select backend_node_id="1"><option backend_node_id="2">One</option>'
                      '<option backend_node_id="3" option_selected="true">Two</option></select>'
                      '<input backend_node_id="4" type="checkbox" input_checked="true">'
                      '<div backend_node_id="5" aria_role="button">Go</div>')
    assert soup.find("select")["value"] == "Two"
    assert soup.find("input")["checked"] == "true"
    assert soup.find("div")["role"] == "button"


# --- Browser rules -------------------------------------------------------------


def test_svg_links_and_click_targets_are_kept():
    # A part of a drawing is not an element of its own, unless the user can act on it.
    soup = prune(html='<svg aria-label="Map"><a href="/north"><path d="M0 0"></path><text>North</text></a>'
                      '<a xlink:href="/south"><text>South</text></a>'
                      '<path onclick="pick()"></path><path d="M1 1"></path></svg>')
    parts = soup.find("svg").find_all(True)
    assert [(t.name, t.get("href") or t.get("xlink:href")) for t in parts] == [
        ("a", "/north"), ("a", "/south"), ("path", None)]
    assert all(t["data-interactible"] == "true" for t in parts)
    assert soup.find("svg").get_text(" ") == "North South"


def test_html_in_foreign_object_is_not_part_of_the_drawing():
    soup = prune(html='<svg><foreignObject><h2>Files</h2>'
                      '<div role="treeitem" tabindex="0">Docs</div></foreignObject></svg>')
    assert soup.find("h2").get_text() == "Files"
    assert soup.find("div")["data-interactible"] == "true"


def test_html_frames_are_kept_like_other_elements():
    html = '<iframe title="Chat Window" src="/chat"></iframe><iframe src="/map"></iframe>'
    tree = load_page(html=html)
    frames = [node for node, tag in enumerate(tree.tags) if tag == "iframe"]
    # The frames' documents are not in the HTML: what a click in them does is unknown.
    assert [interactible(tree, frame) for frame in frames] == [None, None]
    soup = prune(html=html)
    assert [frame.get("src") for frame in soup.find_all("iframe")] == ["/chat", "/map"]


def test_frame_document_recorded_inside_the_frame_is_kept():
    # Mind2Web-style recorders write the frame's document as its children.
    soup = prune(html='<iframe src="/map"><div><button>Zoom in</button></div></iframe>')
    assert soup.find("iframe").find("button").get_text() == "Zoom in"


def test_inherited_pointer_cursor_does_not_start_at_the_element():
    # The middle div sets no cursor, so the span inherits the outer div's pointer.
    tree = load_page(html='<div style="cursor:pointer"><div><span style="cursor:pointer">x</span></div></div>')
    assert interactible(tree, tree.tags.index("div")) is True
    assert interactible(tree, tree.tags.index("span")) is None


def test_aria_hidden_outranks_other_meaning():
    tree = load_page(html='<img aria-hidden="true" src="a.png"><h2 aria-hidden="TRUE">Title</h2>')
    assert informative(tree, tree.tags.index("img")) is False
    assert informative(tree, tree.tags.index("h2")) is False
