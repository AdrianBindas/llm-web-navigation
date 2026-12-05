"""Tests for building page trees from HTML and WebChain AX trees."""

import io
import json

import pytest
from PIL import Image

from page_extractor import HtmlBuilder, OutputConfig, PageExtractor, interactibility, load_page, visibility
from page_extractor.page_extractor import apply_rules, default_rules


def prune(**sources):
    tree = load_page(**sources)
    return apply_rules(HtmlBuilder(tree).to_soup(), tree, default_rules())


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


def test_partial_boxes_hide_elements_without_one():
    # WebLINX import: only elements shown in the viewport have a box.
    soup = prune(html='<div data-element-id="1" bounding_box_rect="0,0,100,20">shown</div>'
                      '<div data-element-id="2">offscreen</div>')
    assert soup.get_text(strip=True) == "shown"
    assert ids(soup) == ["1"]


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


def test_ax_hides_elements_left_out_or_without_size():
    soup = prune(html=WEBCHAIN_HTML, ax=WEBCHAIN_AX)
    assert "Sale" not in soup.get_text()       # nav left out of the AX tree
    assert "collapsed" not in soup.get_text()  # zero offset size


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


def test_ax_does_not_hide_elements_added_after_it_was_captured():
    # The AX tree is older than the HTML: ids above its largest id are new.
    html = ('<div data-imean-axt-id="1"><div data-imean-axt-id="2">stale</div>'
            '<ul data-imean-axt-id="7"><li data-imean-axt-id="8">New option</li></ul></div>')
    ax = ax_node("1", "div", children=[ax_node("3", "p")])
    text = prune(html=html, ax=ax).get_text()
    assert "New option" in text
    assert "stale" not in text


def test_html_keeps_elements_that_may_have_a_click_handler():
    # Without a DOM snapshot a plain element may have a JS click handler, so it
    # is kept even when empty or aria-hidden; parts of an svg drawing go.
    soup = prune(html='<div><span></span><i aria-hidden="true"></i>'
                      '<svg aria-label="Menu"><path d="M0 0"></path></svg></div>')
    assert [t.name for t in soup.find_all(True)] == ["div", "span", "i", "svg"]
    assert interactibility(load_page(html="<div></div>"), 1) is None
    assert visibility(load_page(html="<div>text</div>"), 1) is None


def test_mind2web_form_state_attributes():
    soup = prune(html='<select backend_node_id="1"><option backend_node_id="2">One</option>'
                      '<option backend_node_id="3" option_selected="true">Two</option></select>'
                      '<input backend_node_id="4" type="checkbox" input_checked="true">'
                      '<div backend_node_id="5" aria_role="button">Go</div>')
    assert soup.find("select")["value"] == "Two"
    assert soup.find("input")["checked"] == "true"
    assert soup.find("div")["role"] == "button"
