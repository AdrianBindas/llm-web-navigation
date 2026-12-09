"""Module-level constants for the page extractor pipeline."""

from pathlib import Path

# The snapshot is captured by the browser module; read it with the same style
# keys and viewport.
from browser.constants import COMPUTED_STYLE_KEYS, VIEWPORT  # noqa: F401

# Repo root, resolved from this file's location (src/page_extractor/constants.py),
# so output paths do not depend on the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Default output locations, anchored to the project root.
OUTPUT_DIR = PROJECT_ROOT
IMAGES_DIR = PROJECT_ROOT / "images"

# CDP DOM node type constants.
ELEMENT_NODE = 1
TEXT_NODE = 3
DOCUMENT_NODE = 9

# --- HTML / AX input -------------------------------------------------------

# Attributes holding a dataset's element id, in order of preference: Mind2Web
# and Aguvis, WebChain, WebLINX. The id becomes the node's data-node-id.
ELEMENT_ID_ATTRS = ("backend_node_id", "data-imean-axt-id", "data-element-id")

# Attribute joining WebChain HTML elements with their AX tree nodes.
AX_ID_ATTR = "data-imean-axt-id"

# Element box "x,y,w,h" in screenshot pixels, written into the HTML by
# Mind2Web (every element) and by the WebLINX import (elements in the viewport).
BBOX_ATTR = "bounding_box_rect"

# Id the WebLINX recorder puts on every element. WebLINX recorded the box of
# every element in the viewport (Lù et al., 2024, appendix A.5).
WEBLINX_ID_ATTR = "data-webtasks-id"

# Mind2Web attribute names mapped to standard ones.
RENAMED_ATTRS = {
    "aria_label": "aria-label", "aria_role": "role", "input_value": "value",
    "input_checked": "checked", "option_selected": "selected",
}

# Inline event handlers that make an element clickable (HTML has no CDP
# isClickable flag).
CLICK_HANDLER_ATTRS = {"onclick", "onmousedown", "onmouseup"}

# Elements that never have content, so an AX name is not used as their text.
VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "source", "track", "wbr",
}


# --- Labels (rendered, shown, interactible, informative) --------------------

# Tags the browser never renders, whatever their style (noscript while scripts run).
NEVER_RENDERED_TAGS = {"noscript", "template"}

# Tags the browser hides with a default display:none, unless the page sets their display.
DEFAULT_HIDDEN_TAGS = {
    "head", "script", "style", "link", "meta", "base", "title", "datalist",
    "area", "param", "rp", "noembed", "noframes", "basefont",
}

# Table rows and row groups: visibility:collapse hides their cells, whatever the cells' visibility.
TABLE_ROW_TAGS = {"tr", "thead", "tbody", "tfoot"}

# visibility values that hide a node.
HIDDEN_VISIBILITY = ("hidden", "collapse")

# Elements that are controls by themselves (a link only with an href).
INTERACTIVE_TAGS = {"button", "input", "select", "textarea", "option", "label", "summary"}

# ARIA roles of controls.
INTERACTIVE_ROLES = {
    "button", "link", "checkbox", "radio", "tab", "menuitem",
    "menuitemcheckbox", "menuitemradio", "switch", "option",
    "combobox", "slider", "searchbox", "textbox", "spinbutton", "treeitem",
}

# Frames: elements that show another document (or plugin content) in their box.
# A click inside the box reaches that document, not the frame element.
FRAME_TAGS = {"iframe", "frame", "object", "embed"}

# Media elements are content by themselves.
MEDIA_TAGS = {"img", "svg", "video", "canvas", "audio"}

# Attributes that name an element.
LABEL_ATTRS = ("aria-label", "title", "alt", "placeholder")

# Page structure kept even without own text: headings, lists, tables, forms, landmarks.
STRUCTURE_TAGS = {
    "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li", "table", "tr", "th", "td",
    "form", "fieldset", "nav", "main", "header", "footer", "aside", "dialog",
}
STRUCTURE_ROLES = {
    "heading", "list", "listitem", "table", "row", "cell", "columnheader", "rowheader",
    "form", "search", "navigation", "main", "banner", "contentinfo", "complementary",
    "dialog", "alertdialog", "menu", "menubar", "listbox", "tablist", "tree", "grid",
}

# --- Output -----------------------------------------------------------------

# Page attributes written to the output (HtmlBuilder adds data-node-id,
# data-bounds and data-interactible itself). Old svg links use xlink:href.
KEEP_ATTRS = {
    "href", "xlink:href", "src", "alt", "title", "aria-label", "role",
    "type", "name", "placeholder", "value", "action", "checked", "data-visible",
}

# Maximum length of a kept attribute value; longer values are truncated to keep
# script-in-attribute noise out of the dump.
MAX_ATTR_LEN = 120
