"""Module-level constants for the page extractor pipeline."""

from pathlib import Path

# Repo root, resolved from this file's location (src/page_extractor/constants.py),
# so output paths do not depend on the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Default output locations, anchored to the project root.
OUTPUT_DIR = PROJECT_ROOT
IMAGES_DIR = PROJECT_ROOT / "images"

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

# --- Parser-level constants ------------------------------------------------
# These describe how to read the snapshot, not what to filter.

# Computed styles requested from the snapshot. Must match the set passed to
# DOMSnapshot.captureSnapshot. The styles map is resolved by key name.
COMPUTED_STYLE_KEYS = ["display", "visibility", "opacity", "cursor", "background-image"]

VIEWPORT = {"width": 1280, "height": 800}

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
# Mind2Web (every element) and by the WebLINX import (rendered elements only).
BBOX_ATTR = "bounding_box_rect"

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


# --- Labels (visibility, interactibility, informativeness) ------------------

# Tags the browser never renders; their subtree is not visible.
NOT_RENDERED_TAGS = {"head", "script", "style", "link", "meta", "noscript", "template", "base"}

# Elements that are controls by themselves (a link only with an href).
INTERACTIVE_TAGS = {"button", "input", "select", "textarea", "option", "label", "summary"}

# ARIA roles of controls.
INTERACTIVE_ROLES = {
    "button", "link", "checkbox", "radio", "tab", "menuitem",
    "menuitemcheckbox", "menuitemradio", "switch", "option",
    "combobox", "slider", "searchbox", "textbox", "spinbutton", "treeitem",
}

# Embedded documents: the frame element itself is neither clicked nor content.
FRAME_TAGS = {"iframe", "frame", "object", "embed", "applet"}

# Media elements are content by themselves; the parts of an svg drawing belong to it.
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

# Attributes that keep meaningful information.
KEEP_ATTRS = {
    "href", "src", "alt", "title", "aria-label", "role",
    "type", "name", "placeholder", "value", "action", "checked",
    "data-visible", "data-bounds", "data-interactible",
}

# Maximum length of a kept attribute value; longer values are truncated to keep
# script-in-attribute noise out of the dump.
MAX_ATTR_LEN = 120
