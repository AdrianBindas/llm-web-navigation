"""Build one PageTree from any combination of a DOM snapshot, HTML and an AX tree.

The tree structure comes from the richest source: DOM snapshot, else HTML,
else AX tree. The AX tree then adds what HTML lacks: which elements are not
shown, and accessible names of controls without a label. A DOM snapshot
already contains everything the HTML has, so HTML is not read next to it.
"""

import json

from bs4 import BeautifulSoup, NavigableString
from bs4.element import PreformattedString

from .constants import (
    AX_ID_ATTR,
    BBOX_ATTR,
    CLICK_HANDLER_ATTRS,
    COMPUTED_STYLE_KEYS,
    DOCUMENT_NODE,
    ELEMENT_ID_ATTRS,
    ELEMENT_NODE,
    INTERACTIVE_ROLES,
    RENAMED_ATTRS,
    TEXT_NODE,
    VOID_TAGS,
)
from .page_tree import PageTree
from .snapshot_parser import SnapshotParser


def load_page(dom=None, html=None, ax=None, viewport=None, computed_style_keys=None):
    """
    Build a PageTree from a DOM snapshot (dict), HTML (str) and/or a WebChain
    AX tree (dict or JSON str). At least one source is required.
    """
    if dom is not None:
        tree = SnapshotParser(dom, viewport, computed_style_keys)
    elif html is not None:
        tree = tree_from_html(html, viewport)
    elif ax is not None:
        tree = tree_from_ax(ax, viewport)
    else:
        raise ValueError("load_page needs a DOM snapshot, HTML or an AX tree")
    if ax is not None:
        merge_ax(tree, ax)
    return tree


def inline_styles(style):
    """The computed-style keys found in an inline style attribute."""
    styles = {}
    for declaration in style.split(";"):
        key, _, value = declaration.partition(":")
        key = key.strip().lower()
        if key in COMPUTED_STYLE_KEYS:
            styles[key] = value.replace("!important", "").strip()
    return styles


def _parse_box(value):
    try:
        x, y, w, h = (float(v) for v in value.split(","))
    except ValueError:
        return None
    return x, y, w, h


def tree_from_html(html, viewport=None):
    """
    Read HTML into a PageTree. Besides standard HTML it reads the dialect of
    Mind2Web pages: text nodes serialized as <text> elements, boxes in
    bounding_box_rect, click handlers in is_clickable and renamed attributes.
    When any element has a box, the layout counts as complete: elements without
    a positive-size box inside the viewport were not shown.
    """
    soup = BeautifulSoup(html, "html.parser")
    tree = PageTree(viewport)
    tree.layout_complete = soup.find(attrs={BBOX_ATTR: True}) is not None
    stack = [(soup, tree.add_node(DOCUMENT_NODE, -1))]
    while stack:
        element, parent = stack.pop()
        added = []
        for child in element.children:
            if isinstance(child, PreformattedString):  # comment, doctype, CDATA
                continue
            if isinstance(child, NavigableString):
                index = tree.add_node(TEXT_NODE, parent, text=str(child))
                tree.boxless_text.add(index)
            elif child.name == "text" and child.find(True) is None:
                _add_element(tree, child, parent, TEXT_NODE)
            else:
                added.append((child, _add_element(tree, child, parent, ELEMENT_NODE)))
        stack.extend(reversed(added))
    tree.show_selected_options()
    return tree


def _add_element(tree, element, parent, node_type):
    """Add a soup element (or a Mind2Web <text> element as a text node) with its signals."""
    attrs = {}
    for key, value in element.attrs.items():
        attrs[RENAMED_ATTRS.get(key, key)] = " ".join(value) if isinstance(value, list) else value
    node_id = next((attrs[a] for a in ELEMENT_ID_ATTRS if a in attrs), None)
    box = _parse_box(attrs.pop(BBOX_ATTR, ""))
    clickable = attrs.pop("is_clickable", "") == "true"
    if node_type == TEXT_NODE:
        index = tree.add_node(TEXT_NODE, parent, text=element.get_text(), node_id=node_id)
    else:
        index = tree.add_node(ELEMENT_NODE, parent, tag=element.name.lower(), attrs=attrs, node_id=node_id)
    if box and box[2] > 0 and box[3] > 0:
        tree.visible_map[index] = box
    if clickable or CLICK_HANDLER_ATTRS & attrs.keys():
        tree.clickable_ids.add(index)
    if attrs.get("style"):
        tree.styles_map[index] = inline_styles(attrs["style"])
    if element.name == "input" and attrs.get("type", "").lower() == "hidden":
        tree.hidden.add(index)
    return index


def _ax_nodes(ax):
    """Yield every node of a WebChain AX tree (dict or JSON string)."""
    stack = [json.loads(ax) if isinstance(ax, str) else ax]
    while stack:
        node = stack.pop()
        if node:
            yield node
            stack.extend(node.get("children") or [])


def _ax_zero_size(node):
    return node.get("offsetWidth") == 0 and node.get("offsetHeight") == 0


def tree_from_ax(ax, viewport=None):
    """
    Read a WebChain AX tree into a PageTree. Each AX node mirrors one HTML
    element (tag in attributes.html_tag). The AX tree has no text nodes, so the
    accessible name of a leaf element stands in for its text.
    """
    root = json.loads(ax) if isinstance(ax, str) else ax
    tree = PageTree(viewport)
    stack = [(root, tree.add_node(DOCUMENT_NODE, -1))]
    while stack:
        node, parent = stack.pop()
        attrs = dict(node.get("attributes") or {})
        tag = attrs.pop("html_tag", "div").lower()
        index = tree.add_node(ELEMENT_NODE, parent, tag=tag, attrs=attrs, node_id=attrs.get(AX_ID_ATTR))
        if attrs.get("style"):
            tree.styles_map[index] = inline_styles(attrs["style"])
        children = [c for c in node.get("children") or [] if c]
        name = (node.get("name") or "").strip()
        if not children and name and tag not in VOID_TAGS:
            tree.boxless_text.add(tree.add_node(TEXT_NODE, index, text=name))
        stack.extend((child, index) for child in reversed(children))
    return tree


def merge_ax(tree, ax):
    """
    Add WebChain AX signals to a tree whose elements carry data-imean-axt-id:
      - an element left out of the AX tree, or with zero offset size, is hidden;
      - a control (interactive AX role) without aria-label gets its accessible
        name as aria-label, unless its own text already contains the name.
    WebChain captured the AX tree before the HTML, numbering elements in the
    order they appeared. An element numbered above every AX node was added in
    between, so the AX tree says nothing about it. Such elements, and elements
    without the id attribute, are left unchanged.
    """
    nodes = {
        (node.get("attributes") or {}).get(AX_ID_ATTR): node
        for node in _ax_nodes(ax)
    }
    newest = max((int(key) for key in nodes if key and key.isdigit()), default=-1)
    for index in range(tree.total_nodes):
        key = tree.attrs[index].get(AX_ID_ATTR)
        if tree.node_types[index] != ELEMENT_NODE or key is None:
            continue
        node = nodes.get(key)
        if node is None and key.isdigit() and int(key) > newest:
            continue
        if node is None or _ax_zero_size(node):
            tree.hidden.add(index)
            continue
        name = " ".join((node.get("name") or "").split())
        if (
            name
            and node.get("role") in INTERACTIVE_ROLES
            and "aria-label" not in tree.attrs[index]
            and name not in " ".join(tree.subtree_text(index).split())
        ):
            tree.attrs[index]["aria-label"] = name
