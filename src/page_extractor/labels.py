"""
Three labels of a PageTree node, each True, False or None (the sources cannot tell):

- visibility: is the node shown on the screenshot?
- interactibility: does the element react to the user by itself?
- informativeness: does the element itself carry meaning?

Pruning (modification_rules) removes subtrees in which nothing is visible and
unwraps elements that are neither interactible nor informative.
"""

from .constants import (
    ELEMENT_NODE,
    FRAME_TAGS,
    INTERACTIVE_ROLES,
    INTERACTIVE_TAGS,
    LABEL_ATTRS,
    MEDIA_TAGS,
    NOT_RENDERED_TAGS,
    STRUCTURE_ROLES,
    STRUCTURE_TAGS,
    TEXT_NODE,
)


def visibility(tree, node):
    """
    With complete layout (DOM snapshot, HTML with boxes) a node is visible when
    it has a box inside the viewport and its style does not hide it. Without
    layout it is not visible when it or an ancestor hides its subtree, and
    unknown otherwise. Text without its own box follows its parent.
    """
    if node in tree.boxless_text:
        return visibility(tree, tree.parents[node])
    if tree.layout_complete:
        return not (node in tree.hidden or tree.is_out_of_viewport(node) or tree.is_style_hidden(node))
    while node != -1:
        if _hides_subtree(tree, node):
            return False
        node = tree.parents[node]
    return None


def _hides_subtree(tree, node):
    """A never-rendered tag, display:none / visibility:hidden / opacity:0, the hidden
    attribute, or a source saying the node is not shown (AX tree, hidden input)."""
    return (tree.tags[node] in NOT_RENDERED_TAGS or node in tree.hidden
            or tree.is_style_hidden(node) or "hidden" in tree.attrs[node])


def interactibility(tree, node):
    """
    True for a control (a link with href, a button, form field, option, label,
    summary), an interactive ARIA role, tabindex >= 0, contenteditable, an own
    click handler, or a pointer cursor that starts at the element (its parent
    has another one). Otherwise False when the source records click handlers
    and cursors (DOM snapshot), else unknown. Text, parts of an svg drawing and
    frames are never interactible themselves.
    """
    if tree.node_types[node] != ELEMENT_NODE or _in_svg(tree, node) or tree.tags[node] in FRAME_TAGS:
        return False
    tag, attrs = tree.tags[node], tree.attrs[node]
    if (
        tag in INTERACTIVE_TAGS
        or (tag == "a" and "href" in attrs)
        or attrs.get("role", "").lower() in INTERACTIVE_ROLES
        or _focusable(attrs.get("tabindex"))
        or attrs.get("contenteditable", "false").lower() != "false"
        or tree.is_clickable(node)
        or (tree.styles_of(node).get("cursor") == "pointer"
            and tree.styles_of(tree.parents[node]).get("cursor") != "pointer")
    ):
        return True
    return False if tree.handlers_known else None


def informativeness(tree, node):
    """
    True for media (img, svg, video, canvas, audio), a label (aria-label, title, alt, placeholder), page
    structure (headings, lists, tables, forms, landmarks), a background image
    or own visible text. aria-hidden elements are decoration. Text and parts of
    an svg drawing count as content of their parent, not on their own. Every
    source gives enough to decide, so this is never unknown.
    """
    if tree.node_types[node] != ELEMENT_NODE or _in_svg(tree, node) or tree.tags[node] in FRAME_TAGS:
        return False
    tag, attrs = tree.tags[node], tree.attrs[node]
    if attrs.get("aria-hidden") == "true":
        return False
    if tag in MEDIA_TAGS or tag in STRUCTURE_TAGS or attrs.get("role", "").lower() in STRUCTURE_ROLES:
        return True
    if any(attrs.get(key, "").strip() for key in LABEL_ATTRS):
        return True
    if tree.styles_of(node).get("background-image", "") not in ("", "none"):
        return True
    return any(
        tree.node_types[child] == TEXT_NODE and tree.texts[child].strip()
        and visibility(tree, child) is not False
        for child in tree.children[node]
    )


def _in_svg(tree, node):
    """Whether the node is part of an svg drawing (below an <svg> element)."""
    node = tree.parents[node]
    while node != -1:
        if tree.tags[node] == "svg":
            return True
        node = tree.parents[node]
    return False


def _focusable(tabindex):
    try:
        return tabindex is not None and int(tabindex) >= 0
    except ValueError:
        return False
