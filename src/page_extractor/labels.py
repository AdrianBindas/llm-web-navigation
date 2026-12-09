"""
Labels of a PageTree node, each True, False or None (the input cannot tell).
Pruning (pruning.py) asks three questions with them:

1. rendered: does the browser draw the node's subtree at all?
2. shown: does the node itself appear on the screenshot?
3. needed: is the element interactible (it reacts to the user by itself) or
   informative (it carries meaning by itself)?

The rules are explained in docs/page-extractor-spec.md.
"""

from .constants import (
    DEFAULT_HIDDEN_TAGS,
    DOCUMENT_NODE,
    ELEMENT_NODE,
    FRAME_TAGS,
    HIDDEN_VISIBILITY,
    INTERACTIVE_ROLES,
    INTERACTIVE_TAGS,
    LABEL_ATTRS,
    MEDIA_TAGS,
    NEVER_RENDERED_TAGS,
    STRUCTURE_ROLES,
    STRUCTURE_TAGS,
    TABLE_ROW_TAGS,
    TEXT_NODE,
)

# --- 1. Rendered -------------------------------------------------------------


def rendered(tree, node):
    """
    Whether the browser draws the node's subtree at all. Not when the node or
    an ancestor hides everything below it, whatever the descendants' styles.
    Only elements and text are drawn, not comments or doctypes.
    """
    if tree.node_types[node] not in (ELEMENT_NODE, TEXT_NODE, DOCUMENT_NODE):
        return False
    # The walk passes from a frame's document to the frame: a frame that is
    # not drawn hides its document too.
    while node != -1:
        if _hidden_by_parent(tree, node) or _hides_subtree(tree, node):
            return False
        node = tree.parents[node]
    return True


def _hidden_by_parent(tree, node):
    """
    The parent does not draw this part of its content: a closed <details>
    shows only its first <summary>, and hidden="until-found" none of its
    content.
    """
    parent = tree.parents[node]
    if parent == -1:
        return False
    tag, attrs = tree.tags[parent], tree.attrs[parent]
    if attrs.get("hidden", "").lower() == "until-found":
        return True
    if tag != "details" or "open" in attrs:
        return False
    summary = next((child for child in tree.children[parent] if tree.tags[child] == "summary"), None)
    return node != summary


def _hides_subtree(tree, node):
    """The element hides itself and everything below it."""
    if tree.node_types[node] != ELEMENT_NODE:
        return False
    tag, attrs, styles = tree.tags[node], tree.attrs[node], tree.styles_of(node)
    if (
        tag in NEVER_RENDERED_TAGS
        or (tag == "input" and attrs.get("type", "").lower() == "hidden")
        or styles.get("display") == "none"
        # Opacity applies to the element's box and everything painted in it;
        # a display:contents element has no box.
        or (_opacity(styles) == 0 and styles.get("display") != "contents")
        or (tag in TABLE_ROW_TAGS and styles.get("visibility") == "collapse")
    ):
        return True
    # The browser's default display:none, which any display set by the page
    # overrides. A complete layout shows its effect already (such nodes have no
    # box), and a box with area shows the page made the element render.
    if tree.layout_complete or "display" in styles or node in tree.visible_map:
        return False
    return (
        tag in DEFAULT_HIDDEN_TAGS
        or ("hidden" in attrs and attrs["hidden"].lower() != "until-found")
        or (tag == "dialog" and "open" not in attrs)
    )


def _opacity(styles):
    value = styles.get("opacity", "1")
    try:
        return float(value[:-1]) / 100 if value.endswith("%") else float(value)
    except ValueError:
        return 1.0


# --- 2. Shown ----------------------------------------------------------------


def shown(tree, node):
    """
    Whether the node itself appears on the screenshot; its descendants are
    judged on their own. Not when its inherited visibility hides it. Otherwise
    its box decides: shown when it overlaps the viewport, not shown outside it
    or without area. Without a box it is not shown with complete layout (DOM
    snapshot) or when every element in the viewport has a box (WebLINX), and
    unknown otherwise. Text without its own box is drawn where its parent's box
    is. A parent box without area decides nothing, as text can overflow it; a
    parent off screen hides it.
    """
    if _inherited(tree, node, "visibility") in HIDDEN_VISIBILITY:
        return False
    if node in tree.boxless_text:
        parent = tree.parents[node]
        if parent in tree.visible_map:
            return not tree.is_out_of_viewport(parent)
        return False if tree.viewport_complete and parent not in tree.zero_size else None
    if node in tree.visible_map:
        return not tree.is_out_of_viewport(node)
    if node in tree.zero_size or tree.layout_complete or tree.viewport_complete:
        return False
    return None


def _inherited(tree, node, key):
    """
    The value of an inherited style: that of the nearest node, itself included,
    that sets it. Styles are inherited within a document, not into the
    document of a frame.
    """
    while node != -1 and tree.node_types[node] != DOCUMENT_NODE:
        value = tree.styles_of(node).get(key)
        if value:
            return value
        node = tree.parents[node]
    return None


# --- 3. Interactive + informative ---------------------------------------------------------------


def needed(tree, node):
    """Whether the agent needs the element itself: it is interactible or informative."""
    reacts, means = interactible(tree, node), informative(tree, node)
    if reacts or means:
        return True
    # informative is never unknown.
    return None if reacts is None else False


def interactible(tree, node):
    """
    Whether the element reacts to the user by itself: a control (a link with
    href, a button, form field, option, label, summary), an interactive ARIA
    role, tabindex >= 0, contenteditable, its own click handler, or a pointer
    cursor that starts at the element (the cursor it inherits is another).
    Otherwise not when the input records click handlers and cursors (DOM
    snapshot), and unknown when it does not.

    Text is never interactible, and neither is a part of an svg drawing
    without one of these signals. A click in a frame's box reaches the
    document shown there, not the frame element: a frame is not interactible
    itself when a DOM snapshot attaches that document below it, and unknown
    otherwise.
    """
    if tree.node_types[node] != ELEMENT_NODE:
        return False
    tag, attrs = tree.tags[node], tree.attrs[node]
    if tag in FRAME_TAGS:
        return False if _has_document(tree, node) else None
    if (
        tag in INTERACTIVE_TAGS
        or (tag == "a" and ("href" in attrs or "xlink:href" in attrs))
        or attrs.get("role", "").lower() in INTERACTIVE_ROLES
        or _focusable(attrs.get("tabindex"))
        or attrs.get("contenteditable", "false").lower() != "false"
        or tree.is_clickable(node)
        or (tree.styles_of(node).get("cursor") == "pointer"
            and _inherited(tree, tree.parents[node], "cursor") != "pointer")
    ):
        return True
    return False if tree.handlers_known or _in_drawing(tree, node) else None


def informative(tree, node):
    """
    Whether the element itself carries meaning: media (img, svg, video,
    canvas, audio), a label (aria-label, title, alt, placeholder), page
    structure (headings, lists, tables, forms, landmarks and their roles), a
    background image, or own text that is not known to be hidden. Never
    unknown: every input gives enough to decide.

    Not informative: an aria-hidden element, which the page marks as
    decoration (this outranks every reason above); text, which is content of
    its element; and a part of an svg drawing, which forms one picture with it.
    """
    if tree.node_types[node] != ELEMENT_NODE or _in_drawing(tree, node):
        return False
    tag, attrs = tree.tags[node], tree.attrs[node]
    if attrs.get("aria-hidden", "").lower() == "true":
        return False
    if tag in MEDIA_TAGS or tag in STRUCTURE_TAGS or attrs.get("role", "").lower() in STRUCTURE_ROLES:
        return True
    if any(attrs.get(key, "").strip() for key in LABEL_ATTRS):
        return True
    if tree.styles_of(node).get("background-image", "") not in ("", "none"):
        return True
    return any(
        tree.node_types[child] == TEXT_NODE and tree.texts[child].strip()
        and rendered(tree, child) and shown(tree, child) is not False
        for child in tree.children[node]
    )


def _in_drawing(tree, node):
    """Whether the node is a part of an svg drawing: below an <svg>, and not in the HTML of a <foreignObject>."""
    node = tree.parents[node]
    while node != -1 and tree.node_types[node] != DOCUMENT_NODE:
        if tree.tags[node] == "foreignobject":
            return False
        if tree.tags[node] == "svg":
            return True
        node = tree.parents[node]
    return False


def _has_document(tree, node):
    """Whether a DOM snapshot attached the frame's document below it."""
    return any(tree.node_types[child] == DOCUMENT_NODE for child in tree.children[node])


def _focusable(tabindex):
    try:
        return tabindex is not None and int(tabindex) >= 0
    except ValueError:
        return False
