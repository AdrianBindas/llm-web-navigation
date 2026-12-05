from .constants import ELEMENT_NODE, VIEWPORT


class PageTree:
    """
    A page as a node table that HtmlBuilder and the rules query, filled from a
    DOM snapshot (SnapshotParser), HTML or an AX tree (page_sources).

    Nodes are indexed in document order. ids[i] is the node's public id: the
    dataset's element id where the source has one. It is written to the output
    as data-node-id, so input and pruned trees map to each other.

    Signals per node: tag, attributes, text, box (visible_map, positive size
    only), computed or inline styles (styles_map), click handler
    (clickable_ids) and nodes a source reports as not shown (hidden). The
    labels module turns them into visibility, interactibility and
    informativeness.
    """

    def __init__(self, viewport=None):
        self.viewport = viewport or dict(VIEWPORT)
        self.ids = []
        self.node_types = []
        self.tags = []
        self.texts = []
        self.attrs = []
        self.parents = []
        self.children = []
        self.root = 0
        self.index_by_id = {}
        self.visible_map = {}
        self.styles_map = {}
        self.clickable_ids = set()
        # Every rendered node has a box, so a node without one was not rendered.
        self.layout_complete = False
        # Every click handler and cursor is recorded, so an element without
        # them is not interactible.
        self.handlers_known = False
        # Nodes a source reports as not shown (e.g. left out of the AX tree).
        self.hidden = set()
        # Text nodes without a box of their own: shown where their parent is.
        self.boxless_text = set()

    @property
    def total_nodes(self):
        return len(self.node_types)

    def add_node(self, node_type, parent, tag="", text="", attrs=None, node_id=None):
        """Append a node and return its index. A missing or repeated id becomes 'n<index>'."""
        index = len(self.node_types)
        node_id = None if node_id is None else str(node_id)
        if node_id is None or node_id in self.index_by_id:
            node_id = f"n{index}"
        self.ids.append(node_id)
        self.index_by_id[node_id] = index
        self.node_types.append(node_type)
        self.tags.append(tag)
        self.texts.append(text)
        self.attrs.append(attrs or {})
        self.parents.append(parent)
        self.children.append([])
        if parent == -1:
            self.root = index
        else:
            self.children[parent].append(index)
        return index

    # -- node accessors --

    def tag_of(self, node_id):
        return self.tags[node_id]

    def text_of(self, node_id):
        return self.texts[node_id]

    def type_of(self, node_id):
        return self.node_types[node_id]

    def styles_of(self, node_id):
        """Return the computed-style dict for a node, or {} if none."""
        return self.styles_map.get(node_id) or {}

    def is_clickable(self, node_id):
        """True if the source flagged this node as having a click handler."""
        return node_id in self.clickable_ids

    def iter_attrs(self, node_id):
        """Yield (key, value) pairs for a node's attributes."""
        yield from self.attrs[node_id].items()

    def get_attr(self, node_id, wanted):
        return self.attrs[node_id].get(wanted, "")

    def subtree_text(self, node_id):
        """All text below a node, joined by spaces."""
        parts, stack = [], [node_id]
        while stack:
            node = stack.pop()
            if self.node_types[node] != ELEMENT_NODE and self.texts[node].strip():
                parts.append(self.texts[node].strip())
            stack.extend(reversed(self.children[node]))
        return " ".join(parts)

    def show_selected_options(self):
        """
        A closed <select> shows its selected option, but options have no box
        and are not visible, so the options' text becomes the select's value.
        """
        chosen = {}
        for node in range(self.total_nodes):
            if self.tags[node] != "option" or "selected" not in self.attrs[node]:
                continue
            select = self.parents[node]
            while select != -1 and self.tags[select] != "select":
                select = self.parents[select]
            if select != -1:
                chosen.setdefault(select, []).append(" ".join(self.subtree_text(node).split()))
        for select, texts in chosen.items():
            self.attrs[select]["value"] = ", ".join(texts)

    # -- visibility predicates (structural, not filtering) --

    def is_out_of_viewport(self, node_id):
        bounds = self.visible_map.get(node_id)
        if bounds is None:
            return True
        x, y, w, h = bounds
        vp = self.viewport
        return x + w <= 0 or y + h <= 0 or x >= vp["width"] or y >= vp["height"]

    def is_style_hidden(self, node_id):
        styles = self.styles_map.get(node_id)
        if not styles:
            return False
        if styles.get("display") == "none":
            return True
        if styles.get("visibility") in ("hidden", "collapse"):
            return True
        try:
            if float(styles.get("opacity", "1")) == 0.0:
                return True
        except (ValueError, TypeError):
            pass
        return False
