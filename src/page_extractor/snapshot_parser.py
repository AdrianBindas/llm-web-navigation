import logging

from .constants import COMPUTED_STYLE_KEYS
from .page_tree import PageTree

logger = logging.getLogger(__name__)


class SnapshotParser(PageTree):
    """
    Reads a single CDP DOMSnapshot.captureSnapshot result into a PageTree:
    node table, layout bounds and computed styles. Every rendered node has a
    layout box, so the layout is complete. Node ids are CDP backendNodeIds
    (the ids Mind2Web uses), or node indices when the snapshot has none.
    """

    def __init__(self, snapshot, viewport=None, computed_style_keys=None):
        super().__init__(viewport)
        self.snapshot = snapshot
        self.computed_style_keys = computed_style_keys or list(COMPUTED_STYLE_KEYS)
        self.layout_complete = True
        self.handlers_known = True

        doc = snapshot["documents"][0]
        nodes = doc["nodes"]
        self.strings = snapshot["strings"]
        backend_ids = nodes.get("backendNodeId")
        attributes = nodes.get("attributes", [])
        for i, parent in enumerate(nodes["parentIndex"]):
            flat = attributes[i] if attributes else []
            attrs = {
                self.strings[flat[j]]: self.strings[flat[j + 1]]
                for j in range(0, len(flat) - 1, 2)
            }
            self.add_node(
                nodes["nodeType"][i],
                parent,
                tag=self.get_string(nodes["nodeName"][i]).lower(),
                text=self.get_string(nodes["nodeValue"][i]),
                attrs=attrs,
                node_id=backend_ids[i] if backend_ids else i,
            )
        self.clickable_ids = self._build_clickable_ids(nodes)
        self.visible_map = self._build_visible_map()
        self.styles_map = self._build_styles_map()

    # -- construction helpers --

    @staticmethod
    def _build_clickable_ids(nodes):
        """
        Node ids CDP flagged as having a click handler. 'isClickable' is a CDP
        rare-boolean: {'index': [...]} listing clickable node indices. Returns an
        empty set if absent.
        """
        clickable = nodes.get("isClickable")
        if isinstance(clickable, dict):
            return set(clickable.get("index", []))
        if isinstance(clickable, list):
            return {i for i, v in enumerate(clickable) if v}
        return set()

    def _build_visible_map(self):
        """Map node_id -> (x, y, w, h) for nodes with positive-size layout bounds."""
        doc = self.snapshot["documents"][0]
        layout = doc.get("layout", {})
        node_indices = layout.get("nodeIndex", [])
        bounds = layout.get("bounds", [])
        if len(bounds) != len(node_indices):
            logger.warning("Node bounding might not have been determined correctly.")
        visible = {}
        for i, node_id in enumerate(node_indices):
            x, y, w, h = bounds[i]
            if w > 0 and h > 0:
                visible[node_id] = (x, y, w, h)
        return visible

    def _build_styles_map(self):
        """
        Map node_id -> {style_key: value} from layout.styles (parallel to
        layout.nodeIndex). Reads the layout array directly; does not depend on
        the optional nodes.computedStyles array.
        """
        doc = self.snapshot["documents"][0]
        layout = doc.get("layout", {})
        node_indices = layout.get("nodeIndex", [])
        layout_styles = layout.get("styles", [])
        if not layout_styles:
            logger.warning(
                "Snapshot layout has no styles; computed-style signals "
                "(visibility, cursor, background-image) will be unavailable."
            )
            return {}
        keys = self.computed_style_keys
        key_count = len(keys)
        result = {}
        for i, node_id in enumerate(node_indices):
            if i >= len(layout_styles):
                break
            style_vals = layout_styles[i]
            if len(style_vals) < key_count:
                continue
            result[node_id] = {
                keys[j]: (self.strings[v] if v != -1 else "")
                for j, v in enumerate(style_vals[:key_count])
            }
        return result

    def get_string(self, idx):
        return "" if idx == -1 else self.strings[idx]
