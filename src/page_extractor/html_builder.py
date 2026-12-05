from html import escape

from bs4 import BeautifulSoup

from .constants import (
    DOCUMENT_NODE,
    ELEMENT_NODE,
    TEXT_NODE,
)
from .labels import visibility


class HtmlBuilder:
    """
    Serializes a PageTree into a full HTML tree with no filtering. Every
    element is emitted with a 'data-node-id' attribute holding the node's id
    (so rules can look the node back up and output elements map to the input)
    and, when it has a box, a 'data-bounds' attribute. Filtering happens
    afterwards by running rules over the produced soup.
    """

    def __init__(self, parser):
        self.parser = parser

    def build(self):
        """Return the full, unfiltered HTML string for the page."""
        p = self.parser
        html = self._build(p.root)
        if not html.strip():
            html = "".join(
                self._build(i) for i, par in enumerate(p.parents) if par == -1
            )
        return html

    def to_soup(self):
        """Return a BeautifulSoup of the full, unfiltered tree."""
        return BeautifulSoup(self.build(), "html.parser")

    def _id_and_bounds(self, node_id):
        p = self.parser
        parts = [f'data-node-id="{escape(p.ids[node_id])}"']
        bounds = p.visible_map.get(node_id)
        if bounds is not None:
            x, y, w, h = bounds
            parts.append(f'data-bounds="{x:.0f},{y:.0f},{w:.0f},{h:.0f}"')
        return parts

    def _emit_attrs(self, node_id):
        parts = self._id_and_bounds(node_id)
        for key, val in self.parser.iter_attrs(node_id):
            if key not in ("data-node-id", "data-bounds"):
                parts.append(f'{key}="{escape(val)}"')
        return " " + " ".join(parts)

    def _build(self, node_id):
        p = self.parser
        node_type = p.type_of(node_id)

        if node_type == TEXT_NODE:
            text = p.text_of(node_id).strip()
            # Text known not to be shown is dropped; unknown text stays.
            if not text or visibility(p, node_id) is False:
                return ""
            safe = escape(text, quote=False)
            # Text with its own box is wrapped in a span carrying id and bounds;
            # text without one (HTML inputs) stays plain text of its parent.
            if node_id not in p.visible_map:
                return safe
            return f'<span {" ".join(self._id_and_bounds(node_id))}>{safe}</span>'

        if node_type == DOCUMENT_NODE:
            return "".join(self._build(c) for c in p.children[node_id])

        if node_type == ELEMENT_NODE:
            name = p.tag_of(node_id)
            inner = "".join(self._build(c) for c in p.children[node_id])
            attrs = self._emit_attrs(node_id)
            return f"<{name}{attrs}>{inner}</{name}>"

        return ""
