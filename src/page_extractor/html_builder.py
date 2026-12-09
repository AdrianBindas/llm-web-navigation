from bs4 import BeautifulSoup, NavigableString

from .constants import DOCUMENT_NODE, ELEMENT_NODE, KEEP_ATTRS, MAX_ATTR_LEN, TEXT_NODE
from .labels import interactible
from .pruning import Fate

# Fates that write the whole tree: a document is not an element, so only its content is written.
UNPRUNED = {ELEMENT_NODE: Fate.KEPT, TEXT_NODE: Fate.KEPT, DOCUMENT_NODE: Fate.NOT_NEEDED}


class HtmlBuilder:
    """
    Writes a PageTree as HTML. Given the fate of each node (pruning.prune), it
    writes the pruned tree: only kept elements, so every output element is an
    input element. Each one carries:
      - data-node-id: the node's id, which maps it back to the input;
      - data-bounds="x,y,w,h": its box, when it has one with area;
      - data-interactible="true": when it is interactible;
      - the page attributes in KEEP_ATTRS, values cut to MAX_ATTR_LEN.
    Without fates it writes the whole tree, with data-node-id, data-bounds and
    every page attribute (e.g. to match CSS selectors against an AX tree).
    """

    def __init__(self, tree, fates=None):
        self.tree = tree
        self.fates = fates

    def build(self):
        """The tree as an HTML string."""
        return str(self.to_soup())

    def to_soup(self):
        """The tree as a BeautifulSoup."""
        soup = BeautifulSoup("", "html.parser")
        for node in range(self.tree.total_nodes):
            if self.tree.parents[node] == -1:
                self._write(soup, soup, node)
        return soup

    def _write(self, soup, parent, node):
        """Append a node's kept content to `parent`."""
        tree = self.tree
        if self.fates is not None:
            fate = self.fates[node]
        else:
            fate = UNPRUNED.get(tree.node_types[node], Fate.NOT_RENDERED)
        if fate in (Fate.NOT_RENDERED, Fate.NOT_SHOWN):
            return
        if tree.node_types[node] == TEXT_NODE:
            # Each text node stays a separate string, as in the page.
            text = tree.texts[node].strip()
            if text:
                parent.append(NavigableString(text))
            return
        if fate is Fate.KEPT:
            element = soup.new_tag(tree.tags[node], attrs=self._attrs(node))
            parent.append(element)
            parent = element
        for child in tree.children[node]:
            self._write(soup, parent, child)

    def _attrs(self, node):
        tree = self.tree
        attrs = {"data-node-id": tree.ids[node]}
        if node in tree.visible_map:
            attrs["data-bounds"] = ",".join(f"{value:.0f}" for value in tree.visible_map[node])
        if self.fates is None:
            attrs.update((key, value) for key, value in tree.attrs[node].items()
                         if key not in ("data-node-id", "data-bounds"))
            return attrs
        if interactible(tree, node):
            attrs["data-interactible"] = "true"
        for key, value in tree.attrs[node].items():
            if key in KEEP_ATTRS:
                attrs[key] = _clean(value)
        return attrs


def _clean(value):
    """Collapse whitespace and cut long values (script-in-attribute noise)."""
    value = " ".join(value.split())
    return value[:MAX_ATTR_LEN] + "..." if len(value) > MAX_ATTR_LEN else value
