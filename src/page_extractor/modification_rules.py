"""A rule is a callable object: rule(soup, parser) -> BeautifulSoup. Rules edit
the tree in place (and return it). They look up each tag's node in the parser
(a PageTree) via its 'data-node-id' attribute and act on the node's labels
(labels.py). Rules are modular: reorder, remove, or add your own."""

from .constants import KEEP_ATTRS, MAX_ATTR_LEN
from .labels import informativeness, interactibility, visibility


def node_id_of(tag, parser):
    """The parser node index of a soup tag (via its data-node-id), or None."""
    return parser.index_by_id.get(tag.get("data-node-id"))


class Rule:
    """Base class for a tree-editing rule. Subclasses implement __call__."""

    def __call__(self, soup, parser):
        return soup


class RemoveInvisible(Rule):
    """
    Remove every subtree in which nothing is visible: an element that is not
    visible goes once its children are gone and it holds no text. Text that is
    not visible is never written (HtmlBuilder), and unknown visibility is kept.
    """

    def __call__(self, soup, parser):
        for tag in reversed(soup.find_all(True)):
            nid = node_id_of(tag, parser)
            if (nid is not None and visibility(parser, nid) is False
                    and tag.find(True) is None and not tag.get_text(strip=True)):
                tag.decompose()
        return soup


class UnwrapUninformative(Rule):
    """
    Unwrap elements that are certainly neither interactible nor informative;
    their children and text move up to the parent. Unknown is kept.
    """

    def __call__(self, soup, parser):
        for tag in reversed(soup.find_all(True)):
            nid = node_id_of(tag, parser)
            if (nid is not None and interactibility(parser, nid) is False
                    and informativeness(parser, nid) is False):
                tag.unwrap()
        return soup


class MarkInteractible(Rule):
    """Stamp data-interactible="true" on every interactible element."""

    def __call__(self, soup, parser):
        for tag in soup.find_all(True):
            nid = node_id_of(tag, parser)
            if nid is not None and interactibility(parser, nid) is True:
                tag["data-interactible"] = "true"
        return soup


class KeepAttrs(Rule):
    """
    Restrict each element's attributes to the keep set (plus data-node-id and
    data-bounds), and truncate long values to strip script-in-attribute noise.
    """

    def __init__(self, keep_attrs=None, max_attr_len=MAX_ATTR_LEN):
        self.keep_attrs = set(keep_attrs) if keep_attrs is not None else set(KEEP_ATTRS)
        self.max_attr_len = max_attr_len

    def _clean(self, val):
        if isinstance(val, list):
            val = " ".join(val)
        val = " ".join(val.split())
        if len(val) > self.max_attr_len:
            val = val[: self.max_attr_len] + "..."
        return val

    def __call__(self, soup, parser):
        for tag in soup.find_all(True):
            kept = {}
            for key, val in (tag.attrs or {}).items():
                if key in ("data-node-id", "data-bounds") or key in self.keep_attrs:
                    kept[key] = self._clean(val)
            tag.attrs = kept
        return soup
