"""
Pruning decides the fate of every node of a PageTree with three questions
(labels.py), going from the leaves up:

1. Is the subtree rendered? If not, the node is deleted with its subtree.
2. Is the node itself shown? If not, it is dropped unless kept content is
   inside it.
3. Is the element needed? If not, it is unwrapped: its kept content takes its
   place in the parent.

Text is content of its element, so only questions 1 and 2 apply to it. Only
a certain no changes the tree: an unknown label keeps the node.
"""

from enum import Enum

from .constants import DOCUMENT_NODE, TEXT_NODE
from .labels import needed, rendered, shown


class Fate(Enum):
    KEPT = "kept"
    NOT_RENDERED = "not rendered"  # deleted with its subtree
    NOT_SHOWN = "not shown"        # dropped: nothing of its own on the screenshot, nothing kept inside
    NOT_NEEDED = "not needed"      # unwrapped: its kept content moves to its parent


def prune(tree):
    """The fate of every node, indexed like the tree's nodes."""
    fates = [Fate.NOT_RENDERED] * tree.total_nodes
    for node in range(tree.total_nodes):
        if tree.parents[node] == -1:
            _decide(tree, node, fates)
    return fates


def _decide(tree, node, fates):
    """Decide the fates of a node's subtree; return whether anything in it is kept."""
    if not rendered(tree, node):
        return False  # the whole subtree stays NOT_RENDERED
    if tree.node_types[node] == TEXT_NODE:
        # Text without visible characters shows nothing.
        kept = bool(tree.texts[node].strip()) and shown(tree, node) is not False
        fates[node] = Fate.KEPT if kept else Fate.NOT_SHOWN
        return kept
    holds_content = False
    for child in tree.children[node]:
        holds_content |= _decide(tree, child, fates)
    if tree.node_types[node] == DOCUMENT_NODE:
        # A document is not an element: its content takes its place.
        fates[node] = Fate.NOT_NEEDED
        return holds_content
    if shown(tree, node) is False and not holds_content:
        fates[node] = Fate.NOT_SHOWN
        return False
    if needed(tree, node) is False:
        fates[node] = Fate.NOT_NEEDED
        return holds_content
    fates[node] = Fate.KEPT
    return True
