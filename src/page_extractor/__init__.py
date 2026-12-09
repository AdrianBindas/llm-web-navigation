"""Page extractor package: builds a pruned page tree from a live browser capture
or from a stored DOM snapshot, HTML and/or AX tree."""

from . import constants
from .html_builder import HtmlBuilder
from .labels import informative, interactible, needed, rendered, shown
from .page_extractor import (
    ExtractionResult,
    OutputConfig,
    OutputWriter,
    PageExtractor,
    pruned_soup,
)
from .page_sources import load_page, merge_ax, tree_from_ax, tree_from_html
from .page_tree import PageTree
from .pruning import Fate, prune
from .snapshot_parser import SnapshotParser

__all__ = [
    "ExtractionResult",
    "Fate",
    "HtmlBuilder",
    "OutputConfig",
    "OutputWriter",
    "PageExtractor",
    "PageTree",
    "SnapshotParser",
    "constants",
    "informative",
    "interactible",
    "load_page",
    "merge_ax",
    "needed",
    "prune",
    "pruned_soup",
    "rendered",
    "shown",
    "tree_from_ax",
    "tree_from_html",
]
