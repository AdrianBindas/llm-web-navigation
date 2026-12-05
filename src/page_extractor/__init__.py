"""Page extractor package: builds a pruned page tree from a live browser capture
or from a stored DOM snapshot, HTML and/or AX tree."""

from . import constants
from .browser_session import BrowserSession
from .html_builder import HtmlBuilder
from .labels import informativeness, interactibility, visibility
from .modification_rules import (
    KeepAttrs,
    MarkInteractible,
    RemoveInvisible,
    Rule,
    UnwrapUninformative,
)
from .page_extractor import (
    ExtractionResult,
    OutputConfig,
    OutputWriter,
    PageExtractor,
)
from .page_sources import load_page, merge_ax, tree_from_ax, tree_from_html
from .page_tree import PageTree
from .snapshot_parser import SnapshotParser

__all__ = [
    "BrowserSession",
    "ExtractionResult",
    "HtmlBuilder",
    "KeepAttrs",
    "MarkInteractible",
    "OutputConfig",
    "OutputWriter",
    "PageExtractor",
    "PageTree",
    "RemoveInvisible",
    "Rule",
    "SnapshotParser",
    "UnwrapUninformative",
    "constants",
    "informativeness",
    "interactibility",
    "load_page",
    "merge_ax",
    "tree_from_ax",
    "tree_from_html",
    "visibility",
]
