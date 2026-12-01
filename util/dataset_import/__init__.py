"""Download offline web-navigation datasets and convert them to the project's
single-turn and multi-turn format (see :mod:`dataset_import.common`).
"""

from . import mind2web, webchain

DATASETS = {"multimodal-mind2web": mind2web, "webchain": webchain}

__all__ = ["DATASETS", "mind2web", "webchain"]
