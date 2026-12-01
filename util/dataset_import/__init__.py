"""Download offline web-navigation datasets and convert them to the project's
single-turn and multi-turn format (see :mod:`dataset_import.common`).
"""

from . import mind2web, webchain, weblinx

DATASETS = {"multimodal-mind2web": mind2web, "webchain": webchain, "weblinx": weblinx}

__all__ = ["DATASETS", "mind2web", "webchain", "weblinx"]
