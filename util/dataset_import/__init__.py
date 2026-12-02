"""Download offline web-navigation datasets and convert them to the project's
single-turn and multi-turn format (see :mod:`dataset_import.common`).
"""

from . import aguvis, mind2web, webchain, weblinx

DATASETS = {"aguvis": aguvis, "multimodal-mind2web": mind2web, "webchain": webchain, "weblinx": weblinx}

__all__ = ["DATASETS", "aguvis", "mind2web", "webchain", "weblinx"]
