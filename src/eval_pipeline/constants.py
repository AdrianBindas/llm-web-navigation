"""Module-level constants for the action-predictor evaluation pipeline.

Status categories classify the outcome of a single (website x instruction)
evaluation. ``STATUS_OK`` is the success case; the rest are the error
categories tallied in the run summary (see :mod:`eval_pipeline.models`).
"""

from pathlib import Path

# Repo root, resolved from this file's location
# (src/eval_pipeline/constants.py), so output paths do not depend on the
# current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Default dataset: one-step natural-language actions per website.
DEFAULT_SOURCE_PATH = PROJECT_ROOT / "data" / "websites_with_one_step_actions.json"

# Default output root; per-run timestamped dirs and the shared extraction cache
# live under here.
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results"

# Shared extraction cache directory name (under the output root). Reused across
# runs so a site is only fetched once unless force_refresh is set.
CACHE_DIR_NAME = "_cache"

# --- Outcome status categories ---------------------------------------------

# Success: the page was extracted and the predictor returned a valid Action.
STATUS_OK = "ok"

# The browser timed out while loading/extracting the page.
STATUS_EXTRACTION_TIMEOUT = "extraction_timeout"

# Any other failure during extraction (navigation, parsing, browser crash...).
STATUS_EXTRACTION_ERROR = "extraction_error"

# The page was extracted but yielded no interactible candidates, so an
# element-targeting prediction is not meaningful.
STATUS_EMPTY_CANDIDATES = "empty_candidates"

# The model produced output that could not be parsed into a valid Action
# (ActionParseError).
STATUS_UNPARSEABLE_OUTPUT = "unparseable_output"

# Any other failure raised by the decision model / predictor.
STATUS_PREDICTOR_ERROR = "predictor_error"

# All error categories (everything except STATUS_OK), in a stable order.
ERROR_STATUSES = (
    STATUS_EXTRACTION_TIMEOUT,
    STATUS_EXTRACTION_ERROR,
    STATUS_EMPTY_CANDIDATES,
    STATUS_UNPARSEABLE_OUTPUT,
    STATUS_PREDICTOR_ERROR,
)

# Every valid status, in a stable order (success first).
ALL_STATUSES = (STATUS_OK, *ERROR_STATUSES)
