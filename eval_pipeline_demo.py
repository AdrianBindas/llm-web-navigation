"""
Demo / CLI: evaluate an action predictor over the websites in ``data/``.

For each website in the source dataset, the pipeline extracts the page via the
``page_extractor`` (caching artifacts under ``results/_cache/<slug>/``), then
runs each of the site's natural-language instructions through an
``ActionPredictor`` and records the predicted action. Results, a config
snapshot, and summary statistics (including a breakdown of error categories)
are written to a fresh timestamped directory under ``results/``.

By default it uses the dependency-free ``RandomModel`` backend (no model
download, no network) over the one-step-actions dataset. Examples:

    python eval_pipeline_demo.py                     # all sites, RandomModel
    python eval_pipeline_demo.py --max-sites 3       # quick smoke run
    python eval_pipeline_demo.py --model openrouter  # hosted LLM (needs key)
    python eval_pipeline_demo.py --force-refresh     # ignore extraction cache
"""

from __future__ import annotations

import argparse
import logging
import sys

from eval_pipeline import (
    CachedExtractor,
    JsonDataSource,
    Pipeline,
    PipelineConfig,
)
from eval_pipeline.constants import DEFAULT_SOURCE_PATH

# The extractor output / instructions can contain non-ASCII text (e.g. CJK);
# make sure printing does not fail on a non-UTF-8 console (common on Windows).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _build_model(model_name: str):
    """Build the chosen decision-model *instance* and a human-readable label.

    The model is constructed eagerly here (fail-fast): a missing OpenRouter key
    or an unavailable Qwen checkpoint raises now, before any extraction. The
    returned instance is reused across the whole run.
    """
    name = model_name.lower()

    if name == "random":
        from action_predictor import RandomModel

        return RandomModel(seed=0), "RandomModel(seed=0)"

    if name == "openrouter":
        from action_predictor import OpenRouterModel

        # Resolves the API key lazily from OPENROUTER_API / .env.
        return OpenRouterModel(), "OpenRouterModel"

    if name == "qwen":
        from action_predictor import QwenModel

        return QwenModel(), "QwenModel"

    raise ValueError(f"Unknown model {model_name!r}; choose random, openrouter, or qwen.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--source", default=str(DEFAULT_SOURCE_PATH),
        help="Path to the website-actions JSON dataset.",
    )
    parser.add_argument(
        "--max-sites", type=int, default=None,
        help="Evaluate only the first N sites (default: all).",
    )
    parser.add_argument(
        "--model", default="random", choices=["random", "openrouter", "qwen"],
        help="Decision-model backend (default: random).",
    )
    parser.add_argument(
        "--force-refresh", action="store_true",
        help="Ignore the extraction cache and re-fetch every site.",
    )
    parser.add_argument(
        "--headful", action="store_true",
        help="Run the browser with a visible window (default: headless).",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Abort on the first error instead of recording and continuing.",
    )
    parser.add_argument(
        "--output-root", default=None,
        help="Root dir for timestamped run output (default: results/).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        help="Logging level (e.g. DEBUG, INFO, WARNING).",
    )
    return parser


def _extractor_factory(headless: bool):
    """Build a PageExtractor factory with the chosen headless setting."""
    def factory():
        from page_extractor import PageExtractor

        return PageExtractor(browser_kwargs={"headless": headless})
    return factory


def _print_summary(summary, run_dir) -> None:
    print(f"\nEvaluated {summary.total} (website x instruction) pair(s).")
    print("Status counts:")
    for status, count in sorted(summary.counts_by_status.items()):
        print(f"  {status:>20}: {count}")
    if summary.error_breakdown:
        print("Error breakdown (most common first):")
        for status, count in summary.error_breakdown.items():
            print(f"  {status:>20}: {count}")
    else:
        print("No errors recorded.")

    if summary.timing:
        print("Timing (seconds):")
        for name in ("extraction", "prediction"):
            stats = summary.timing.get(name)
            if stats is None or stats.count == 0:
                print(f"  {name:>12}: (no measurements)")
                continue
            label = "live sites" if name == "extraction" else "predictions"
            print(
                f"  {name:>12}: n={stats.count} ({label}) "
                f"total={stats.total} mean={stats.mean} "
                f"min={stats.min} max={stats.max}"
            )

    print(f"\nResults written to: {run_dir}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )

    model, model_desc = _build_model(args.model)
    source = JsonDataSource(args.source, max_sites=args.max_sites)
    extraction_provider = CachedExtractor(
        extractor_factory=_extractor_factory(headless=not args.headful),
        force_refresh=args.force_refresh,
    )

    config = PipelineConfig(
        source=source,
        extraction_provider=extraction_provider,
        model=model,
        output_root=args.output_root,
        strict=args.strict,
        config_metadata={
            "model": model_desc,
            "source": args.source,
            "max_sites": args.max_sites,
            "force_refresh": args.force_refresh,
            "headless": not args.headful,
        },
    )

    pipeline = Pipeline(config)
    summary = pipeline.run()
    _print_summary(summary, pipeline.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
