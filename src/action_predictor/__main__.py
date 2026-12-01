"""Predict the next browser action for a task on a page extracted by
page_extractor. Prints the action as JSON.

    uv run action-predictor playwright_soup.txt "Search for cats"
    uv run action-predictor playwright_soup.txt "Search for cats" --model openrouter

The openrouter model needs OPENROUTER_API set (e.g. in a .env file).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from .action_predictor import ActionPredictor
from .decision_models import OpenRouterModel, QwenModel, RandomModel

MODELS = ("random", "openrouter", "qwen")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("html", type=Path, help="Pseudo-HTML file written by page_extractor.")
    parser.add_argument("task", help="Natural language description of the action.")
    parser.add_argument("--model", choices=MODELS, default="random",
                        help="Decision model backend (default: random).")
    parser.add_argument("--model-name", default=None,
                        help="Model id for openrouter or qwen (default: the backend's default).")
    parser.add_argument("--seed", type=int, default=None, help="Seed for the random model.")
    return parser


def build_model(args: argparse.Namespace):
    if args.model == "random":
        return RandomModel(seed=args.seed)
    model_class = OpenRouterModel if args.model == "openrouter" else QwenModel
    return model_class(args.model_name) if args.model_name else model_class()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    pseudo_html = args.html.read_text(encoding="utf-8")
    action = ActionPredictor(model=build_model(args)).predict(pseudo_html, args.task)
    print(json.dumps(dataclasses.asdict(action), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    main()
