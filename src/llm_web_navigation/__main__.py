"""Control a website with a local LLM.

    uv run browser-server --headed
    uv run web-navigation
    uv run web-navigation --config configs/web_navigation.yaml --url https://www.wikipedia.org
"""

import argparse
import logging
from pathlib import Path

import yaml

from .agent import Agent
from .browser_client import BrowserClient, BrowserError
from .model import LocalModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "web_navigation.yaml"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"YAML config (default: {DEFAULT_CONFIG.relative_to(PROJECT_ROOT)}).")
    parser.add_argument("--url", help="Start URL (default: browser.start_url from the config).")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    model = LocalModel(**config["model"])
    model.load()
    client = BrowserClient(config["browser"]["server_url"])
    client.start(args.url or config["browser"]["start_url"])
    agent = Agent(client, model, PROJECT_ROOT / config["output_dir"], config["use_images"])

    print("Type a request or a question about the page; /quit to exit.")
    try:
        while (query := input("> ").strip()) != "/quit":
            if query:
                try:
                    print(agent.turn(query))
                except BrowserError as exc:
                    print(f"[browser error] {exc}")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        client.terminate()
        print(f"Session log: {agent.session_dir}")


if __name__ == "__main__":
    main()
