"""Run the browser HTTP server.

    uv run browser-server
    uv run browser-server --port 8001 --headed --viewport 1920x1080
"""

import argparse
import logging

import uvicorn

from .constants import VIEWPORT
from .server import create_app


def viewport(value):
    try:
        width, height = (int(part) for part in value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, e.g. 1280x800, got {value!r}") from None
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(f"viewport sides must be positive, got {value!r}")
    return {"width": width, "height": height}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="Address to listen on (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000).")
    parser.add_argument("--headed", action="store_true", help="Show the browser window.")
    default_viewport = f"{VIEWPORT['width']}x{VIEWPORT['height']}"
    parser.add_argument("--viewport", type=viewport, default=dict(VIEWPORT),
                        help=f"Viewport as WIDTHxHEIGHT (default: {default_viewport}).")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = create_app(headless=not args.headed, viewport=args.viewport)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
