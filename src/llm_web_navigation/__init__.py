"""Control a website with a local LLM, one model reply per user message (see docs/web-navigation.md)."""

from .agent import Agent, Observation, TurnError, parse_reply, to_browser_action
from .browser_client import BrowserClient, BrowserError
from .model import LocalModel
from .prompt import SYSTEM_PROMPT, build_messages

__all__ = [
    "SYSTEM_PROMPT",
    "Agent",
    "BrowserClient",
    "BrowserError",
    "LocalModel",
    "Observation",
    "TurnError",
    "build_messages",
    "parse_reply",
    "to_browser_action",
]
