"""Client for any OpenAI-compatible chat completions endpoint.

Works with hosted APIs (OpenRouter, OpenAI) and local servers (vLLM, Ollama,
LM Studio). Set ``api_key_env`` to ``None`` for servers without authentication.
"""

from __future__ import annotations

import logging
import os
import time

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_STATUS_CODES = (429, 500, 502, 503, 504)


class ChatAnnotator:
    def __init__(
        self,
        model: str,
        base_url: str = OPENROUTER_API_URL,
        api_key_env: str | None = "OPENROUTER_API",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        max_retries: int = 3,
    ):
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            load_dotenv()
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"API key not found in the {self.api_key_env} environment variable.")
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def complete(self, messages: list[dict]) -> str:
        """Send chat messages and return the reply text."""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = self._headers()

        for attempt in range(self.max_retries + 1):
            response = requests.post(self.base_url, json=payload, headers=headers, timeout=self.timeout)
            if response.status_code not in RETRY_STATUS_CODES or attempt == self.max_retries:
                break
            delay = 2 ** attempt
            logger.warning("Request failed (%s), retrying in %ss", response.status_code, delay)
            time.sleep(delay)

        if response.status_code != 200:
            raise RuntimeError(f"Request failed ({response.status_code}): {response.text}")

        content = response.json()["choices"][0]["message"].get("content")
        if not content:
            raise RuntimeError(f"Empty reply: {response.text}")
        return content.strip()
