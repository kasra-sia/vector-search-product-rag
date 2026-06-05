from __future__ import annotations

import json
import urllib.request
from typing import Optional

from .config import LLMConfig


class OpenAICompatibleLLM:
    """Small optional client for OpenRouter/Metis/OpenAI-compatible chat APIs."""

    def __init__(self, config: LLMConfig):
        self.config = config

    @property
    def available(self) -> bool:
        return bool(self.config.enabled and self.config.api_key)

    def complete(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        if not self.available:
            return None
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None
        try:
            return raw["choices"][0]["message"]["content"]
        except Exception:
            return None

