from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict


class TraceLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, name: str, **fields: Any) -> None:
        payload = {"ts": time.time(), "event": name, **fields}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


class MetricsRegistry:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: Dict[str, float] = {
            "interactions": 0.0,
            "total_latency_sec": 0.0,
            "total_tokens": 0.0,
            "memory_reads": 0.0,
            "memory_hits": 0.0,
            "tool_calls": 0.0,
        }
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                if isinstance(value, (int, float)):
                    self.data[key] = float(value)

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2), encoding="utf-8")

    def increment(self, key: str, value: float = 1.0) -> None:
        self.data[key] = self.data.get(key, 0.0) + value
        self._save()

    def record_interaction(self, latency_sec: float, tokens: int) -> None:
        self.data["interactions"] = self.data.get("interactions", 0.0) + 1.0
        self.data["total_latency_sec"] = self.data.get("total_latency_sec", 0.0) + latency_sec
        self.data["total_tokens"] = self.data.get("total_tokens", 0.0) + float(tokens)
        self._save()

    def record_memory_read(self, hit: bool) -> None:
        self.data["memory_reads"] = self.data.get("memory_reads", 0.0) + 1.0
        if hit:
            self.data["memory_hits"] = self.data.get("memory_hits", 0.0) + 1.0
        self._save()

    def snapshot(self) -> Dict[str, float]:
        interactions = max(1.0, self.data.get("interactions", 0.0))
        memory_reads = max(1.0, self.data.get("memory_reads", 0.0))
        return {
            **self.data,
            "mtta_sec": self.data.get("total_latency_sec", 0.0) / interactions,
            "tokens_per_message": self.data.get("total_tokens", 0.0) / interactions,
            "memory_hit_rate": self.data.get("memory_hits", 0.0) / memory_reads,
        }

