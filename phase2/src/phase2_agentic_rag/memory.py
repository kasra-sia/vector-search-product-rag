from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .models import MemoryItem
from .normalization import normalize_text, tokenize


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_embedding(text: str, dim: int = 64) -> List[float]:
    vec = [0.0] * dim
    for token in tokenize(text):
        idx = hash(token) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: Iterable[float], b: Iterable[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class ChatMemoryStore:
    def __init__(self, path: Path, short_term_window: int = 12):
        self.path = path
        self.short_term_window = short_term_window
        self._messages: Dict[str, List[Dict[str, str]]] = {}
        self._semantic: Dict[str, List[MemoryItem]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        self._messages = {
            str(chat_id): list(messages)
            for chat_id, messages in (data.get("messages") or {}).items()
            if isinstance(messages, list)
        }
        semantic: Dict[str, List[MemoryItem]] = {}
        for chat_id, items in (data.get("semantic") or {}).items():
            semantic[str(chat_id)] = []
            if isinstance(items, list):
                for item in items:
                    try:
                        semantic[str(chat_id)].append(MemoryItem(**item))
                    except Exception:
                        pass
        self._semantic = semantic

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "messages": self._messages,
            "semantic": {chat_id: [asdict(item) for item in items] for chat_id, items in self._semantic.items()},
        }
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def append_message(self, chat_id: str, role: str, content: str) -> None:
        messages = self._messages.setdefault(chat_id, [])
        messages.append({"role": role, "content": content, "created_at": _now_iso()})
        del messages[:-self.short_term_window]
        self._save()

    def get_recent_messages(self, chat_id: str) -> List[Dict[str, str]]:
        return list(self._messages.get(chat_id, []))

    def add_semantic(self, chat_id: str, content: str, item_type: str, confidence: float = 0.7, user_id: str = "default") -> MemoryItem:
        item = MemoryItem(
            user_id=user_id,
            session_id=chat_id,
            content=content,
            type=item_type,
            created_at=_now_iso(),
            embedding=_hash_embedding(content),
            confidence=confidence,
        )
        self._semantic.setdefault(chat_id, []).append(item)
        self._save()
        return item

    def semantic_search(self, chat_id: str, query: str, limit: int = 5, threshold: float = 0.08) -> List[Tuple[MemoryItem, float]]:
        query_vec = _hash_embedding(query)
        scored: List[Tuple[MemoryItem, float]] = []
        for item in self._semantic.get(chat_id, []):
            score = _cosine(query_vec, item.embedding)
            if score >= threshold:
                scored.append((item, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    def aggregate_context(self, chat_id: str, extra_query: str = "") -> str:
        recent = " ".join(m.get("content", "") for m in self.get_recent_messages(chat_id))
        semantic = " ".join(item.content for item in self._semantic.get(chat_id, [])[-8:])
        return normalize_text(" ".join([semantic, recent, extra_query]))

