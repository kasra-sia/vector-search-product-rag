from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Product:
    base_random_key: str
    persian_name: str
    english_name: str = ""
    category: str = ""
    brand: str = ""
    features: Dict[str, Any] = field(default_factory=dict)
    member_random_keys: List[str] = field(default_factory=list)
    image_url: str = ""
    image_hash: str = ""

    @property
    def searchable_text(self) -> str:
        feature_bits = []
        for key, value in self.features.items():
            if isinstance(value, (dict, list)):
                feature_bits.append(f"{key} {value}")
            else:
                feature_bits.append(f"{key} {value}")
        return " | ".join(
            part
            for part in [
                self.persian_name,
                self.english_name,
                self.category,
                self.brand,
                " ".join(feature_bits),
            ]
            if part
        )


@dataclass
class Member:
    member_random_key: str
    base_random_key: str
    shop_id: str = ""
    price: Optional[float] = None
    shop_score: Optional[float] = None
    city: str = ""
    has_warranty: bool = False


@dataclass
class SearchResult:
    product: Product
    score: float
    matched_terms: List[str] = field(default_factory=list)


@dataclass
class MemoryItem:
    user_id: str
    session_id: str
    content: str
    type: str
    created_at: str
    embedding: List[float]
    confidence: float

