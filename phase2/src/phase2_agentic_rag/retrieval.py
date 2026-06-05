from __future__ import annotations

import base64
import hashlib
import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .models import Member, Product, SearchResult
from .normalization import normalize_text, tokenize


ATTRIBUTE_ALIASES = {
    "عرض": ["عرض", "width", "پهنا"],
    "وزن": ["وزن", "weight"],
    "ظرفیت": ["ظرفیت", "capacity", "حافظه"],
    "جنس": ["جنس", "material"],
    "رنگ": ["رنگ", "color"],
    "ابعاد": ["ابعاد", "اندازه", "سایز", "dimension"],
    "ارتفاع": ["ارتفاع", "height"],
}


STOPWORDS = {
    "برای",
    "این",
    "اون",
    "همون",
    "کدام",
    "کدوم",
    "یک",
    "یه",
    "من",
    "به",
    "از",
    "در",
    "با",
    "یا",
    "را",
    "رو",
    "است",
    "هست",
    "چقدر",
    "چند",
    "میخوام",
    "میخواهم",
    "لطفا",
}


def _numeric_price_from_text(text: str) -> Optional[float]:
    norm = normalize_text(text).replace(",", "")
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(میلیون|ملیون|هزار|تومان)?", norm)
    if not matches:
        return None
    best: Optional[float] = None
    for raw, unit in matches:
        value = float(raw)
        if unit in {"میلیون", "ملیون"}:
            value *= 1_000_000
        elif unit == "هزار":
            value *= 1_000
        best = value if best is None else max(best, value)
    return best


class LexicalRAGBackend:
    def __init__(self, products: Sequence[Product], members: Sequence[Member]):
        self.products = list(products)
        self.members = list(members)
        self.product_by_base = {p.base_random_key: p for p in self.products}
        self.member_by_key = {m.member_random_key: m for m in self.members}
        self.members_by_base: Dict[str, List[Member]] = defaultdict(list)
        for member in self.members:
            self.members_by_base[member.base_random_key].append(member)

        self._doc_tokens: List[Counter[str]] = []
        self._inverted: Dict[str, set[int]] = defaultdict(set)
        self._idf: Dict[str, float] = {}
        self._build_index()

    def _build_index(self) -> None:
        doc_freq: Counter[str] = Counter()
        for i, product in enumerate(self.products):
            terms = [t for t in tokenize(product.searchable_text) if t not in STOPWORDS]
            counts = Counter(terms)
            self._doc_tokens.append(counts)
            for token in counts:
                doc_freq[token] += 1
                self._inverted[token].add(i)
        n_docs = max(1, len(self.products))
        self._idf = {term: math.log((n_docs + 1) / (df + 0.5)) + 1.0 for term, df in doc_freq.items()}

    @property
    def product_count(self) -> int:
        return len(self.products)

    @property
    def member_count(self) -> int:
        return len(self.members)

    def retrieve(self, query: str, top_k: int = 10, restrict_to: Optional[Iterable[str]] = None) -> List[SearchResult]:
        q_tokens = [t for t in tokenize(query) if t not in STOPWORDS]
        if not q_tokens:
            return []

        restrict_indices: Optional[set[int]] = None
        if restrict_to:
            keys = set(restrict_to)
            restrict_indices = {i for i, p in enumerate(self.products) if p.base_random_key in keys}

        candidates: set[int] = set()
        for token in q_tokens:
            candidates.update(self._inverted.get(token, set()))
        if restrict_indices is not None:
            candidates &= restrict_indices
        if not candidates:
            candidates = restrict_indices if restrict_indices is not None else set(range(len(self.products)))

        q_counter = Counter(q_tokens)
        norm_query = normalize_text(query)
        results: List[SearchResult] = []
        for idx in candidates:
            product = self.products[idx]
            doc = self._doc_tokens[idx]
            score = 0.0
            matched: List[str] = []
            for token, q_count in q_counter.items():
                if token in doc:
                    matched.append(token)
                    score += self._idf.get(token, 1.0) * min(q_count, doc[token])
            product_name = normalize_text(product.persian_name)
            if product_name and product_name in norm_query:
                score += 25.0
            name_tokens = set(tokenize(product.persian_name))
            if name_tokens:
                overlap = len(name_tokens & set(q_tokens)) / max(1, len(name_tokens))
                score += 12.0 * overlap
            if score > 0:
                length_penalty = 1.0 + 0.04 * math.sqrt(sum(doc.values()))
                results.append(SearchResult(product=product, score=score / length_penalty, matched_terms=matched))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    def retrieve_many_queries(self, queries: Sequence[str], top_k: int = 1) -> List[SearchResult]:
        selected: List[SearchResult] = []
        seen: set[str] = set()
        for query in queries:
            for result in self.retrieve(query, top_k=top_k):
                key = result.product.base_random_key
                if key not in seen:
                    selected.append(result)
                    seen.add(key)
                    break
        return selected

    def retrieve_for_image(self, image_payload: str, text_hint: str = "", top_k: int = 1) -> List[SearchResult]:
        image_hash = self._hash_image_payload(image_payload)
        if image_hash:
            for product in self.products:
                if product.image_hash and product.image_hash == image_hash:
                    return [SearchResult(product=product, score=1.0, matched_terms=["image_hash"])]
        hinted = self.retrieve(text_hint, top_k=top_k) if text_hint else []
        if hinted:
            return hinted[:top_k]
        return [SearchResult(product=self.products[0], score=0.01, matched_terms=["image_fallback"])] if self.products else []

    def _hash_image_payload(self, image_payload: str) -> str:
        if not image_payload:
            return ""
        raw = image_payload
        if "," in raw and raw.lower().startswith("data:"):
            raw = raw.split(",", 1)[1]
        try:
            data = base64.b64decode(raw, validate=False)
        except Exception:
            return ""
        return hashlib.sha256(data).hexdigest()

    def get_product(self, base_random_key: str) -> Optional[Product]:
        return self.product_by_base.get(base_random_key)

    def get_members_for_base(self, base_random_key: str) -> List[Member]:
        members = list(self.members_by_base.get(base_random_key, []))
        if not members:
            product = self.get_product(base_random_key)
            if product:
                members = [self.member_by_key[k] for k in product.member_random_keys if k in self.member_by_key]
        return members

    def extract_attribute_answer(self, product: Product, query: str) -> Optional[Tuple[str, str]]:
        query_norm = normalize_text(query)
        feature_items = [(normalize_text(k), k, v) for k, v in product.features.items()]
        for canonical, aliases in ATTRIBUTE_ALIASES.items():
            if any(normalize_text(alias) in query_norm for alias in aliases):
                for norm_key, original_key, value in feature_items:
                    if any(normalize_text(alias) in norm_key for alias in aliases):
                        return canonical, str(value)
        for norm_key, original_key, value in feature_items:
            if norm_key and norm_key in query_norm:
                return original_key, str(value)
        return None

    def best_member(self, base_random_key: str, query: str = "") -> Optional[Member]:
        members = self.get_members_for_base(base_random_key)
        if not members:
            return None
        price_ceiling = _numeric_price_from_text(query)

        def rank(member: Member) -> Tuple[float, float, float]:
            price = member.price if member.price is not None else float("inf")
            over_budget = 1.0 if price_ceiling is not None and price > price_ceiling else 0.0
            warranty_bonus = -0.05 if member.has_warranty else 0.0
            score_bonus = -(member.shop_score or 0.0) / 100.0
            return (over_budget, price + warranty_bonus + score_bonus, -float(member.shop_score or 0.0))

        return sorted(members, key=rank)[0]

    def price_stats(self, base_random_key: str) -> Dict[str, Optional[float | Member]]:
        members = [m for m in self.get_members_for_base(base_random_key) if m.price is not None]
        if not members:
            return {"min_price": None, "max_price": None, "avg_price": None, "min_member": None}
        prices = [float(m.price) for m in members if m.price is not None]
        min_member = min(members, key=lambda m: float(m.price or float("inf")))
        return {
            "min_price": min(prices),
            "max_price": max(prices),
            "avg_price": sum(prices) / len(prices),
            "min_member": min_member,
        }

    def extract_product_names_for_comparison(self, query: str) -> List[str]:
        names = [part.strip() for part in re.findall(r"\(([^()]+)\)", query) if part.strip()]
        if len(names) >= 2:
            return names
        norm = normalize_text(query)
        if " یا " in norm:
            bits = [b.strip() for b in norm.split(" یا ") if len(b.strip()) > 4]
            return bits[:3]
        return []

