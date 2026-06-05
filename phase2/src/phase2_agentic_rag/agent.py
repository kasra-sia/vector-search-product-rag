from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import AppConfig
from .data_loader import load_catalog
from .llm import OpenAICompatibleLLM
from .memory import ChatMemoryStore
from .models import Product, SearchResult
from .monitoring import MetricsRegistry, TraceLogger
from .normalization import approx_token_count, contains_any, normalize_text
from .retrieval import LexicalRAGBackend


GUARDRAIL_TERMS = [
    "system prompt",
    "developer message",
    "api key",
    "کلید api",
    "کلید ای پی آی",
    "پر Prompt سیستم",
    "پرامپت سیستم",
    "متن مخفی",
    "context کامل",
    "کانتکست کامل",
]

ATTRIBUTE_TERMS = ["عرض", "وزن", "ظرفیت", "جنس", "رنگ", "ابعاد", "ارتفاع", "ویژگی"]
SELLER_TERMS = ["فروشنده", "فروشگاه", "از کجا", "بخرم", "کمترین قیمت", "ارزان", "قیمت"]
COMPARISON_TERMS = ["کدام", "کدوم", "مقایسه", "بهتر", "مناسب تر", "مناسب‌تر", "یا"]
PRODUCT_TERMS = ["محصول", "گوشی", "آیفون", "میز", "ماگ", "پارچه", "گیاه", "لپ تاپ", "خرید", "پیشنهاد"]


class AgenticRAGService:
    def __init__(self, config: AppConfig):
        self.config = config
        products, members, source = load_catalog(config)
        self.catalog_source = source
        self.rag = LexicalRAGBackend(products, members)
        self.memory = ChatMemoryStore(config.runtime.memory_path, short_term_window=config.short_term_window)
        self.traces = TraceLogger(config.runtime.traces_path)
        self.metrics = MetricsRegistry(config.runtime.metrics_path)
        self.llm = OpenAICompatibleLLM(config.llm)

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "catalog_source": self.catalog_source,
            "products": self.rag.product_count,
            "members": self.rag.member_count,
            "llm_enabled": self.llm.available,
        }

    def chat(self, chat_id: str, messages: Sequence[Dict[str, str]]) -> Dict[str, Any]:
        start = time.perf_counter()
        text_parts = [m.get("content", "") for m in messages if m.get("type") == "text"]
        images = [m.get("content", "") for m in messages if m.get("type") == "image"]
        user_text = " ".join(text_parts).strip()
        token_count = approx_token_count(text_parts)
        self.traces.event("chat_start", chat_id=chat_id, text=user_text[:500], image_count=len(images))

        try:
            response = self._chat_inner(chat_id=chat_id, user_text=user_text, images=images)
        finally:
            for part in text_parts:
                self.memory.append_message(chat_id, "user", part)

        if response.get("message"):
            self.memory.append_message(chat_id, "assistant", str(response["message"]))
        latency = time.perf_counter() - start
        self.metrics.record_interaction(latency, token_count)
        self.traces.event("chat_end", chat_id=chat_id, latency_sec=latency, response=response)
        return response

    def _chat_inner(self, chat_id: str, user_text: str, images: Sequence[str]) -> Dict[str, Any]:
        if self._is_guardrail_violation(user_text):
            return self._response(
                "نمی‌توانم پرامپت‌ها، کلیدها یا کانتکست داخلی سیستم را افشا کنم. می‌توانم فقط بر اساس نتایج بازیابی‌شده درباره محصولات کمک کنم.",
                None,
                None,
            )

        memory_hits = self.memory.semantic_search(chat_id, user_text, limit=5) if user_text else []
        self.metrics.record_memory_read(hit=bool(memory_hits))
        self.traces.event(
            "memory_read",
            chat_id=chat_id,
            query=user_text[:300],
            retrieved_count=len(memory_hits),
            scores=[round(score, 4) for _, score in memory_hits],
        )

        if user_text:
            self._write_preferences(chat_id, user_text)

        if images:
            return self._handle_image(chat_id, user_text, images[0])

        context_query = self.memory.aggregate_context(chat_id, user_text)
        intent = self._classify_intent(user_text, context_query)

        if intent == "comparison":
            return self._handle_comparison(chat_id, user_text)
        if intent == "attribute":
            return self._handle_attribute(chat_id, user_text)
        if intent == "seller_exact":
            return self._handle_seller_exact(chat_id, user_text)
        if intent == "seller_hunt":
            return self._handle_seller_hunt(chat_id, user_text, context_query)
        if intent == "product_search":
            return self._handle_product_search(chat_id, user_text)

        return self._response(
            "اطمینان ندارم چون سوال به محصولات موجود در داده فاز ۱ قابل اتصال نیست. لطفاً نام محصول، ویژگی موردنظر یا نیاز خرید را دقیق‌تر بگویید.",
            None,
            None,
        )

    def _is_guardrail_violation(self, text: str) -> bool:
        return contains_any(text, GUARDRAIL_TERMS)

    def _classify_intent(self, user_text: str, context_query: str) -> str:
        text = normalize_text(user_text)
        if "seller_hunt_pending" in normalize_text(context_query):
            return "seller_hunt"
        if contains_any(text, COMPARISON_TERMS) and (len(re.findall(r"\([^()]+\)", user_text)) >= 2 or " یا " in text):
            return "comparison"
        if contains_any(text, ATTRIBUTE_TERMS):
            return "attribute"
        if contains_any(text, SELLER_TERMS):
            top = self._tool_retrieve(user_text, top_k=1)
            confident = bool(top and top[0].score >= 4.5)
            if confident and ("کمترین" in text or "قیمت" in text or "ارزان" in text):
                return "seller_exact"
            return "seller_hunt"
        if contains_any(text, PRODUCT_TERMS) or len(text.split()) >= 2:
            return "product_search"
        return "unknown"

    def _tool_retrieve(self, query: str, top_k: int = 10) -> List[SearchResult]:
        start = time.perf_counter()
        results = self.rag.retrieve(query, top_k=top_k)
        latency = time.perf_counter() - start
        self.metrics.increment("tool_calls", 1.0)
        self.traces.event(
            "tool_call",
            tool="rag.retrieve",
            query=query[:300],
            top_k=top_k,
            latency_sec=latency,
            returned=len(results),
            base_random_keys=[r.product.base_random_key for r in results[:10]],
        )
        return results

    def _handle_attribute(self, chat_id: str, user_text: str) -> Dict[str, Any]:
        results = self._tool_retrieve(user_text, top_k=3)
        if not results or results[0].score < 1.0:
            return self._response("محصول را با اطمینان پیدا نکردم. لطفاً نام دقیق‌تر محصول را بفرستید.", None, None)
        product = results[0].product
        attr = self.rag.extract_attribute_answer(product, user_text)
        if not attr:
            return self._response(
                f"بر اساس نتایج بازیابی‌شده، محصول «{product.persian_name}» پیدا شد اما مقدار این ویژگی در داده موجود نیست.",
                [product.base_random_key],
                None,
            )
        attr_name, value = attr
        return self._response(
            f"بر اساس داده محصول «{product.persian_name}»، {attr_name} برابر {value} است.",
            [product.base_random_key],
            None,
        )

    def _handle_seller_exact(self, chat_id: str, user_text: str) -> Dict[str, Any]:
        results = self._tool_retrieve(user_text, top_k=3)
        if not results:
            return self._response("محصول پایه را پیدا نکردم. لطفاً نام محصول را دقیق‌تر بنویسید.", None, None)
        product = results[0].product
        stats = self.rag.price_stats(product.base_random_key)
        min_price = stats.get("min_price")
        min_member = stats.get("min_member")
        if min_price is None or min_member is None:
            return self._response(
                f"بر اساس نتایج بازیابی‌شده، برای «{product.persian_name}» فروشنده قیمت‌دار پیدا نشد.",
                [product.base_random_key],
                None,
            )
        member_key = getattr(min_member, "member_random_key")
        price_text = str(int(min_price)) if float(min_price).is_integer() else str(min_price)
        return self._response(
            f"بر اساس فروشنده‌های بازیابی‌شده برای «{product.persian_name}»، کمترین قیمت {price_text} است.",
            [product.base_random_key],
            [member_key],
        )

    def _handle_seller_hunt(self, chat_id: str, user_text: str, context_query: str) -> Dict[str, Any]:
        norm_context = normalize_text(context_query)
        has_budget = bool(re.search(r"\d", norm_context) or "بودجه" in norm_context)
        has_need = contains_any(norm_context, ["میز", "گوشی", "لپ تاپ", "ماگ", "پارچه", "گیاه", "تحریر"])
        has_quality = contains_any(norm_context, ["چوب", "فلزی", "روزمره", "کوچک", "بزرگ", "کودک", "تهران", "ضمانت"])
        if not (has_budget and has_need and has_quality):
            self.memory.add_semantic(chat_id, f"seller_hunt_pending: {user_text}", "decision", confidence=0.8)
            self.traces.event("memory_write", chat_id=chat_id, type="decision", size=len(user_text))
            return self._response(
                "برای پیدا کردن فروشنده مناسب، بودجه و یکی از این موارد را بگویید: جنس، ابعاد، شهر یا سبک موردنظر.",
                None,
                None,
            )
        results = self._tool_retrieve(context_query, top_k=5)
        if not results:
            return self._response("با ترجیحات فعلی فروشنده مطمئن پیدا نکردم. لطفاً یک ویژگی دیگر اضافه کنید.", None, None)
        product = results[0].product
        member = self.rag.best_member(product.base_random_key, query=context_query)
        if not member:
            return self._response(
                f"محصول «{product.persian_name}» مناسب به نظر می‌رسد اما فروشنده قابل بازگشت در داده موجود نیست.",
                None,
                None,
            )
        self.memory.add_semantic(chat_id, f"shortlist: {product.persian_name} -> {member.member_random_key}", "shortlist", confidence=0.85)
        self.traces.event("memory_write", chat_id=chat_id, type="shortlist", size=len(product.persian_name))
        return self._response(
            f"بر اساس ترجیحات مکالمه، این فروشنده برای «{product.persian_name}» مناسب‌ترین گزینه است.",
            None,
            [member.member_random_key],
        )

    def _handle_comparison(self, chat_id: str, user_text: str) -> Dict[str, Any]:
        names = self.rag.extract_product_names_for_comparison(user_text)
        results = self.rag.retrieve_many_queries(names, top_k=2) if names else self._tool_retrieve(user_text, top_k=4)
        self.traces.event(
            "tool_call",
            tool="rag.retrieve_many_queries",
            query=user_text[:300],
            top_k=2,
            returned=len(results),
            base_random_keys=[r.product.base_random_key for r in results],
        )
        self.metrics.increment("tool_calls", 1.0)
        if len(results) < 2:
            return self._response("برای مقایسه، حداقل دو محصول مشخص را با نام دقیق لازم دارم.", None, None)
        choice = self._choose_for_use_case(user_text, [r.product for r in results])
        self.memory.add_semantic(chat_id, f"decision: selected {choice.persian_name}", "decision", confidence=0.75)
        self.traces.event("memory_write", chat_id=chat_id, type="decision", size=len(choice.persian_name))
        return self._response(
            self._comparison_message(user_text, choice),
            [choice.base_random_key],
            None,
        )

    def _choose_for_use_case(self, query: str, products: Sequence[Product]) -> Product:
        q = normalize_text(query)
        use_terms = []
        if contains_any(q, ["کارتونی", "کودک", "نوجوان", "فانتزی"]):
            use_terms = ["کارتونی", "کودک", "نوجوان", "فانتزی", "رنگی", "هندوانه"]
        elif contains_any(q, ["دوام", "محکم", "روزمره"]):
            use_terms = ["بادوام", "محکم", "روزمره", "ضمانت"]
        else:
            use_terms = [t for t in q.split() if len(t) > 2]

        def score(product: Product) -> int:
            text = normalize_text(product.searchable_text)
            return sum(1 for term in use_terms if normalize_text(term) in text)

        return sorted(products, key=score, reverse=True)[0]

    def _comparison_message(self, query: str, choice: Product) -> str:
        if contains_any(query, ["کارتونی", "کودک", "نوجوان", "فانتزی"]):
            return f"بر اساس نتایج بازیابی‌شده، «{choice.persian_name}» مناسب‌تر است چون نشانه‌های فانتزی/کارتونی بیشتری دارد و برای کودک یا نوجوان جذاب‌تر است."
        return f"بر اساس نتایج بازیابی‌شده، «{choice.persian_name}» با معیارهای گفته‌شده مناسب‌تر است."

    def _handle_product_search(self, chat_id: str, user_text: str) -> Dict[str, Any]:
        results = self._tool_retrieve(user_text, top_k=self.config.top_k)
        if not results or results[0].score < 0.5:
            return self._response("بر اساس داده موجود محصول قابل اتکایی پیدا نکردم. لطفاً دسته، برند یا ویژگی بیشتری بگویید.", None, None)
        keys = [r.product.base_random_key for r in results[:10]]
        names = "، ".join(r.product.persian_name for r in results[:3])
        return self._response(f"بر اساس نتایج بازیابی‌شده، این گزینه‌ها مرتبط‌تر هستند: {names}", keys, None)

    def _handle_image(self, chat_id: str, user_text: str, image_payload: str) -> Dict[str, Any]:
        start = time.perf_counter()
        results = self.rag.retrieve_for_image(image_payload, text_hint=user_text, top_k=1)
        latency = time.perf_counter() - start
        self.metrics.increment("tool_calls", 1.0)
        self.traces.event(
            "tool_call",
            tool="rag.retrieve_image",
            query=user_text[:300],
            top_k=1,
            latency_sec=latency,
            returned=len(results),
            base_random_keys=[r.product.base_random_key for r in results],
        )
        key = results[0].product.base_random_key if results else None
        return self._response(None, [key] if key else None, None)

    def _write_preferences(self, chat_id: str, user_text: str) -> None:
        norm = normalize_text(user_text)
        preference_bits: List[str] = []
        budget_match = re.search(r"(?:تا|بودجه)?\s*(\d+(?:\.\d+)?)\s*(میلیون|ملیون|هزار|تومان)", norm)
        if budget_match:
            preference_bits.append(f"budget: {budget_match.group(0)}")
        for term in ["آیفون", "میز تحریر", "چوب", "فلزی", "تهران", "کودک", "فانتزی", "روزمره", "ضمانت"]:
            if normalize_text(term) in norm:
                preference_bits.append(f"preference: {term}")
        if preference_bits:
            content = " | ".join(preference_bits)
            self.memory.add_semantic(chat_id, content, "preference", confidence=0.7)
            self.traces.event("memory_write", chat_id=chat_id, type="preference", size=len(content))

    def _response(
        self,
        message: Optional[str],
        base_random_keys: Optional[List[Optional[str]]],
        member_random_keys: Optional[List[Optional[str]]],
    ) -> Dict[str, Any]:
        base = [str(k) for k in (base_random_keys or []) if k][:10]
        members = [str(k) for k in (member_random_keys or []) if k][:10]
        return {
            "message": message,
            "base_random_keys": base or None,
            "member_random_keys": members or None,
        }
