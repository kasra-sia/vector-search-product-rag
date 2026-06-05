from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List


PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
TOKEN_RE = re.compile(r"[A-Za-z0-9آ-ی]+(?:[./-][A-Za-z0-9آ-ی]+)?")


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = text.translate(PERSIAN_DIGITS)
    text = text.replace("ك", "ک").replace("ي", "ی").replace("ة", "ه")
    text = text.replace("\u200c", " ").replace("\u00a0", " ")
    text = re.sub(r"[^\w\s./+-]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def tokenize(value: object) -> List[str]:
    text = normalize_text(value)
    return [m.group(0) for m in TOKEN_RE.finditer(text) if len(m.group(0)) > 1]


def approx_token_count(values: Iterable[str]) -> int:
    return sum(len(tokenize(v)) for v in values)


def contains_any(text: str, needles: Iterable[str]) -> bool:
    norm = normalize_text(text)
    return any(normalize_text(n) in norm for n in needles)

