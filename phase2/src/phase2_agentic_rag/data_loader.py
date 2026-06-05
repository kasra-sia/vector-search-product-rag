from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from .config import AppConfig
from .models import Member, Product


def _read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _parse_features(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {f"feature_{i + 1}": item for i, item in enumerate(value)}
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
                if isinstance(parsed, dict):
                    return parsed
                if isinstance(parsed, list):
                    return {f"feature_{i + 1}": item for i, item in enumerate(parsed)}
            except Exception:
                pass
        return {"extra_features": text}
    return {"extra_features": str(value)}


def _coerce_members(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v)]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(v) for v in parsed if str(v)]
        except Exception:
            pass
        return [part.strip() for part in text.replace("[", "").replace("]", "").split(",") if part.strip()]
    return [str(value)]


def _product_from_row(row: Dict[str, Any]) -> Product:
    base_key = row.get("base_random_key") or row.get("base_id") or row.get("random_key")
    return Product(
        base_random_key=str(base_key),
        persian_name=str(row.get("persian_name") or row.get("title") or ""),
        english_name=str(row.get("english_name") or ""),
        category=str(row.get("category") or row.get("category_title") or ""),
        brand=str(row.get("brand") or row.get("brand_title") or ""),
        features=_parse_features(row.get("features", row.get("extra_features"))),
        member_random_keys=_coerce_members(row.get("member_random_keys", row.get("members"))),
        image_url=str(row.get("image_url") or ""),
        image_hash=str(row.get("image_hash") or ""),
    )


def _member_from_row(row: Dict[str, Any]) -> Member:
    return Member(
        member_random_key=str(row.get("member_random_key") or row.get("random_key")),
        base_random_key=str(row.get("base_random_key") or row.get("base_id")),
        shop_id=str(row.get("shop_id") or ""),
        price=float(row["price"]) if row.get("price") not in (None, "") else None,
        shop_score=float(row["shop_score"]) if row.get("shop_score") not in (None, "") else None,
        city=str(row.get("city") or row.get("city_name") or ""),
        has_warranty=bool(row.get("has_warranty", False)),
    )


def _load_sample(config: AppConfig) -> Tuple[List[Product], List[Member], str]:
    products = [_product_from_row(row) for row in _read_jsonl(config.data.sample_products_path)]
    members = [_member_from_row(row) for row in _read_jsonl(config.data.sample_members_path)]
    return products, members, "sample-fixtures"


def _load_phase1(config: AppConfig) -> Tuple[List[Product], List[Member], str]:
    if not config.use_phase1_catalog:
        return [], [], ""
    if not config.data.phase1_products_path.exists():
        return [], [], ""
    try:
        import pandas as pd
    except Exception:
        return [], [], ""

    df = pd.read_parquet(config.data.phase1_products_path)
    if config.max_products is not None:
        df = df.head(config.max_products)
    products = [_product_from_row(row) for row in df.to_dict(orient="records")]

    members: List[Member] = []
    if config.data.phase1_members_path.exists():
        mem_df = pd.read_parquet(config.data.phase1_members_path)
        if config.data.phase1_shops_path.exists():
            try:
                shops = pd.read_parquet(config.data.phase1_shops_path)
                shops = shops.rename(columns={"id": "shop_id", "score": "shop_score"})
                keep = [c for c in ["shop_id", "shop_score", "city_id", "has_warranty"] if c in shops.columns]
                mem_df = mem_df.merge(shops[keep], on="shop_id", how="left")
                if config.data.phase1_cities_path.exists() and "city_id" in mem_df.columns:
                    cities = pd.read_parquet(config.data.phase1_cities_path).rename(columns={"id": "city_id", "name": "city"})
                    mem_df = mem_df.merge(cities[["city_id", "city"]], on="city_id", how="left")
            except Exception:
                pass
        members = [_member_from_row(row) for row in mem_df.to_dict(orient="records")]

    return products, members, "phase1-parquet"


def load_catalog(config: AppConfig) -> Tuple[List[Product], List[Member], str]:
    products, members, source = _load_phase1(config)
    if products:
        if members:
            by_base: Dict[str, List[str]] = {}
            for member in members:
                by_base.setdefault(member.base_random_key, []).append(member.member_random_key)
            for product in products:
                if not product.member_random_keys:
                    product.member_random_keys = by_base.get(product.base_random_key, [])
        return products, members, source
    return _load_sample(config)
