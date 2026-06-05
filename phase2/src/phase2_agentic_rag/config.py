from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


PACKAGE_ROOT = Path(__file__).resolve().parent
PHASE2_ROOT = PACKAGE_ROOT.parents[1]
WORKSPACE_ROOT = PHASE2_ROOT.parent


@dataclass(frozen=True)
class DataPaths:
    sample_products_path: Path
    sample_members_path: Path
    phase1_products_path: Path
    phase1_members_path: Path
    phase1_shops_path: Path
    phase1_cities_path: Path


@dataclass(frozen=True)
class RuntimePaths:
    memory_path: Path
    traces_path: Path
    metrics_path: Path


@dataclass(frozen=True)
class LLMConfig:
    enabled: bool
    base_url: str
    api_key: Optional[str]
    model: str
    timeout_sec: float


@dataclass(frozen=True)
class AppConfig:
    phase2_root: Path
    data: DataPaths
    runtime: RuntimePaths
    llm: LLMConfig
    use_phase1_catalog: bool = False
    top_k: int = 10
    short_term_window: int = 12
    max_products: Optional[int] = None


def _as_path(base: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p)


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        import yaml
    except Exception:
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        return {}
    return data


def load_config(path: Optional[str | Path] = None) -> AppConfig:
    cfg_path = Path(path) if path else PHASE2_ROOT / "config.yaml"
    raw = _load_yaml(cfg_path)
    phase2_root = cfg_path.parent if cfg_path.exists() else PHASE2_ROOT

    data_raw = raw.get("data", {}) if isinstance(raw.get("data", {}), dict) else {}
    phase1_raw = raw.get("phase1", {}) if isinstance(raw.get("phase1", {}), dict) else {}
    runtime_raw = raw.get("runtime", {}) if isinstance(raw.get("runtime", {}), dict) else {}
    retrieval_raw = raw.get("retrieval", {}) if isinstance(raw.get("retrieval", {}), dict) else {}
    memory_raw = raw.get("memory", {}) if isinstance(raw.get("memory", {}), dict) else {}
    llm_raw = raw.get("llm", {}) if isinstance(raw.get("llm", {}), dict) else {}

    data = DataPaths(
        sample_products_path=_as_path(phase2_root, str(data_raw.get("sample_products_path", "data/sample_products.jsonl"))),
        sample_members_path=_as_path(phase2_root, str(data_raw.get("sample_members_path", "data/sample_members.jsonl"))),
        phase1_products_path=_as_path(WORKSPACE_ROOT, str(phase1_raw.get("products_path", "phaze1/data/processed/products_base_clean.parquet"))),
        phase1_members_path=_as_path(WORKSPACE_ROOT, str(phase1_raw.get("members_path", "phaze1/data/raw/Torob-Database/members.parquet"))),
        phase1_shops_path=_as_path(WORKSPACE_ROOT, str(phase1_raw.get("shops_path", "phaze1/data/raw/Torob-Database/shops.parquet"))),
        phase1_cities_path=_as_path(WORKSPACE_ROOT, str(phase1_raw.get("cities_path", "phaze1/data/raw/Torob-Database/cities.parquet"))),
    )

    runtime_dir = _as_path(phase2_root, str(runtime_raw.get("dir", "runtime")))
    runtime = RuntimePaths(
        memory_path=_as_path(phase2_root, str(runtime_raw.get("memory_path", runtime_dir / "memory.json"))),
        traces_path=_as_path(phase2_root, str(runtime_raw.get("traces_path", runtime_dir / "traces.jsonl"))),
        metrics_path=_as_path(phase2_root, str(runtime_raw.get("metrics_path", runtime_dir / "metrics.json"))),
    )

    llm = LLMConfig(
        enabled=bool(llm_raw.get("enabled", False)),
        base_url=os.getenv("PHASE2_LLM_BASE_URL", str(llm_raw.get("base_url", "https://openrouter.ai/api/v1"))),
        api_key=os.getenv("PHASE2_LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY") or os.getenv("METIS_API_KEY"),
        model=os.getenv("PHASE2_LLM_MODEL", str(llm_raw.get("model", "openai/gpt-4o-mini"))),
        timeout_sec=float(llm_raw.get("timeout_sec", 30)),
    )

    max_products_value = phase1_raw.get("max_products", None)
    max_products = int(max_products_value) if max_products_value not in (None, "", "null") else None

    return AppConfig(
        phase2_root=phase2_root,
        data=data,
        runtime=runtime,
        llm=llm,
        use_phase1_catalog=bool(phase1_raw.get("enabled", False)),
        top_k=int(retrieval_raw.get("top_k", 10)),
        short_term_window=int(memory_raw.get("short_term_window", 12)),
        max_products=max_products,
    )
