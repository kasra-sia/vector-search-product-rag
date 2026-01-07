import argparse
import hashlib
import json
import os
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import yaml

import faiss
import torch
from tqdm import tqdm
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor


# -------------------------
# Config + utilities
# -------------------------
@dataclass
class Config:
    project_name: str
    seed: int
    raw_dir: str
    processed_dir: str
    artifacts_dir: str
    reports_dir: str
    data_files: Dict[str, str]
    save_run_metadata: bool
    run_tag: str


def load_config(path: str) -> Config:
    if not Path(path).exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        d: Dict[str, Any] = yaml.safe_load(f)

    try:
        proj = d["project"]
        paths = d["paths"]
        data_files = d["data_files"]
    except Exception as e:
        raise ValueError("Invalid config.yaml: must contain 'project', 'paths', and 'data_files'.") from e

    return Config(
        project_name=str(proj["name"]),
        seed=int(proj["seed"]),
        raw_dir=str(paths["raw_dir"]),
        processed_dir=str(paths["processed_dir"]),
        artifacts_dir=str(paths["artifacts_dir"]),
        reports_dir=str(paths["reports_dir"]),
        data_files=dict(data_files),
        save_run_metadata=bool(d.get("run", {}).get("save_run_metadata", True)),
        run_tag=str(d.get("run", {}).get("run_tag", "dev")),
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs(*dirs: str) -> None:
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def write_run_metadata(cfg: Config, config_path: str) -> Path:
    ensure_dirs(cfg.artifacts_dir)
    meta = {
        "project": cfg.project_name,
        "run_tag": cfg.run_tag,
        "seed": cfg.seed,
        "paths": {
            "raw_dir": cfg.raw_dir,
            "processed_dir": cfg.processed_dir,
            "artifacts_dir": cfg.artifacts_dir,
            "reports_dir": cfg.reports_dir,
        },
        "config_file": str(Path(config_path).resolve()),
        "env": {
            "python": f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
            "platform": platform.platform(),
            "cwd": os.getcwd(),
        },
    }
    out = Path(cfg.artifacts_dir) / "run_metadata.json"
    out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported file extension: {suffix} ({path})")


def load_all_tables(cfg: Config) -> Dict[str, pd.DataFrame]:
    raw_dir = Path(cfg.raw_dir)
    tables: Dict[str, pd.DataFrame] = {}
    for name, fname in cfg.data_files.items():
        tables[name] = read_table(raw_dir / fname)
    return tables


def table_profile(df: pd.DataFrame, max_cols: int = 60) -> Dict[str, Any]:
    cols = list(df.columns)
    if len(cols) > max_cols:
        cols = cols[:max_cols]
    dtypes = {c: str(df[c].dtype) for c in cols}
    missing_pct = {c: float(df[c].isna().mean() * 100.0) for c in cols}
    return {"rows": int(len(df)), "cols": int(df.shape[1]), "dtypes": dtypes, "missing_pct": missing_pct}


def save_md(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _get_nested(dct: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    cur: Any = dct
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


# -------------------------
# Stage 1
# -------------------------
def cmd_init(cfg: Config, config_path: str) -> None:
    set_seed(cfg.seed)
    ensure_dirs(cfg.raw_dir, cfg.processed_dir, cfg.artifacts_dir, cfg.reports_dir)
    print("✅ Folders created/verified:")
    print(f" - {cfg.raw_dir}")
    print(f" - {cfg.processed_dir}")
    print(f" - {cfg.artifacts_dir}")
    print(f" - {cfg.reports_dir}")
    if cfg.save_run_metadata:
        out = write_run_metadata(cfg, config_path)
        print(f"✅ Saved run metadata: {out}")


def cmd_check(cfg: Config) -> None:
    ok = True
    for d in [cfg.raw_dir, cfg.processed_dir, cfg.artifacts_dir, cfg.reports_dir]:
        if not Path(d).exists():
            ok = False
            print(f"❌ Missing directory: {d}")

    set_seed(cfg.seed)
    a = int(np.random.randint(0, 1_000_000))
    set_seed(cfg.seed)
    b = int(np.random.randint(0, 1_000_000))
    if a != b:
        ok = False
        print("❌ Seed determinism failed.")
    else:
        print("✅ Seed determinism OK.")

    print("✅ Config summary:")
    print(f" - project: {cfg.project_name}")
    print(f" - seed: {cfg.seed}")
    print(f" - run_tag: {cfg.run_tag}")

    if ok:
        print("✅ Stage 1 checks passed.")
    else:
        raise SystemExit("Stage 1 checks failed.")


# -------------------------
# Stage 2
# -------------------------
def cmd_stage2_schema(cfg: Config) -> None:
    ensure_dirs(cfg.reports_dir)

    raw_dir = Path(cfg.raw_dir)
    missing = []
    for _, fname in cfg.data_files.items():
        if not (raw_dir / fname).exists():
            missing.append(str(raw_dir / fname))
    if missing:
        raise FileNotFoundError("Missing raw files:\n" + "\n".join(missing))

    tables = load_all_tables(cfg)

    join_map: List[Tuple[str, str, str, str]] = [
        ("members", "base_random_key", "products_base", "random_key"),
        ("views_base", "search_id", "searches", "id"),
        ("click_final", "base_view_id", "views_base", "id"),
        ("products_base", "brand_id", "brands", "id"),
        ("products_base", "category_id", "categories", "id"),
        ("shops", "city_id", "cities", "id"),
        ("categories", "parent_id", "categories", "id"),
    ]

    lines: List[str] = []
    lines.append("# Schema & Join Map (Stage 2)\n")
    lines.append("## Notes\n")
    lines.append("- Dataset is relational; you can work relationally or build a unified file and link tables.\n")
    lines.append("- There are two product levels: Product Base and Product Member.\n")

    lines.append("## Tables\n")
    for name, df in tables.items():
        prof = table_profile(df)
        lines.append(f"### {name}\n")
        lines.append(f"- rows: {prof['rows']}\n")
        lines.append(f"- cols: {prof['cols']}\n")
        lines.append("- columns (first 60):\n")
        for c, dt in prof["dtypes"].items():
            mp = prof["missing_pct"][c]
            lines.append(f"  - {c} ({dt}), missing={mp:.2f}%")
        lines.append("")

    lines.append("\n## Join Map\n")
    for lt, lc, rt, rc in join_map:
        lines.append(f"- {lt}.{lc} -> {rt}.{rc}")
    lines.append("")

    out = Path(cfg.reports_dir) / "schema_join_map.md"
    save_md(out, "\n".join(lines))
    print(f"✅ Saved: {out}")


def cmd_stage2_unify(cfg: Config) -> None:
    ensure_dirs(cfg.processed_dir)

    tables = load_all_tables(cfg)

    pb = tables["products_base"].copy()
    mem = tables["members"].copy()

    pb_key = "random_key"
    mem_fk = "base_random_key"

    if pb_key not in pb.columns:
        raise ValueError(f"products_base must contain '{pb_key}'")
    if mem_fk not in mem.columns:
        raise ValueError(f"members must contain '{mem_fk}'")

    if "price" in mem.columns:
        tmp = mem[[mem_fk, "price"]].copy()
        tmp["price_num"] = pd.to_numeric(tmp["price"], errors="coerce")
        agg = tmp.groupby(mem_fk)["price_num"].agg(["min", "median", "count"]).reset_index()
        agg = agg.rename(columns={mem_fk: pb_key})
        agg = agg.rename(columns={"min": "price_min", "median": "price_median", "count": "member_count"})
        pb = pb.merge(agg, on=pb_key, how="left")
    else:
        pb["price_min"] = np.nan
        pb["price_median"] = np.nan
        pb["member_count"] = np.nan

    if "brands" in tables and "brand_id" in pb.columns:
        br = tables["brands"].copy()
        if "id" in br.columns and "title" in br.columns:
            br = br.rename(columns={"id": "brand_id", "title": "brand_title"})
            pb = pb.merge(br[["brand_id", "brand_title"]], on="brand_id", how="left")

    if "categories" in tables and "category_id" in pb.columns:
        cat = tables["categories"].copy()
        if "id" in cat.columns and "title" in cat.columns:
            cat = cat.rename(columns={"id": "category_id", "title": "category_title"})
            keep_cols = [c for c in ["category_id", "category_title", "parent_id"] if c in cat.columns]
            if keep_cols:
                pb = pb.merge(cat[keep_cols], on="category_id", how="left")

    pb["base_id"] = pb[pb_key].astype(str)

    out = Path(cfg.processed_dir) / "products_base_unified_raw.parquet"
    pb.to_parquet(out, index=False)
    print(f"✅ Saved: {out}")


# -------------------------
# Stage 4
# -------------------------
def normalize_text(s: Any) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.replace("ك", "ک").replace("ي", "ی").replace("ة", "ه")
    s = s.replace("\u200c", " ")
    s = s.replace("\u00a0", " ")
    for ch in ["{", "}", "[", "]", '"', "'", "\\"]:
        s = s.replace(ch, " ")
    s = s.replace(":", " ").replace(",", " ").replace("|", " ")
    s = " ".join(s.split())
    return s.strip()


def build_text_for_embedding(row: pd.Series) -> str:
    parts: List[str] = []
    for col in ["persian_name", "english_name", "extra_features"]:
        if col in row:
            t = normalize_text(row[col])
            if t:
                parts.append(t)
    return " | ".join(parts)


def cmd_stage4_clean(cfg: Config, raw_cfg: Optional[Dict[str, Any]] = None) -> None:
    ensure_dirs(cfg.processed_dir, cfg.reports_dir)

    in_path = Path(cfg.processed_dir) / "products_base_unified_raw.parquet"
    if not in_path.exists():
        raise FileNotFoundError("Missing Stage 2 output. Run stage2_unify first.")

    df = pd.read_parquet(in_path)

    if raw_cfg is None:
        raw_cfg = {}

    drop_no_image = bool(_get_nested(raw_cfg, ["preprocess", "drop_no_image"], default=True))

    removed_dups = 0
    if "base_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["base_id"], keep="first")
        removed_dups = before - len(df)

    removed_no_image = 0
    if drop_no_image and "image_url" in df.columns:
        before = len(df)
        img = df["image_url"]
        valid = img.notna() & img.astype(str).str.startswith("http")
        df = df[valid].copy()
        removed_no_image = before - len(df)

    for c in ["persian_name", "english_name", "extra_features"]:
        if c in df.columns:
            df[c] = df[c].map(normalize_text)

    df["text_for_embedding"] = df.apply(build_text_for_embedding, axis=1)

    for c in ["price_min", "price_median"]:
        if c in df.columns:
            x = pd.to_numeric(df[c], errors="coerce")
            x = x.where(x >= 0, np.nan)
            df[c] = x

    if "member_count" in df.columns:
        df["member_count"] = pd.to_numeric(df["member_count"], errors="coerce")

    out_path = Path(cfg.processed_dir) / "products_base_clean.parquet"
    df.to_parquet(out_path, index=False)

    rep_lines: List[str] = []
    rep_lines.append("# Cleaning & Preprocessing Report (Stage 4)\n")
    rep_lines.append(f"- input: {in_path}\n")
    rep_lines.append(f"- output: {out_path}\n")
    rep_lines.append(f"- removed duplicates: {removed_dups:,}\n")
    rep_lines.append(f"- removed invalid image_url: {removed_no_image:,}\n")

    rep_path = Path(cfg.reports_dir) / "cleaning_preprocessing.md"
    save_md(rep_path, "\n".join(rep_lines))

    print(f"✅ Saved: {out_path}")
    print(f"✅ Saved: {rep_path}")


# -------------------------
# Stage 5 helpers
# -------------------------
def _sha256_json(obj: Any) -> str:
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(s).hexdigest()


def _ensure_float32(x: np.ndarray) -> np.ndarray:
    if x.dtype != np.float32:
        x = x.astype(np.float32)
    return x


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return x / norms


def _set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def _chunks(n: int, batch_size: int):
    i = 0
    while i < n:
        j = min(n, i + batch_size)
        yield i, j
        i = j


def _faiss_index_factory(dim: int, metric: str) -> faiss.Index:
    m = (metric or "").lower()
    if m == "l2":
        return faiss.IndexFlatL2(dim)
    return faiss.IndexFlatIP(dim)


def _apply_subset(df: pd.DataFrame, raw_cfg: Dict[str, Any], seed: int) -> pd.DataFrame:
    sub = raw_cfg.get("subset", {}) or {}
    enabled = bool(sub.get("enabled", False))
    if not enabled:
        return df
    strategy = str(sub.get("strategy", "head_n"))
    if strategy == "head_n":
        n = int(sub.get("head_n", 0) or 0)
        if n > 0:
            return df.head(n).reset_index(drop=True)
    return df


def _resolve_stage5_outputs(cfg: Config, raw_cfg: Dict[str, Any]) -> Dict[str, str]:
    s5 = raw_cfg.get("stage5", {}) or {}
    out = s5.get("output", None)
    if isinstance(out, dict) and "text_index_path" in out and "image_index_path" in out:
        return {
            "text_index_path": str(out["text_index_path"]),
            "text_idmap_path": str(out["text_idmap_path"]),
            "image_index_path": str(out["image_index_path"]),
            "image_idmap_path": str(out["image_idmap_path"]),
            "metadata_path": str(out["metadata_path"]),
            "report_path": str(out["report_path"]),
        }

    prefix = str((raw_cfg.get("vector_db", {}) or {}).get("save_prefix", "product_base"))
    return {
        "text_index_path": str(Path(cfg.artifacts_dir) / f"{prefix}_text.index"),
        "text_idmap_path": str(Path(cfg.artifacts_dir) / f"{prefix}_text_ids.parquet"),
        "image_index_path": str(Path(cfg.artifacts_dir) / f"{prefix}_image.index"),
        "image_idmap_path": str(Path(cfg.artifacts_dir) / f"{prefix}_image_ids.parquet"),
        "metadata_path": str(Path(cfg.artifacts_dir) / "embeddings_metadata.json"),
        "report_path": str(Path(cfg.reports_dir) / "feature_engineering.md"),
    }


def cmd_stage5_embed(cfg: Config, raw_cfg: Dict[str, Any], force: bool = False) -> None:
    ensure_dirs(cfg.artifacts_dir, cfg.reports_dir)

    try:
        faiss.omp_set_num_threads(1)
    except Exception:
        pass
    torch.set_num_threads(1)

    seed = int(raw_cfg.get("project", {}).get("seed", cfg.seed))
    _set_determinism(seed)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    s5 = raw_cfg.get("stage5", {}) or {}
    input_clean_path = str(s5.get("input_clean_path", str(Path(cfg.processed_dir) / "products_base_clean.parquet")))

    df = pd.read_parquet(input_clean_path)
    df = df.dropna(subset=["base_id", "text_for_embedding"]).reset_index(drop=True)
    df = _apply_subset(df, raw_cfg, seed)

    emb_cfg = raw_cfg.get("embeddings", {}) or {}
    metric = str((raw_cfg.get("vector_db", {}) or {}).get("metric", "cosine")).lower()
    use_cosine = (metric != "l2")

    outputs = _resolve_stage5_outputs(cfg, raw_cfg)

    text_index_path = Path(outputs["text_index_path"])
    text_idmap_path = Path(outputs["text_idmap_path"])
    image_index_path = Path(outputs["image_index_path"])
    image_idmap_path = Path(outputs["image_idmap_path"])

    reuse_text = (not force) and text_index_path.exists() and text_idmap_path.exists()
    reuse_image = (not force) and image_index_path.exists() and image_idmap_path.exists()

    text_dim: Optional[int] = None
    text_count: int = 0
    image_dim: int = 0
    image_count: int = 0
    missing_cache: int = 0

    # Text
    if reuse_text:
        idx = faiss.read_index(str(text_index_path))
        ids_df = pd.read_parquet(text_idmap_path)
        text_dim = int(idx.d)
        text_count = int(ids_df.shape[0])
        print(f"✅ Reusing text index: {text_index_path} (dim={text_dim}, count={text_count})")
    else:
        text_cfg = emb_cfg.get("text", {}) or {}
        text_model_name = str(text_cfg.get("model_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))
        text_bs = int(text_cfg.get("batch_size", 64))
        text_norm = bool(text_cfg.get("normalize", True))

        text_model = SentenceTransformer(text_model_name, device=device)
        text_model.eval()

        texts = df["text_for_embedding"].astype(str).to_numpy()
        ids = df["base_id"].astype(str).to_numpy()

        text_index: Optional[faiss.Index] = None
        text_ids: List[str] = []

        total_batches = int((len(texts) + text_bs - 1) // text_bs)
        for i, j in tqdm(_chunks(len(texts), text_bs), total=total_batches, desc="Text embedding"):
            vecs = text_model.encode(
                texts[i:j].tolist(),
                batch_size=text_bs,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )
            vecs = _ensure_float32(vecs)
            if use_cosine and text_norm:
                vecs = _l2_normalize(vecs)

            if text_index is None:
                text_dim = int(vecs.shape[1])
                text_index = _faiss_index_factory(int(text_dim), metric)

            text_index.add(vecs)
            text_ids.extend(ids[i:j].tolist())

        if text_index is None or text_dim is None:
            raise RuntimeError("Text embedding failed: no vectors produced.")

        faiss.write_index(text_index, str(text_index_path))
        pd.DataFrame({"base_id": text_ids}).to_parquet(text_idmap_path, index=False)
        text_count = len(text_ids)

        print(f"✅ Saved: {text_index_path}")
        print(f"✅ Saved: {text_idmap_path}")

    # Image (cache-only)
    mm = raw_cfg.get("multimodal", {}) or {}
    do_image = bool(mm.get("enabled", True))

    if do_image:
        if reuse_image:
            idx = faiss.read_index(str(image_index_path))
            ids_df = pd.read_parquet(image_idmap_path)
            image_dim = int(idx.d)
            image_count = int(ids_df.shape[0])
            print(f"✅ Reusing image index: {image_index_path} (dim={image_dim}, count={image_count})")
        else:
            cache_cfg = (s5.get("image_cache", {}) or {})
            cache_enabled = bool(cache_cfg.get("enabled", False))
            cache_dir = str(cache_cfg.get("dir", ""))
            cache_pattern = str(cache_cfg.get("pattern", "{row_idx}.jpg"))
            index_source = str(cache_cfg.get("index_source", "clean_df")).lower()
            fallback_download = bool(cache_cfg.get("fallback_download", False))

            if not cache_enabled:
                raise RuntimeError("stage5.image_cache.enabled must be true (cache-only mode).")
            if not cache_dir:
                raise RuntimeError("stage5.image_cache.dir is required (cache-only mode).")
            if fallback_download:
                raise RuntimeError("stage5.image_cache.fallback_download must be false (cache-only mode).")

            df2 = df.copy().reset_index(drop=True)
            if index_source == "clean_df":
                df2["row_idx"] = np.arange(len(df2), dtype=np.int64)
            else:
                raw_dir = Path(cfg.raw_dir)
                base_products_path = raw_dir / cfg.data_files["products_base"]
                pb = pd.read_parquet(base_products_path, columns=["random_key"])
                pb = pb.rename(columns={"random_key": "base_id"})
                pb["row_idx"] = np.arange(len(pb), dtype=np.int64)
                df2 = df2.merge(pb, on="base_id", how="left")

            def cache_path(row_idx: int) -> Path:
                name = cache_pattern.format(row_idx=row_idx)
                return Path(cache_dir) / name

            sample_paths = [cache_path(k) for k in [0, 1, 2, 10, 100]]
            found_any = any(p.exists() and p.stat().st_size > 0 for p in sample_paths)
            if not found_any:
                print("⚠️ Cache sanity check failed. None of these exist:")
                for p in sample_paths:
                    print(" -", p)
                raise RuntimeError("Cache path/pattern seems wrong. Fix stage5.image_cache.dir or pattern.")

            img_cfg = emb_cfg.get("image", {}) or {}
            image_model_name = str(img_cfg.get("model_name", "openai/clip-vit-base-patch32"))
            img_bs = int(img_cfg.get("batch_size", 32))
            img_norm = bool(img_cfg.get("normalize", True))

            clip_model = CLIPModel.from_pretrained(image_model_name).to(device)
            clip_processor = CLIPProcessor.from_pretrained(image_model_name)
            clip_model.eval()

            row_idxs = df2["row_idx"].to_numpy()

            index: Optional[faiss.Index] = None
            batch_imgs: List[Image.Image] = []
            batch_base_ids: List[str] = []
            image_ids: List[str] = []

            def flush_batch():
                nonlocal index, image_dim
                if not batch_imgs:
                    return
                inputs = clip_processor(images=batch_imgs, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.no_grad():
                    feats = clip_model.get_image_features(**inputs)
                vecs = feats.detach().cpu().numpy().astype(np.float32)
                if use_cosine and img_norm:
                    vecs = _l2_normalize(vecs)
                if index is None:
                    image_dim = int(vecs.shape[1])
                    index = _faiss_index_factory(int(image_dim), metric)
                index.add(vecs)
                image_ids.extend(batch_base_ids)
                batch_imgs.clear()
                batch_base_ids.clear()

            for i in tqdm(range(len(df2)), total=len(df2), desc="Image embed (cache-only)"):
                base_id = str(df2["base_id"].iloc[i])
                r = row_idxs[i]

                if np.isnan(r):
                    missing_cache += 1
                    continue

                p = cache_path(int(r))
                if not p.exists() or p.stat().st_size == 0:
                    missing_cache += 1
                    continue

                try:
                    img = Image.open(p).convert("RGB")
                except Exception:
                    missing_cache += 1
                    continue

                batch_imgs.append(img)
                batch_base_ids.append(base_id)

                if len(batch_imgs) >= img_bs:
                    flush_batch()

            flush_batch()

            if index is None:
                raise RuntimeError("No cached images were embedded. Check stage5.image_cache.dir and naming pattern.")

            faiss.write_index(index, str(image_index_path))
            pd.DataFrame({"base_id": image_ids}).to_parquet(image_idmap_path, index=False)
            image_count = len(image_ids)

            print(f"✅ Saved: {image_index_path}")
            print(f"✅ Saved: {image_idmap_path}")
    else:
        print("Image embedding is disabled (multimodal.enabled=false).")

    meta = {
        "seed": seed,
        "device": device,
        "input_clean_path": input_clean_path,
        "vector_db": {"metric": metric},
        "text": {"count": int(text_count), "dim": int(text_dim or 0), "reused": bool(reuse_text)},
        "image": {
            "enabled": bool(do_image),
            "count": int(image_count),
            "dim": int(image_dim or 0),
            "missing_cache_or_bad": int(missing_cache),
            "reused": bool(reuse_image),
        },
        "outputs": outputs,
        "force": bool(force),
        "config_fingerprint": _sha256_json(
            {
                "embeddings": emb_cfg,
                "vector_db": raw_cfg.get("vector_db", {}),
                "subset": raw_cfg.get("subset", {}),
                "stage5": raw_cfg.get("stage5", {}),
                "multimodal": raw_cfg.get("multimodal", {}),
            }
        ),
        "timestamp": int(time.time()),
    }

    with open(outputs["metadata_path"], "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    report_lines: List[str] = []
    report_lines.append("# Feature Engineering (Stage 5)\n")
    report_lines.append(f"- device: `{device}`\n")
    report_lines.append(f"- metric: `{metric}`\n")
    report_lines.append(f"- text_reused: {bool(reuse_text)}\n")
    report_lines.append(f"- text_count: {text_count}\n")
    report_lines.append(f"- image_reused: {bool(reuse_image)}\n")
    report_lines.append(f"- image_count: {image_count}\n")
    report_lines.append(f"- image_missing_or_bad: {missing_cache}\n")
    save_md(Path(outputs["report_path"]), "\n".join(report_lines))

    print(f"✅ Saved: {outputs['metadata_path']}")
    print(f"✅ Saved: {outputs['report_path']}")


# -------------------------
# Stage 6 (retrieval) - minimal, kept simple
# -------------------------
def _resolve_stage6_outputs(cfg: Config, raw_cfg: Dict[str, Any]) -> Dict[str, str]:
    # Keep compatible with your existing outputs
    return {
        "examples_path": str(Path(cfg.artifacts_dir) / "retrieval_examples.json"),
        "report_path": str(Path(cfg.reports_dir) / "retrieval_models.md"),
    }


def cmd_stage6_retrieval(cfg: Config, raw_cfg: Dict[str, Any], text: Optional[str], image_path: Optional[str]) -> None:
    ensure_dirs(cfg.artifacts_dir, cfg.reports_dir)

    try:
        faiss.omp_set_num_threads(1)
    except Exception:
        pass
    torch.set_num_threads(1)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    metric = str((raw_cfg.get("vector_db", {}) or {}).get("metric", "cosine")).lower()
    use_cosine = (metric != "l2")
    top_k = int((raw_cfg.get("retrieval", {}) or {}).get("top_k", 20))

    outputs5 = _resolve_stage5_outputs(cfg, raw_cfg)
    text_index_path = Path(outputs5["text_index_path"])
    text_idmap_path = Path(outputs5["text_idmap_path"])
    image_index_path = Path(outputs5["image_index_path"])
    image_idmap_path = Path(outputs5["image_idmap_path"])

    if not text_index_path.exists() or not text_idmap_path.exists():
        raise FileNotFoundError("Missing text index artifacts from stage5.")
    idx_text = faiss.read_index(str(text_index_path))
    ids_text = pd.read_parquet(text_idmap_path)["base_id"].astype(str).to_numpy()

    # Load metadata table for pretty outputs
    s5 = raw_cfg.get("stage5", {}) or {}
    input_clean_path = str(s5.get("input_clean_path", str(Path(cfg.processed_dir) / "products_base_clean.parquet")))
    df_meta = pd.read_parquet(input_clean_path)
    df_meta["base_id"] = df_meta["base_id"].astype(str)
    meta_map = df_meta.set_index("base_id", drop=False)

    emb_cfg = raw_cfg.get("embeddings", {}) or {}
    text_cfg = emb_cfg.get("text", {}) or {}
    text_model_name = str(text_cfg.get("model_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))
    text_model = SentenceTransformer(text_model_name, device=device)
    text_model.eval()

    mm_cfg = raw_cfg.get("multimodal", {}) or {}
    fusion = str(mm_cfg.get("fusion", "concat"))
    alpha = float(mm_cfg.get("alpha", 0.5))

    out6 = _resolve_stage6_outputs(cfg, raw_cfg)

    result: Dict[str, Any] = {"device": device, "metric": metric, "top_k": top_k}

    def pack_hit(base_id: str, score: float) -> Dict[str, Any]:
        if base_id in meta_map.index:
            r = meta_map.loc[base_id]
            return {
                "base_id": base_id,
                "score": float(score),
                "persian_name": str(r.get("persian_name", "")),
                "english_name": str(r.get("english_name", "")),
                "image_url": str(r.get("image_url", "")),
                "price_min": None if pd.isna(r.get("price_min", np.nan)) else float(r.get("price_min")),
                "price_median": None if pd.isna(r.get("price_median", np.nan)) else float(r.get("price_median")),
                "member_count": None if pd.isna(r.get("member_count", np.nan)) else float(r.get("member_count")),
                "brand_title": str(r.get("brand_title", "")),
                "category_title": str(r.get("category_title", "")),
            }
        return {"base_id": base_id, "score": float(score)}

    # Text only
    if text:
        qv = text_model.encode([text], convert_to_numpy=True, normalize_embeddings=False).astype(np.float32)
        if use_cosine:
            qv = _l2_normalize(qv)
        D, I = idx_text.search(qv, top_k)
        hits = [pack_hit(str(ids_text[i]), float(D[0, j])) for j, i in enumerate(I[0]) if i >= 0]
        result["text_only"] = {"query": text, "hits": hits}

    # Image only
    if image_path:
        if not image_index_path.exists() or not image_idmap_path.exists():
            raise FileNotFoundError("Missing image index artifacts from stage5.")
        idx_img = faiss.read_index(str(image_index_path))
        ids_img = pd.read_parquet(image_idmap_path)["base_id"].astype(str).to_numpy()

        img_cfg = emb_cfg.get("image", {}) or {}
        image_model_name = str(img_cfg.get("model_name", "openai/clip-vit-base-patch32"))
        clip_model = CLIPModel.from_pretrained(image_model_name).to(device)
        clip_processor = CLIPProcessor.from_pretrained(image_model_name)
        clip_model.eval()

        im = Image.open(image_path).convert("RGB")
        inputs = clip_processor(images=[im], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = clip_model.get_image_features(**inputs)
        qv = feats.detach().cpu().numpy().astype(np.float32)
        if use_cosine:
            qv = _l2_normalize(qv)

        D, I = idx_img.search(qv, top_k)
        hits = [pack_hit(str(ids_img[i]), float(D[0, j])) for j, i in enumerate(I[0]) if i >= 0]
        result["image_only"] = {"query_image_path": str(image_path), "hits": hits}

    # Multimodal
    if text and image_path:
        # Build a small multimodal index on-the-fly from the image subset
        idx_img = faiss.read_index(str(image_index_path))
        ids_img = pd.read_parquet(image_idmap_path)["base_id"].astype(str).to_numpy()

        # Reconstruct vectors from both indices
        # text vectors: need mapping base_id -> vector; we will create dict for only image ids
        id_to_pos_text = {str(b): i for i, b in enumerate(ids_text)}
        mm_ids: List[str] = []
        text_vecs: List[np.ndarray] = []
        img_vecs: List[np.ndarray] = []

        for b in ids_img:
            pos = id_to_pos_text.get(str(b), None)
            if pos is None:
                continue
            tv = idx_text.reconstruct(int(pos))
            iv = idx_img.reconstruct(int(len(mm_ids))) if False else None  # placeholder

        # Proper reconstruct for image vectors
        # ids_img aligns with idx_img order, so reconstruct by that index
        mm_ids = []
        tvs = []
        ivs = []
        for j, b in enumerate(ids_img):
            pos = id_to_pos_text.get(str(b), None)
            if pos is None:
                continue
            tv = idx_text.reconstruct(int(pos))
            iv = idx_img.reconstruct(int(j))
            tvs.append(tv.astype(np.float32))
            ivs.append(iv.astype(np.float32))
            mm_ids.append(str(b))

        if len(mm_ids) == 0:
            raise RuntimeError("No overlap between text and image indexes for multimodal.")

        tvs = np.vstack(tvs).astype(np.float32)
        ivs = np.vstack(ivs).astype(np.float32)
        if use_cosine:
            tvs = _l2_normalize(tvs)
            ivs = _l2_normalize(ivs)

        if fusion == "weighted_sum":
            if tvs.shape[1] != ivs.shape[1]:
                raise RuntimeError("weighted_sum requires equal dims. Use concat or project to same dim.")
            mm_vecs = alpha * tvs + (1.0 - alpha) * ivs
            if use_cosine:
                mm_vecs = _l2_normalize(mm_vecs)
        else:
            mm_vecs = np.hstack([tvs, ivs]).astype(np.float32)
            if use_cosine:
                mm_vecs = _l2_normalize(mm_vecs)

        mm_dim = int(mm_vecs.shape[1])
        mm_index = _faiss_index_factory(mm_dim, metric)
        mm_index.add(mm_vecs)

        # Build query mm vector
        q_text = text_model.encode([text], convert_to_numpy=True, normalize_embeddings=False).astype(np.float32)
        if use_cosine:
            q_text = _l2_normalize(q_text)

        img_cfg = emb_cfg.get("image", {}) or {}
        image_model_name = str(img_cfg.get("model_name", "openai/clip-vit-base-patch32"))
        clip_model = CLIPModel.from_pretrained(image_model_name).to(device)
        clip_processor = CLIPProcessor.from_pretrained(image_model_name)
        clip_model.eval()

        im = Image.open(image_path).convert("RGB")
        inputs = clip_processor(images=[im], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = clip_model.get_image_features(**inputs)
        q_img = feats.detach().cpu().numpy().astype(np.float32)
        if use_cosine:
            q_img = _l2_normalize(q_img)

        if fusion == "weighted_sum":
            if q_text.shape[1] != q_img.shape[1]:
                raise RuntimeError("weighted_sum requires equal dims. Use concat or project to same dim.")
            q_mm = alpha * q_text + (1.0 - alpha) * q_img
            if use_cosine:
                q_mm = _l2_normalize(q_mm)
        else:
            q_mm = np.hstack([q_text, q_img]).astype(np.float32)
            if use_cosine:
                q_mm = _l2_normalize(q_mm)

        D, I = mm_index.search(q_mm, top_k)
        hits = [pack_hit(str(mm_ids[i]), float(D[0, j])) for j, i in enumerate(I[0]) if i >= 0]
        result["multimodal"] = {
            "fusion": fusion,
            "mm_dim": mm_dim,
            "mm_count": len(mm_ids),
            "query": {"text": text, "image_path": str(image_path)},
            "hits": hits,
        }

    # Save outputs
    Path(out6["examples_path"]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    rep: List[str] = []
    rep.append("# Retrieval Models (Stage 6)\n")
    rep.append(f"- device: `{device}`\n")
    rep.append(f"- metric: `{metric}`\n")
    rep.append(f"- top_k: {top_k}\n")

    if "text_only" in result:
        rep.append("\n## Text Only\n")
        rep.append(f"- query: `{result['text_only']['query']}`\n")
        rep.append(f"- returned: {len(result['text_only']['hits'])}\n")

    if "image_only" in result:
        rep.append("\n## Image Only\n")
        rep.append(f"- query_image_path: `{result['image_only']['query_image_path']}`\n")
        rep.append(f"- returned: {len(result['image_only']['hits'])}\n")

    if "multimodal" in result:
        rep.append("\n## Multimodal (Text+Image)\n")
        rep.append(f"- fusion: `{result['multimodal']['fusion']}`\n")
        rep.append(f"- mm_dim: {result['multimodal']['mm_dim']}\n")
        rep.append(f"- mm_count: {result['multimodal']['mm_count']}\n")
        rep.append(f"- returned: {len(result['multimodal']['hits'])}\n")

    save_md(Path(out6["report_path"]), "\n".join(rep))

    print(f"✅ Saved: {out6['examples_path']}")
    print(f"✅ Saved: {out6['report_path']}")


# -------------------------
# Stage 7: Hyperparameter Tuning (Optuna)
# -------------------------
def _resolve_stage7_outputs(cfg: Config, raw_cfg: Dict[str, Any]) -> Dict[str, str]:
    s7 = raw_cfg.get("stage7", {}) or {}
    out = s7.get("outputs", {}) or {}
    return {
        "trials_path": str(out.get("trials_path", Path(cfg.artifacts_dir) / "tuning_trials.json")),
        "best_params_path": str(out.get("best_params_path", Path(cfg.artifacts_dir) / "best_params.json")),
        "report_path": str(out.get("report_path", Path(cfg.reports_dir) / "hyperparameter_tuning.md")),
        "convergence_plot_path": str(out.get("convergence_plot_path", Path(cfg.reports_dir) / "tuning_convergence.png")),
    }


def _pick_first_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _build_eval_queries_from_logs(cfg: Config, raw_cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Build (query, base_id) positives from click logs:
      click_final.base_view_id -> views_base.id
      views_base.search_id -> searches.id
      positive base id comes from views_base (base product key column)
    """
    raw_dir = Path(cfg.raw_dir)

    searches = pd.read_parquet(raw_dir / cfg.data_files["searches"])
    views = pd.read_parquet(raw_dir / cfg.data_files["views_base"])
    clicks = pd.read_parquet(raw_dir / cfg.data_files["click_final"])

    s_id = _pick_first_col(searches, ["id", "search_id"])
    s_q = _pick_first_col(searches, ["query", "q", "search_query"])
    v_id = _pick_first_col(views, ["id", "base_view_id"])
    v_sid = _pick_first_col(views, ["search_id"])
    v_base = _pick_first_col(views, ["base_product_rk", "base_product_random_key", "base_random_key", "base_rk", "base_key"])

    c_vid = _pick_first_col(clicks, ["base_view_id", "view_id", "views_base_id"])

    missing = [("searches.id", s_id), ("searches.query", s_q), ("views_base.id", v_id), ("views_base.search_id", v_sid),
               ("views_base.base_product_key", v_base), ("click_final.base_view_id", c_vid)]
    missing = [name for name, col in missing if col is None]
    if missing:
        raise RuntimeError(f"Could not find required columns in logs: {missing}")

    # Join clicks -> views -> searches
    tmp = clicks[[c_vid]].merge(views[[v_id, v_sid, v_base]], left_on=c_vid, right_on=v_id, how="inner")
    tmp = tmp.merge(searches[[s_id, s_q]], left_on=v_sid, right_on=s_id, how="inner")

    out = tmp[[s_q, v_base]].rename(columns={s_q: "query", v_base: "base_id"}).copy()
    out["query"] = out["query"].astype(str)
    out["base_id"] = out["base_id"].astype(str)
    out = out[(out["query"].str.len() > 0) & (out["base_id"].str.len() > 0)].drop_duplicates()
    return out.reset_index(drop=True)


def _compute_metrics_from_hits(hit_ids: np.ndarray, pos_sets: List[set]) -> Dict[str, float]:
    # hit_ids: [N, K] of base_id strings
    N, K = hit_ids.shape
    recall = 0.0
    mrr = 0.0
    for i in range(N):
        pos = pos_sets[i]
        found_rank = None
        for r in range(K):
            if hit_ids[i, r] in pos:
                found_rank = r + 1
                break
        if found_rank is not None:
            recall += 1.0
            mrr += 1.0 / float(found_rank)
    recall /= float(N) if N else 1.0
    mrr /= float(N) if N else 1.0
    return {"recall": float(recall), "mrr": float(mrr)}


def cmd_stage7_tune(cfg: Config, raw_cfg: Dict[str, Any]) -> None:
    ensure_dirs(cfg.artifacts_dir, cfg.reports_dir)

    try:
        import optuna  # type: ignore
    except Exception as e:
        raise RuntimeError("Optuna is required for stage7. Install: pip install optuna") from e

    try:
        faiss.omp_set_num_threads(1)
    except Exception:
        pass
    torch.set_num_threads(1)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    metric = str((raw_cfg.get("vector_db", {}) or {}).get("metric", "cosine")).lower()
    use_cosine = (metric != "l2")

    # Load stage5 artifacts (text index + ids)
    out5 = _resolve_stage5_outputs(cfg, raw_cfg)
    text_index_path = Path(out5["text_index_path"])
    text_idmap_path = Path(out5["text_idmap_path"])
    if not text_index_path.exists() or not text_idmap_path.exists():
        raise FileNotFoundError("Missing Stage 5 text artifacts. Run stage5_embed first.")

    idx_text = faiss.read_index(str(text_index_path))
    ids_text = pd.read_parquet(text_idmap_path)["base_id"].astype(str).to_numpy()
    available_ids = set(ids_text.tolist())

    # Build eval dataset from logs
    df_pos = _build_eval_queries_from_logs(cfg, raw_cfg)

    tune_cfg = raw_cfg.get("tuning", {}) or {}
    sample_seed = int(tune_cfg.get("sample_seed", raw_cfg.get("project", {}).get("seed", cfg.seed)))
    rng = np.random.default_rng(sample_seed)

    # Group positives by query
    grouped = df_pos.groupby("query")["base_id"].apply(list).reset_index()
    grouped["pos"] = grouped["base_id"].apply(lambda xs: sorted({x for x in xs if x in available_ids}))
    grouped = grouped.drop(columns=["base_id"])
    min_pos = int(tune_cfg.get("min_pos_per_query", 1))
    grouped = grouped[grouped["pos"].apply(lambda x: len(x) >= min_pos)].reset_index(drop=True)

    if len(grouped) == 0:
        raise RuntimeError("No evaluation queries left after filtering. Check logs vs built index coverage.")

    eval_max = int(tune_cfg.get("eval_max_queries", 5000))
    if len(grouped) > eval_max:
        idxs = rng.choice(len(grouped), size=eval_max, replace=False)
        grouped = grouped.iloc[np.sort(idxs)].reset_index(drop=True)

    queries = grouped["query"].astype(str).tolist()
    pos_sets = [set(x) for x in grouped["pos"].tolist()]

    # Encode queries once
    emb_cfg = raw_cfg.get("embeddings", {}) or {}
    text_cfg = emb_cfg.get("text", {}) or {}
    text_model_name = str(text_cfg.get("model_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))
    text_bs = int(text_cfg.get("batch_size", 64))
    text_norm = bool(text_cfg.get("normalize", True))

    text_model = SentenceTransformer(text_model_name, device=device)
    text_model.eval()

    q_vecs = text_model.encode(
        queries,
        batch_size=text_bs,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    ).astype(np.float32)
    if use_cosine and text_norm:
        q_vecs = _l2_normalize(q_vecs)

    # Tuning space
    tune_top_k = bool(tune_cfg.get("tune_top_k", True))
    top_k_low, top_k_high = tune_cfg.get("top_k_range", [5, 50])
    top_k_low, top_k_high = int(top_k_low), int(top_k_high)

    objective = str(tune_cfg.get("objective", "mrr")).lower()
    objective_k = int(tune_cfg.get("objective_k", 10))
    n_trials = int(tune_cfg.get("n_trials", 25))

    # Note: alpha is only meaningful for multimodal weighted_sum; we still record it if enabled
    tune_alpha = bool(tune_cfg.get("tune_alpha", False))
    alpha_low, alpha_high = tune_cfg.get("alpha_range", [0.1, 0.9])
    alpha_low, alpha_high = float(alpha_low), float(alpha_high)

    def eval_at_k(k: int) -> Dict[str, float]:
        k = int(k)
        D, I = idx_text.search(q_vecs, k)
        hit_ids = np.empty((I.shape[0], I.shape[1]), dtype=object)
        for i in range(I.shape[0]):
            for j in range(I.shape[1]):
                ii = int(I[i, j])
                hit_ids[i, j] = ids_text[ii] if ii >= 0 else ""
        return _compute_metrics_from_hits(hit_ids, pos_sets)

    trials_out: List[Dict[str, Any]] = []

    def objective_fn(trial: "optuna.Trial") -> float:
        if tune_top_k:
            k = trial.suggest_int("top_k", top_k_low, top_k_high)
        else:
            k = int((raw_cfg.get("retrieval", {}) or {}).get("top_k", 20))

        # Keep fairness by evaluating at fixed objective_k, but ensure we retrieve at least that many
        k_eval = max(k, objective_k)
        m = eval_at_k(k_eval)

        score = float(m["mrr"] if objective == "mrr" else m["recall"])
        trial.set_user_attr("recall", m["recall"])
        trial.set_user_attr("mrr", m["mrr"])
        trial.set_user_attr("k_eval", k_eval)

        if tune_alpha:
            a = trial.suggest_float("alpha", alpha_low, alpha_high)
            trial.set_user_attr("alpha", a)

        trials_out.append(
            {
                "number": int(trial.number),
                "params": dict(trial.params),
                "metrics": {"recall": float(m["recall"]), "mrr": float(m["mrr"]), "k_eval": int(k_eval)},
                "score": float(score),
            }
        )
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective_fn, n_trials=n_trials)

    best_params = dict(study.best_params)
    best_value = float(study.best_value)

    out7 = _resolve_stage7_outputs(cfg, raw_cfg)
    Path(out7["trials_path"]).write_text(json.dumps(trials_out, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(out7["best_params_path"]).write_text(
        json.dumps({"best_params": best_params, "best_value": best_value, "objective": objective, "objective_k": objective_k}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Convergence plot
    import matplotlib.pyplot as plt  # local import

    ys = [t["score"] for t in trials_out]
    best_so_far = []
    cur = -1e18
    for y in ys:
        cur = max(cur, y)
        best_so_far.append(cur)

    plt.figure()
    plt.plot(range(len(ys)), ys, marker="o", linewidth=1)
    plt.title("Optuna Trials Score")
    plt.xlabel("trial")
    plt.ylabel("score")
    plt.tight_layout()
    plt.savefig(out7["convergence_plot_path"])
    plt.close()

    plt.figure()
    plt.plot(range(len(best_so_far)), best_so_far, marker="o", linewidth=1)
    plt.title("Best-So-Far Convergence")
    plt.xlabel("trial")
    plt.ylabel("best_score")
    plt.tight_layout()
    plt.savefig(Path(out7["convergence_plot_path"]).with_name("tuning_best_so_far.png"))
    plt.close()

    # Report
    lines: List[str] = []
    lines.append("# Hyperparameter Tuning (Stage 7)\n")
    lines.append(f"- device: `{device}`\n")
    lines.append(f"- metric: `{metric}`\n")
    lines.append(f"- eval_queries: {len(queries)}\n")
    lines.append(f"- objective: `{objective}` @k={objective_k}\n")
    lines.append(f"- trials: {n_trials}\n")
    lines.append("\n## Search Space\n")
    if tune_top_k:
        lines.append(f"- top_k: [{top_k_low}, {top_k_high}]\n")
    else:
        lines.append(f"- top_k: fixed ({(raw_cfg.get('retrieval', {}) or {}).get('top_k', 20)})\n")
    if tune_alpha:
        lines.append(f"- alpha: [{alpha_low}, {alpha_high}] (recorded)\n")
    else:
        lines.append("- alpha: disabled\n")

    lines.append("\n## Best Params\n")
    lines.append("```json\n" + json.dumps(best_params, ensure_ascii=False, indent=2) + "\n```\n")
    lines.append(f"- best_value: {best_value:.6f}\n")

    lines.append("\n## Outputs\n")
    lines.append(f"- trials: `{out7['trials_path']}`\n")
    lines.append(f"- best_params: `{out7['best_params_path']}`\n")
    lines.append(f"- convergence_plot: `{out7['convergence_plot_path']}`\n")
    lines.append(f"- best_so_far_plot: `{str(Path(out7['convergence_plot_path']).with_name('tuning_best_so_far.png'))}`\n")

    save_md(Path(out7["report_path"]), "\n".join(lines))

    print(f"✅ Saved: {out7['trials_path']}")
    print(f"✅ Saved: {out7['best_params_path']}")
    print(f"✅ Saved: {out7['report_path']}")
    print(f"✅ Saved: {out7['convergence_plot_path']}")
    print(f"✅ Saved: {str(Path(out7['convergence_plot_path']).with_name('tuning_best_so_far.png'))}")

# -------------------------
# Stage 8: Evaluation
# -------------------------
def _resolve_stage8_outputs(cfg: Config, raw_cfg: Dict[str, Any]) -> Dict[str, str]:
    s8 = raw_cfg.get("stage8", {}) or {}
    out = s8.get("outputs", {}) or {}
    return {
        "report_path": str(out.get("report_path", Path(cfg.reports_dir) / "evaluation.md")),
        "results_path": str(out.get("results_path", Path(cfg.artifacts_dir) / "eval_results.json")),
    }


def _dcg_binary(rels: List[int]) -> float:
    # DCG with binary relevance: sum(rel_i / log2(i+2))
    dcg = 0.0
    for i, r in enumerate(rels):
        if r:
            dcg += 1.0 / np.log2(i + 2.0)
    return float(dcg)


def _ndcg_at_k(hit_ids: List[str], pos: set, k: int) -> float:
    k = int(k)
    hits_k = hit_ids[:k]
    rels = [1 if h in pos else 0 for h in hits_k]
    dcg = _dcg_binary(rels)

    ideal_len = min(len(pos), k)
    if ideal_len == 0:
        return 0.0
    idcg = _dcg_binary([1] * ideal_len)
    return float(dcg / idcg) if idcg > 0 else 0.0


def _mrr_at_k(hit_ids: List[str], pos: set, k: int) -> float:
    k = int(k)
    for i, h in enumerate(hit_ids[:k]):
        if h in pos:
            return float(1.0 / (i + 1))
    return 0.0


def _precision_at_k(hit_ids: List[str], pos: set, k: int) -> float:
    k = int(k)
    if k <= 0:
        return 0.0
    hits_k = hit_ids[:k]
    tp = sum(1 for h in hits_k if h in pos)
    return float(tp / k)


def _recall_at_k(hit_ids: List[str], pos: set, k: int) -> float:
    k = int(k)
    if len(pos) == 0:
        return 0.0
    hits_k = hit_ids[:k]
    tp = sum(1 for h in hits_k if h in pos)
    return float(tp / len(pos))


def cmd_stage8_evaluate(cfg: Config, raw_cfg: Dict[str, Any]) -> None:
    ensure_dirs(cfg.artifacts_dir, cfg.reports_dir)

    try:
        faiss.omp_set_num_threads(1)
    except Exception:
        pass
    torch.set_num_threads(1)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    metric = str((raw_cfg.get("vector_db", {}) or {}).get("metric", "cosine")).lower()
    use_cosine = (metric != "l2")

    # ---- Load stage5 text artifacts ----
    out5 = _resolve_stage5_outputs(cfg, raw_cfg)
    text_index_path = Path(out5["text_index_path"])
    text_idmap_path = Path(out5["text_idmap_path"])
    if not text_index_path.exists() or not text_idmap_path.exists():
        raise FileNotFoundError("Missing Stage 5 text artifacts. Run stage5_embed first.")

    idx_text = faiss.read_index(str(text_index_path))
    ids_text = pd.read_parquet(text_idmap_path)["base_id"].astype(str).to_numpy()
    available_ids = set(ids_text.tolist())

    # ---- Build eval positives from logs ----
    df_pos = _build_eval_queries_from_logs(cfg, raw_cfg)

    s8 = raw_cfg.get("stage8", {}) or {}
    eval_cfg = s8.get("eval", {}) or {}
    max_q = int(eval_cfg.get("max_queries", 5000))
    min_pos = int(eval_cfg.get("min_pos_per_query", 1))
    sample_seed = int(eval_cfg.get("sample_seed", raw_cfg.get("project", {}).get("seed", cfg.seed)))
    use_best = bool(eval_cfg.get("use_best_params_if_available", True))
    qualitative_n = int(eval_cfg.get("qualitative_examples", 10))

    # group positives by query, filter by index coverage
    grouped = df_pos.groupby("query")["base_id"].apply(list).reset_index()
    grouped["pos"] = grouped["base_id"].apply(lambda xs: sorted({x for x in xs if x in available_ids}))
    grouped = grouped.drop(columns=["base_id"])
    grouped = grouped[grouped["pos"].apply(lambda x: len(x) >= min_pos)].reset_index(drop=True)

    if len(grouped) == 0:
        raise RuntimeError("No evaluation queries left after filtering. Check logs vs built index coverage.")

    rng = np.random.default_rng(sample_seed)
    if len(grouped) > max_q:
        idxs = rng.choice(len(grouped), size=max_q, replace=False)
        grouped = grouped.iloc[np.sort(idxs)].reset_index(drop=True)

    queries = grouped["query"].astype(str).tolist()
    pos_sets = [set(x) for x in grouped["pos"].tolist()]

    # ---- Determine k_list and retrieval_k ----
    k_list = (raw_cfg.get("evaluation", {}) or {}).get("k_list", [5, 10, 20])
    k_list = [int(k) for k in k_list]
    k_list = sorted(list({k for k in k_list if k > 0}))
    if not k_list:
        k_list = [10, 20]

    # by default retrieve up to max(k_list)
    retrieve_k = max(k_list)

    # if best_params.json exists and enabled, use that top_k too
    best_params_path = Path(cfg.artifacts_dir) / "best_params.json"
    best_params = None
    if use_best and best_params_path.exists():
        try:
            best_params = json.loads(best_params_path.read_text(encoding="utf-8")).get("best_params", None)
            if isinstance(best_params, dict) and "top_k" in best_params:
                retrieve_k = max(retrieve_k, int(best_params["top_k"]))
        except Exception:
            best_params = None

    # ---- Encode queries ----
    emb_cfg = raw_cfg.get("embeddings", {}) or {}
    text_cfg = emb_cfg.get("text", {}) or {}
    text_model_name = str(text_cfg.get("model_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))
    text_bs = int(text_cfg.get("batch_size", 64))
    text_norm = bool(text_cfg.get("normalize", True))

    text_model = SentenceTransformer(text_model_name, device=device)
    text_model.eval()

    q_vecs = text_model.encode(
        queries,
        batch_size=text_bs,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    ).astype(np.float32)
    if use_cosine and text_norm:
        q_vecs = _l2_normalize(q_vecs)

    # ---- Search once at retrieve_k ----
    D, I = idx_text.search(q_vecs, int(retrieve_k))

    # convert hits to base_id lists
    hits_ids: List[List[str]] = []
    hits_scores: List[List[float]] = []
    for qi in range(I.shape[0]):
        ids_row: List[str] = []
        sc_row: List[float] = []
        for j in range(I.shape[1]):
            ii = int(I[qi, j])
            if ii < 0:
                continue
            ids_row.append(str(ids_text[ii]))
            sc_row.append(float(D[qi, j]))
        hits_ids.append(ids_row)
        hits_scores.append(sc_row)

    # ---- Compute metrics ----
    summary: Dict[str, Any] = {
        "device": device,
        "metric": metric,
        "num_queries": len(queries),
        "retrieve_k": int(retrieve_k),
        "k_list": k_list,
        "best_params_used": ({"top_k": best_params["top_k"]} if (isinstance(best_params, dict) and "top_k" in best_params) else None),
        "metrics": {},
    }

    per_query: List[Dict[str, Any]] = []

    # aggregate accumulators
    agg = {k: {"precision": 0.0, "recall": 0.0, "mrr": 0.0, "ndcg": 0.0} for k in k_list}

    for qi, q in enumerate(queries):
        pos = pos_sets[qi]
        h_ids = hits_ids[qi]

        q_metrics = {}
        for k in k_list:
            p = _precision_at_k(h_ids, pos, k)
            r = _recall_at_k(h_ids, pos, k)
            m = _mrr_at_k(h_ids, pos, k)
            n = _ndcg_at_k(h_ids, pos, k)

            agg[k]["precision"] += p
            agg[k]["recall"] += r
            agg[k]["mrr"] += m
            agg[k]["ndcg"] += n

            q_metrics[str(k)] = {"precision": p, "recall": r, "mrr": m, "ndcg": n}

        per_query.append(
            {
                "query": q,
                "positives": sorted(list(pos)),
                "hits": [{"base_id": bid, "score": float(s)} for bid, s in zip(h_ids, hits_scores[qi])],
                "metrics": q_metrics,
            }
        )

    N = float(len(queries)) if queries else 1.0
    for k in k_list:
        summary["metrics"][str(k)] = {
            "precision": agg[k]["precision"] / N,
            "recall": agg[k]["recall"] / N,
            "mrr": agg[k]["mrr"] / N,
            "ndcg": agg[k]["ndcg"] / N,
        }

    # ---- Qualitative examples: best/worst by ndcg@max_k ----
    max_k = max(k_list)
    scored = []
    for item in per_query:
        nd = float(item["metrics"][str(max_k)]["ndcg"])
        scored.append((nd, item))
    scored.sort(key=lambda x: x[0])

    worst = [x[1] for x in scored[:qualitative_n]]
    best = [x[1] for x in scored[-qualitative_n:]][::-1]

    outputs8 = _resolve_stage8_outputs(cfg, raw_cfg)
    out_obj = {"summary": summary, "per_query": per_query, "qualitative": {"best": best, "worst": worst}}
    Path(outputs8["results_path"]).write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Write report ----
    lines: List[str] = []
    lines.append("# Evaluation (Stage 8)\n")
    lines.append(f"- device: `{device}`\n")
    lines.append(f"- metric: `{metric}`\n")
    lines.append(f"- queries_evaluated: {len(queries)}\n")
    lines.append(f"- retrieve_k: {retrieve_k}\n")
    if best_params is not None:
            bp_show = dict(best_params)
            bp_show.pop("alpha", None)
            lines.append(f"- best_top_k_used: `{json.dumps(bp_show, ensure_ascii=False)}`\n")
    lines.append("\n## Metrics (mean over queries)\n")
    for k in k_list:
        m = summary["metrics"][str(k)]
        lines.append(f"### @k={k}\n")
        lines.append(f"- Precision@{k}: {m['precision']:.6f}\n")
        lines.append(f"- Recall@{k}: {m['recall']:.6f}\n")
        lines.append(f"- MRR@{k}: {m['mrr']:.6f}\n")
        lines.append(f"- NDCG@{k}: {m['ndcg']:.6f}\n")

    def _fmt_example_block(title: str, items: List[Dict[str, Any]]):
        lines.append(f"\n## {title}\n")
        show_k = min(10, retrieve_k)
        for ex in items[:qualitative_n]:
            lines.append(f"**Query:** `{ex['query']}`")
            lines.append(f"- Positives (sample): {ex['positives'][:10]}")
            lines.append(f"- Top-{show_k} hits:")
            for h in ex["hits"][:show_k]:
                lines.append(f"  - {h['base_id']} (score={h['score']:.4f})")
            lines.append(f"- NDCG@{max_k}: {ex['metrics'][str(max_k)]['ndcg']:.4f}")
            lines.append("")

    _fmt_example_block("Worst Queries (by NDCG)", worst)
    _fmt_example_block("Best Queries (by NDCG)", best)

    lines.append("\n## Outputs\n")
    lines.append(f"- results_json: `{outputs8['results_path']}`\n")
    lines.append(f"- report_md: `{outputs8['report_path']}`\n")

    save_md(Path(outputs8["report_path"]), "\n".join(lines))

    print(f"✅ Saved: {outputs8['results_path']}")
    print(f"✅ Saved: {outputs8['report_path']}")

# -------------------------
# Main
# -------------------------
def main() -> None:
    parser = argparse.ArgumentParser(prog="phase1.py")

    parser.add_argument(
        "command",
        choices=[
            "init",
            "check",
            "stage2_schema",
            "stage2_unify",
            "stage4_clean",
            "stage5_embed",
            "stage6_retrieval",
            "stage7_tune",
            "stage8_evaluate",
        ],
    )
    parser.add_argument("--config", required=True)

    parser.add_argument("--force", action="store_true", help="Force recompute embeddings even if outputs exist")

    # Stage 6 inputs
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)

    args = parser.parse_args()
    cfg = load_config(args.config)

    with open(args.config, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}

    set_seed(cfg.seed)
    ensure_dirs(cfg.raw_dir, cfg.processed_dir, cfg.artifacts_dir, cfg.reports_dir)

    if args.command == "init":
        cmd_init(cfg, args.config)
    elif args.command == "check":
        cmd_check(cfg)
    elif args.command == "stage2_schema":
        cmd_stage2_schema(cfg)
    elif args.command == "stage2_unify":
        cmd_stage2_unify(cfg)
    elif args.command == "stage4_clean":
        cmd_stage4_clean(cfg, raw_cfg)
    elif args.command == "stage5_embed":
        cmd_stage5_embed(cfg, raw_cfg, force=bool(args.force))
    elif args.command == "stage6_retrieval":
        cmd_stage6_retrieval(cfg, raw_cfg, text=args.text, image_path=args.image)
    elif args.command == "stage7_tune":
        cmd_stage7_tune(cfg, raw_cfg)
    elif args.command == "stage8_evaluate":
        cmd_stage8_evaluate(cfg, raw_cfg)

if __name__ == "__main__":
    main()