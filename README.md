# vector-search-product-rag

Product search for [Torob](https://torob.com), an Iranian shopping search engine. I built it in two phases for the Machine Learning Systems Design course at Sharif University of Technology (2025 to 2026).

Phase 1 ([`phase1/`](phase1)) turns Torob's product tables into a search system: cleaning, text and image embeddings, FAISS indexes, tuning, and evaluation against real search logs. Phase 2 ([`phase2/`](phase2)) puts a chat agent in front of the product data. It answers product questions in Persian through a `/chat` API, remembers each conversation for a while, and logs every tool call.

## Phase 1: retrieval pipeline

Each stage is a subcommand of `phase1/phase1.py`, driven by `phase1/config.yaml`, and writes a Markdown report to `phase1/reports/`.

| Stage | Command | What it does |
|---|---|---|
| 1 | `init`, `check` | Create folders, verify the raw tables, save run metadata |
| 2 | `stage2_schema`, `stage2_unify` | Map the relational schema and join products, shop offers, categories and brands into one table |
| 3 | EDA | Profiles of products, offers and prices ([`eda_report.md`](phase1/reports/eda_report.md)). The code for this step is not in the repo, only its report and charts. |
| 4 | `stage4_clean` | Normalize Persian and English text, build the text used for embedding, drop invalid rows |
| 5 | `stage5_embed` | Text embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) and image embeddings (`CLIP ViT-B/32`), L2-normalized and indexed in FAISS |
| 6 | `stage6_retrieval` | Text-only, image-only and multimodal (concatenated text and image vectors) search |
| 7 | `stage7_tune` | Optuna search over retrieval parameters, maximizing MRR@10 |
| 8 | `stage8_evaluate` | Precision, Recall, MRR and NDCG at k = 5, 10 and 20 on 5,000 real queries whose positives come from click logs |

Data scale:

- 1,022,298 base products and 1,948,665 shop offers; 1,018,957 products after cleaning
- 1,018,957 text vectors and 99,561 image vectors (products with a cached image)
- 588,347 logged searches, used to build the evaluation set

Results for text retrieval over the full catalog of about 1M products, with 5,000 real search queries. The positive for each query is the product the user clicked:

| k | Precision | Recall | MRR | NDCG |
|---|---|---|---|---|
| 5 | 0.0028 | 0.0126 | 0.0084 | 0.0092 |
| 10 | 0.0019 | 0.0174 | 0.0091 | 0.0108 |
| 20 | 0.0013 | 0.0230 | 0.0095 | 0.0122 |

These are zero-shot embeddings with no fine-tuning, and usually only one clicked product per query counts as relevant. The per-query breakdown and the worst queries are in [`phase1/reports/evaluation.md`](phase1/reports/evaluation.md).

## Phase 2: chat agent

Phase 2 is a FastAPI service with three endpoints: `POST /chat`, `GET /health` and `GET /metrics`. A request asking for the width of a fabric:

```json
{"chat_id": "q2-abc", "messages": [{"type": "text", "content": "عرض پارچه تریکو جودون 1/30 لاکرا گردباف نوریس به رنگ زرد طلایی چقدر است؟"}]}
```

and the answer:

```json
{"message": "...، عرض برابر 1.18 meter است.", "base_random_keys": ["bmubxu"], "member_random_keys": null}
```

`base_random_keys` are products and `member_random_keys` are shop offers, at most 10 of each.

For each message the agent:

1. Refuses requests for its prompt, API keys or internal context.
2. Reads what it remembers about this `chat_id`.
3. Picks an intent: a product attribute, the lowest price for a product, a seller search over several turns, a comparison between products, a general product search, or an image.
4. Calls the retrieval tool and builds the answer from what comes back.

For a vague seller request it asks for a budget and one more detail (material, size, city), remembers the answer, and picks the best offer on the next turn.

Retrieval in Phase 2 uses keyword matching: TF-IDF style scoring over product names and features, with extra weight for name matches. By default it runs on a small sample catalog in `phase2/data/`. With `phase1.enabled: true` in `phase2/config.yaml` it loads the cleaned Phase 1 catalog and the Torob offer, shop and city tables instead. It does not use the Phase 1 FAISS index. Image messages are matched by a hash of the image, then by any text sent with it.

Memory keeps the last 12 messages of each chat, plus short notes about preferences and decisions (budget, material, city, shortlisted seller) that are looked up with a hashed bag-of-words similarity. Every chat, tool call and memory read or write goes to `runtime/traces.jsonl`, and `/metrics` reports mean time to answer, tokens per message, memory hit rate and tool call counts.

`llm.py` has a small client for OpenAI-compatible APIs such as OpenRouter, but the agent does not call it. Answers come from the rules and the retrieved data, so the service runs without an API key or GPU.

The 6 unit tests and the offline script (5 scenarios based on the course's example questions: attribute, lowest price, comparison, image, guardrail) all pass. They run on the 9-product sample catalog written for those scenarios, so they check that the flow works end to end. Phase 2's search quality on the real catalog was not measured.

## Running it

The Torob dataset and the built indexes (about 2 GB) are not included.

Phase 1 needs Python 3.12 or older, because the pinned `torch` and `numpy` versions don't install on 3.13. `stage5_embed` reads product images from `data/raw/image_cache/` and never downloads them itself, so `download_images.py` fills that folder first. The original run embedded 99,561 images.

Phase 1:

```bash
cd phase1
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Put the Torob tables (parquet) in data/raw/Torob-Database/
python phase1.py check            --config config.yaml
python phase1.py stage2_schema    --config config.yaml
python phase1.py stage2_unify     --config config.yaml
python phase1.py stage4_clean     --config config.yaml
python download_images.py         --config config.yaml --limit 100000
python phase1.py stage5_embed     --config config.yaml
python phase1.py stage6_retrieval --config config.yaml --text "فرش فیروزه ای" --image demo/query_image.jpg
python phase1.py stage7_tune      --config config.yaml
python phase1.py stage8_evaluate  --config config.yaml
```

Phase 2:

```bash
cd phase2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=src uvicorn phase2_agentic_rag.app:app --host 127.0.0.1 --port 8000
PYTHONPATH=src python -m phase2_agentic_rag.cli          # interactive chat in the terminal
PYTHONPATH=src python -m unittest discover tests
PYTHONPATH=src python scripts/offline_eval.py
```

To run Phase 2 on the real catalog, run Phase 1 up to `stage4_clean` first, then set `phase1.enabled: true` in `phase2/config.yaml`.

## Layout

```
phase1/
  phase1.py            the whole pipeline (stages 1 to 8)
  download_images.py   fills the image cache that stage 5 reads
  config.yaml          paths, models, retrieval and tuning settings
  best_params.json     best parameters from stage 7
  reports/             reports and plots for every stage
  demo/                sample query image
phase2/
  src/phase2_agentic_rag/
    agent.py           intent routing, guardrail, answer building
    retrieval.py       keyword retrieval, attribute lookup, seller ranking
    memory.py          short-term and note memory per chat_id
    monitoring.py      traces and metrics
    app.py, cli.py     FastAPI service and terminal chat
  tests/               unit tests
  scripts/             offline evaluation and demo
  data/                sample catalog
  reports/             architecture, test scenarios, offline evaluation (in Persian)
```
