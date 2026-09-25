# Product Retrieval and Shopping Agent for Torob

A shopping assistant built on real data from [Torob](https://torob.com), an Iranian shopping search engine. Given a text query or a product photo, it finds matching products in a catalog of about one million items. On top of that search there is a chat agent that answers questions in Persian: how wide a product is, which shop sells it cheapest, which of two products suits a child better.

This was my term project for the Machine Learning Systems Design course at Sharif University of Technology (2025 to 2026). It came in two phases, each with its own spec:

- Phase 1 ([`phase1/`](phase1)): a reproducible data pipeline, text and image embeddings, a vector database and three retrieval baselines (text only, image only, and text plus image), with tuning and evaluation.
- Phase 2 ([`phase2/`](phase2)): an agent that uses the Phase 1 data as a tool, keeps short-term memory for each conversation and answers through a `/chat` API that the course graders call directly.

<img src="docs/screenshots/api-overview.png" width="700" alt="The Phase 2 API in the browser">

## The data

Torob's data is relational and comes in nine tables. Three of them log real user behavior: searches, the product pages opened from each search, and the final click through to a shop. The other six describe the catalog: base products, shop offers, shops, categories, brands and cities.

Products exist at two levels:

- a base product is one real product, such as "iPhone 17 256 GB", with its Persian and English names, category, brand, extra features as JSON and an image URL
- a member product is one shop's offer for that base product, with the shop and the price

Each base product links to its members, and each shop has a city, a rating from 0 to 5 and a flag for Torob's warranty.

| | Rows |
|---|---|
| Base products | 1,022,298 (1,018,957 after cleaning) |
| Shop offers | 1,948,665 |
| Logged searches | 588,347 |

## Phase 1: product retrieval

Each step except the EDA is a subcommand of [`phase1/phase1.py`](phase1/phase1.py). All paths, model names and parameters live in [`phase1/config.yaml`](phase1/config.yaml), the seed is fixed at 42 and library versions are pinned in `requirements.txt`. Each step writes a Markdown report to [`phase1/reports/`](phase1/reports) and the run metadata to `artifacts/`.

| Step | Command | What it does |
|---|---|---|
| Schema and join | `stage2_schema`, `stage2_unify` | Maps the nine tables and joins products, offers, categories and brands into one table |
| EDA | | Row counts, missing values, price distribution, top categories and brands ([`eda_report.md`](phase1/reports/eda_report.md) and charts). The code for this step is not in the repo, only its output. |
| Cleaning | `stage4_clean` | Normalizes Persian and English text, builds one text field per product from its names and features, drops products without an image URL |
| Embeddings | `stage5_embed` | Text: `paraphrase-multilingual-MiniLM-L12-v2`, a multilingual model that covers Persian. Images: `CLIP ViT-B/32`. Vectors are L2-normalized and stored in FAISS indexes. |
| Retrieval | `stage6_retrieval` | Text-only, image-only and multimodal search. The multimodal index concatenates each product's text and image vectors. |
| Tuning | `stage7_tune` | Optuna, 25 trials, maximizing MRR@10 |
| Evaluation | `stage8_evaluate` | Precision, Recall, MRR and NDCG at 5, 10 and 20, plus a list of the worst queries for error analysis |

The text index covers all 1,018,957 products. The image index covers 99,561 of them, the ones whose images were downloaded.

### Evaluation

The test set is 5,000 real queries from the search logs. A product counts as relevant when the user who typed the query went on to click it. Text retrieval over the full catalog of about one million products gives:

| k | Precision | Recall | MRR | NDCG |
|---|---|---|---|---|
| 5 | 0.0028 | 0.0126 | 0.0084 | 0.0092 |
| 10 | 0.0019 | 0.0174 | 0.0091 | 0.0108 |
| 20 | 0.0013 | 0.0230 | 0.0095 | 0.0122 |

These numbers are low, and the setup explains most of it. The embeddings are used as they come, with no fine-tuning on Torob data, and a query usually has a single clicked product as its only correct answer among a million candidates. The per-query results and the worst queries are in [`evaluation.md`](phase1/reports/evaluation.md).

Optuna searched `top_k` and the fusion weight α. The best MRR@10 was 0.00995, at `top_k = 50`. α only affects the weighted-sum fusion mode, and the config uses concatenation, so tuning it did not change the results.

## Phase 2: the chat agent

The agent is a FastAPI service. The course graders talk to it only through `POST /chat`, following the contract in the Phase 2 spec:

```json
{"chat_id": "q2-abc", "messages": [{"type": "text", "content": "عرض پارچه تریکو جودون 1/30 لاکرا گردباف نوریس به رنگ زرد طلایی چقدر است؟"}]}
```

```json
{"message": "...، عرض برابر 1.18 meter است.", "base_random_keys": ["bmubxu"], "member_random_keys": null}
```

A request can hold several messages, text or a base64 image. The reply has a message plus up to 10 base product keys and up to 10 shop offer keys. The grader keeps the same `chat_id` for a whole conversation, so the agent has to remember what was said before. `GET /health` and `GET /metrics` report the service status and the monitoring numbers.

### Scenarios

The spec lists the kinds of requests the agent must handle. The grader never says which kind a request is, so the agent classifies each message itself. All of these run on the included sample catalog and return the keys the spec expects:

| Scenario from the spec | What the agent does | Result |
|---|---|---|
| A feature of one product | Finds the product and reads the feature from its data | "width is 1.18 meter", product `bmubxu` |
| Prices across shops for one product | Finds the product and compares its offers | lowest price 275000, product `mnuvds`, offer `cmertg` |
| Seller hunt over several turns | Asks for a budget and one more detail (material, size, city), then picks one offer | offer `xpjtgd` and no product key, as the spec requires |
| Comparing two products for a use | Looks up each named product and picks one with a reason | product `hhtgaa` |
| Product from an image (bonus) | Matches the image, then any text sent with it | one product key, no message |

It also refuses requests for its prompt, API keys or internal context, and says it is not sure when a question has nothing to do with the products. [`phase2/reports/test_scenarios.md`](phase2/reports/test_scenarios.md) has 10 sample conversations.

The screenshot below is the second turn of a seller hunt. The first message only said the user wanted a desk for everyday writing, and the agent replied by asking for a budget and a preference.

<img src="docs/screenshots/chat-seller-hunt.png" width="700" alt="Second turn of a seller hunt returning one shop offer">

More examples: [feature question](docs/screenshots/chat-attribute.png), [lowest price](docs/screenshots/chat-lowest-price.png), [comparison](docs/screenshots/chat-comparison.png).

### How it works

1. A guardrail check rejects attempts to read the prompt, keys or context.
2. The agent reads its memory for this `chat_id`.
3. It classifies the message: product feature, lowest price, seller hunt, comparison, general product search or image.
4. It calls the retrieval tool and builds the answer only from what comes back.

Retrieval uses keyword matching: TF-IDF style scores over product names and features, with a bonus when the product name appears in the question. By default it searches a small sample catalog in [`phase2/data/`](phase2/data) with 8 products and 11 offers. With `phase1.enabled: true` in [`phase2/config.yaml`](phase2/config.yaml) it loads the cleaned Phase 1 catalog and the Torob offer, shop and city tables instead. It does not use the Phase 1 FAISS index.

Memory has the two parts the spec describes. Short-term memory keeps the last 12 messages of each conversation. Semantic memory keeps notes about preferences, decisions and shortlists (budget, material, city, the chosen offer). Each note has a session id, content, type, creation time, an embedding and a confidence score. The embedding is a 64-dimension hashed bag of words, and notes are looked up by cosine similarity.

Every chat, tool call and memory read or write is logged to `runtime/traces.jsonl`. `/metrics` reports the three numbers the spec asks for: mean time to answer, tokens per message and memory hit rate. A memory read counts as a hit when at least one note scores above the similarity threshold.

### Model setup

The spec asks every project to explain its model choice. This one uses no LLM or VLM at run time. Intent detection and answers come from rules and templates filled with the retrieved data, so the service runs with no API key and no GPU and gives the same answer every time. [`llm.py`](phase2/src/phase2_agentic_rag/llm.py) has a small client for OpenAI-compatible APIs such as OpenRouter (set `PHASE2_LLM_API_KEY`, `PHASE2_LLM_BASE_URL` and `PHASE2_LLM_MODEL`, then `llm.enabled: true`), but the agent does not call it yet.

There is no vision model either. For an image, the agent looks for a product whose image has the same hash, then falls back to any text sent with it, and as a last resort returns the first product in the catalog.

### Testing

6 unit tests and an offline script cover the spec's scenarios, and all pass. They run on the sample catalog, which was written for those scenarios, so they show that each flow works end to end. Search quality on the full catalog was not measured for Phase 2.

## Running it

The Torob dataset and the built indexes (about 2 GB) are not included.

### Phase 1

Use Python 3.12 or older. The pinned `torch` and `numpy` versions don't install on 3.13.

```bash
cd phase1
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Put the nine Torob tables (parquet) in data/raw/Torob-Database/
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

`stage5_embed` reads product images from `data/raw/image_cache/` and never downloads them, so `download_images.py` fills that folder first.

### Phase 2

```bash
cd phase2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=src uvicorn phase2_agentic_rag.app:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000/docs to send requests from the browser, as in the screenshots. The other entry points:

```bash
PYTHONPATH=src python -m phase2_agentic_rag.cli      # chat in the terminal
PYTHONPATH=src python -m unittest discover tests     # unit tests
PYTHONPATH=src python scripts/offline_eval.py        # offline evaluation
```

To run Phase 2 on the real catalog, run Phase 1 through `stage4_clean`, then set `phase1.enabled: true` in `phase2/config.yaml`.

## Layout

```
phase1/
  phase1.py              the pipeline, one subcommand per step
  download_images.py     fills the image cache that stage5_embed reads
  config.yaml            paths, models, retrieval and tuning settings
  best_params.json       best parameters from tuning
  reports/               reports and charts for each step
  demo/                  sample query image
phase2/
  src/phase2_agentic_rag/
    agent.py             guardrail, intent routing, answer building
    retrieval.py         keyword retrieval, feature lookup, offer ranking
    memory.py            short-term and semantic memory per chat_id
    monitoring.py        traces and metrics
    app.py, cli.py       FastAPI service and terminal chat
  tests/                 unit tests
  scripts/               offline evaluation and demo
  data/                  sample catalog
  reports/               architecture, test conversations, offline evaluation (in Persian)
docs/screenshots/        the API screenshots above
```
