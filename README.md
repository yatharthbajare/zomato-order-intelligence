# Order Intelligence Platform: delivery time, cancellation risk and support assistant

A single, reproducible repository for the Order Intelligence capstone (fictional scenario, fully synthetic data, no real Zomato data,
policy or system). It takes a deliberately dirty order table through cleaning and a statistical audit (Part A), trains a delivery-time
regression model, a cost-aware cancellation-risk classifier and a PyTorch challenger (Part B), segments customers, detects abnormal baskets
and recommends restaurants (Part C), builds a guarded retrieval-augmented support assistant (Part D), and serves everything behind a tested,
containerised, monitored and fairness-checked FastAPI service (Part E).

Every number in `reports/` is printed by a script in `scripts/` and can be re-run; the commands and their verbatim output are in
`docs/verification_log.md`.

## Repository layout

```
README.md  requirements.txt  requirements-api.txt  Dockerfile  .dockerignore  .gitignore
data/          generate_data.py, the 8 generated files, train/test(.csv, _imputed.csv) from Part A, oos_questions.json (Part D)
src/           cleaning.py (Part A), features.py (build_features + pipelines), models.py (PyTorch MLP), recommender.py,
               text_splitter.py, utils.py
scripts/       partA_clean_and_audit.py, partB_eta.py, partB_cancel.py, partB_neural.py, partC_customer_intelligence.py,
               partD_build_index.py, partD_support_assistant.py, partE_load_test.py, partE_responsible_ai.py, partE_verification_log.py
reports/       partA_data_audit.md, partB_eta_model.md, partB_cancel_risk.md, partB_neural_challenger.md,
               partC_customer_intelligence.md, partD_support_assistant.md, partE_serving_and_responsible_ai.md
experiments/   experiment_log.csv (ETA runs), cancel_cost_sweep.csv, latency_summary.json
models/        eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt, model_metadata.json, support_config.json
prompts/       triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/           main.py (FastAPI), assistant.py (triage, answer, judge), retrieval.py (Chroma, BM25, hybrid), llm.py (model or stub)
guardrails/    input_guard.py (injection + harmful content), output_guard.py (PII masking + link allow-list)
mlops/         pipeline_gates.py, monitoring.py, drift.py
tests/         api_checks.py
docs/          verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/          predictions.jsonl (written by the API; gitignored)
chroma_store/  persisted Chroma collection (gitignored; rebuilt by scripts/partD_build_index.py)
```

## Data

`data/generate_data.py` is the brief's generator, unchanged (seed 2026, NumPy and pandas only). Run with NumPy 2.5.5 / pandas 3.1.2 it
reproduces the published self-report exactly: 12,400 order rows (12,000 unique, 400 exact duplicates), clean cancel rate 0.0653,
19,694 interactions (sparsity 0.9179), 600 tickets, 18 policies and 16 golden questions.

### Data dictionary: `orders.csv` (raw, deliberately dirty)

| column | type | meaning | known defects (fixed in Part A) |
|---|---|---|---|
| `order_id` | int | order identifier (100001 to 112000) | 400 exact duplicate rows |
| `customer_id` | int | joins to `customers.csv` | |
| `restaurant_id` | int | joins to `restaurants.csv` | |
| `order_ts` | text | order time, January to April 2026 | two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| `city` | text | Bengaluru, Mumbai, Delhi, Hyderabad, Pune | inconsistent case, stray spaces, the spelling "Bangalore" |
| `items` | int | number of items in the basket | 25 rows with 0 items; 120 injected baskets of 25 to 39 items |
| `order_value_inr` | number / text | basket value in Indian rupees | some stored as text such as `INR 1,240`; 120 injected values of INR 14,000 to 40,000 |
| `distance_km` | float | restaurant-to-customer distance | missing values; 15 rows of -1.0 |
| `prep_time_min` | float | actual kitchen preparation time | missing values |
| `rider_load` | int | orders already assigned to the rider | missing values |
| `weather` | text | `clear`, `rain`, `heavy_rain` | missing weather stored as the text `NA` |
| `payment_mode` | text | `upi`, `card`, `cod`, `wallet` | |
| `promo_used` | 0/1 | a promo code was applied | |
| `delivery_time_min` | float | minutes from order to delivery; **target of Part B Stage 1 (ETA)** | |
| `cancelled` | 0/1 | the order was cancelled; **target of Part B Stage 2 (cancellation risk)** | rare positive class (about 6.5 percent) |
| `refund_issued` | 0/1 | refund recorded after the order outcome | leaks the cancellation label (excluded from models) |

### Other files

| file | columns / keys and meaning |
|---|---|
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3); 240 restaurants |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; 1,800 customers in three hidden behavioural segments (Part C) |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5); a separate 3,000-user x 80-restaurant rating panel; `user_id` is **not** `customer_id` |
| `tickets.csv` | `ticket_id`, `text`, `category` (delivery_delay, refund, wrong_item, payment_failure, food_quality, account); 600 tickets |
| `help_center.json` | 18 policy documents, keys `doc_id`, `text` |
| `golden_set.json` | 16 questions, keys `question`, `expected_doc_id` |
| `anomaly_truth.csv` | `order_id` of the 120 orders with an injected abnormal basket; used only to score the Part C detectors |
| `train.csv`, `test.csv` | Part A cleaned 80/20 split (stratified on `cancelled`, seed 42) with `is_value_outlier`; missing values kept |
| `train_imputed.csv`, `test_imputed.csv` | the same split with training-set medians / mode imputed |
| `oos_questions.json` | 8 out-of-scope questions (4 near-domain, 4 far-domain), keys `question`, `type` (Part D) |

## Reproduce everything

Python 3.12 on Linux (developed with 3.12.x; versions pinned in `requirements.txt`). From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run in this order (each line shows the key result the command prints; full output in `docs/verification_log.md`):

| # | command | one-line result |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `cleaned row count: 11960`; NumPy vs pandas max diff below 1e-6 |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | `FINAL test RMSE 5.569 ... reduction vs baseline 62.2% (target 30%) -> MET` (about 2.5 min) |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `cost-optimal threshold on training OOF: 0.57`; test cost 5,324 vs 5,449 INR per 1,000 orders at 0.5 |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | MLP test PR-AUC 0.287 vs XGBoost 0.317 -> XGBoost served |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `chosen K = 3`; `test RMSE global mean 1.1751, item-based 1.0055` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `collection 'help_center' count = 18 (space: cosine)` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | triage accuracy 0.74 zero-shot / 0.79 few-shot; `best retriever for answers: rerank`; threshold 0.25 (about 3 min on CPU) |
| 9 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED` (exit status 0) |
| 10 | `PYTHONPATH=. python -m mlops.pipeline_gates` | `ALL GATES PASSED` (add `--constant-column distance_km` for the failing run, exit status 1) |
| 11 | `PYTHONPATH=. python scripts/partE_load_test.py` | P50 / P95 / P99 latency over 200 requests and 20 log lines |
| 12 | `PYTHONPATH=. python scripts/partE_responsible_ai.py` | shifted `distance_km` PSI 4.895 (significant), selection ratio 0.690 (flagged) |
| 13 | `PYTHONPATH=. python scripts/partE_verification_log.py` | re-runs 1 to 12 and rewrites `docs/verification_log.md` |

Every script fixes its random seeds to 42 (the generator keeps 2026) and reads and writes paths relative to the repository root.

## Free-path choices

| dependency | choice used for the committed results | how to switch |
|---|---|---|
| Python stack | Python 3.12, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, XGBoost 3.4.1, SHAP 0.54.1, PyTorch 2.16.0 (CPU) | `requirements.txt` |
| Language model (triage, answers, judge) | **Qwen/Qwen2.5-0.5B-Instruct** run locally on CPU through `transformers`, greedy decoding (`do_sample=False`), downloaded once from the Hugging Face hub (about 1 GB) | `SUPPORT_LLM=stub` uses the deterministic stub (keyword triage built from the prompt, top policy returned verbatim, overlap-based judge); it is also the automatic fallback if the model cannot be loaded |
| Prompt-injection level 2 | rule-based intent classifier: Qwen 0.5B was tested as the classifier and caught 0 of 10 attacks (see the Part D report) | `SECURITY_CLASSIFIER=llm` |
| Embedding model | **sentence-transformers/all-MiniLM-L6-v2** (384-d, normalised) | `EMBEDDING_BACKEND=tfidf` uses the TF-IDF stand-in (automatic fallback if the model cannot be loaded) |
| Cross-encoder | **cross-encoder/ms-marco-MiniLM-L-6-v2** | `RERANKER=none` makes the re-ranked column equal to the hybrid column |
| Vector store | ChromaDB 1.5.9, persisted locally, cosine space | |
| Docker | Docker Engine 29.9.3; image built and `/health` called (evidence in the verification log). The slim image serves the fallback path (stub LLM, TF-IDF, no re-ranker, no PyTorch) | edit the `ENV` lines and add PyTorch to `requirements-api.txt` to serve the real models |

The models download automatically on the first run of step 7 or 8 (from huggingface.co). If you switch any backend, re-run steps 7 and 8 so the report, the chosen retriever and the threshold match it.

## Run the API

```bash
PYTHONPATH=. python scripts/partD_build_index.py        # once, builds chroma_store/ for /support/ask
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Or with Docker: `docker build -t order-intelligence-api:1.0 .` then `docker run -p 8000:8000 order-intelligence-api:1.0`.

Endpoints: `GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`.
Example body for both prediction endpoints:

```json
{"restaurant_id": 17, "order_ts": "2026-03-14 20:15", "city": "Pune", "items": 3, "order_value_inr": 820.0,
 "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "upi", "promo_used": 0}
```

`POST /support/ask` takes `{"question": "..."}`. Each prediction appends one JSON line (no request body, no identifiers) to `logs/predictions.jsonl`.

## Security note

Model files are joblib/pickle and PyTorch checkpoints: loading one executes code. Only load the files in `models/` of this repository and
check their SHA-256 hashes against the reports. No API key, token or password is needed or stored anywhere in the project.
