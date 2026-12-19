# Part E: Serving, MLOps, monitoring and responsible AI

Produced by `scripts/partE_load_test.py` and `scripts/partE_responsible_ai.py`; command outputs are pasted verbatim in `docs/verification_log.md`.

## 1. API (`app/main.py`)

FastAPI with `GET /`, `GET /health` (`{"status": "ok"}`), `GET /info` (model names, versions, raw inputs and feature lists, threshold,
support-assistant configuration), `POST /predict/eta` (`eta_minutes`, `model_version`), `POST /predict/cancel-risk` (`cancel_probability`,
`flag` at the saved threshold 0.57, `threshold`, `model_version`), `POST /support/ask` (`answer`, `refused`, `sources`, guardrail decisions:
input guard -> moderation -> threshold guard -> output guard) and `GET /metrics`. Request bodies are Pydantic models: `items` 1 to 100,
`weather` one of clear / rain / heavy_rain, `city` one of the five cities, `payment_mode` one of four, `promo_used` 0 or 1, positive
`distance_km` and `order_value_inr`, and a validated `order_ts`; no customer identifier and no `prep_time_min` are accepted (leakage register).
Both models are loaded once in the start-up lifespan. Both saved pipelines begin with
`FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so serving uses the same feature code and the frozen training counts
(no training-serving skew). `tests/api_checks.py` asserts 200s, 422 for invalid bodies, API = offline predictions within 1e-9 for five test rows,
and that an injection attempt is refused; its output is in the verification log.

Model versions: ETA `eta-bb61a79e` (Lasso), cancel-risk `cancel-e4146474` ((e) XGBoost, scale_pos_weight).

## 2. Packaging

`requirements.txt` pins every package the code imports (full reproduction, including PyTorch, `transformers` and `sentence-transformers` for
the optional local-model path). The `Dockerfile` starts from `python:3.12-slim`, sets `WORKDIR /app`, copies and installs
`requirements-api.txt` (the pinned subset the API needs; no PyTorch, so no multi-gigabyte CUDA layers) before copying the code, sets the Part D
fallback backends (`SUPPORT_LLM=stub`, `EMBEDDING_BACKEND=tfidf`, `RERANKER=none`), rebuilds the Chroma store and starts `uvicorn app.main:app --host 0.0.0.0 --port 8000`. Build and run evidence is in the verification log.

## 3. Release gates (`mlops/pipeline_gates.py`)

Data-quality gate on `data/train.csv` (no missing values after the pipeline's imputation, exactly 18 features / 35 encoded columns,
binary `cancelled`, no constant feature, minority share at least 5 percent), model gate (ETA test RMSE at least 30 percent below the
mean baseline, cancel-risk PR-AUC at least twice the positive rate, no NaN probabilities) and output gate (labels only 0/1, all ETAs positive).
The script exits with status 1 if any gate fails; the verification log shows a passing run and a failing run on a copy of the training data
with `distance_km` made constant. The 5 percent minority threshold is a command-line parameter (`--min-minority-share`) because cancellations
are naturally rare: a rare event is not a data defect, and a fixed rule tuned for balanced problems would block every honest retrain of a
rare-event model, so the team relaxes it deliberately (and records why) instead of resampling the data to pass.

## 4. Structured logging and metrics (`mlops/monitoring.py`)

Every prediction writes one JSON line to `logs/predictions.jsonl` (gitignored) with timestamp, model version, endpoint, prediction,
confidence (cancel-risk: max(p, 1 - p); ETA: the +/- 1 RMSE half-width in minutes; support: top retrieval similarity) and latency; the request body,
identifiers and any key are never written. Metrics: a counter (total predictions 200, errors 0 in the load test; 422s are counted
as errors), a gauge (share of the last 100 cancel-risk predictions that were flagged: 0.16) and a latency
distribution. Latency over 200 simulated requests (90 ETA, 90 cancel-risk, 20 support questions):

| measure | p50_ms | p95_ms | p99_ms | mean_ms |
|---|---|---|---|---|
| in-handler latency (model + guards) | 13.02 | 2,161.57 | 5,572.13 | 317.17 |
| client round trip (TestClient) | 16.51 | 2,164.98 | 5,577.34 | 320.65 |

By endpoint (from the log lines of the same run):

| endpoint | requests | p50_ms | p95_ms | p99_ms |
|---|---|---|---|---|
| /predict/cancel-risk | 90 | 13.57 | 17.53 | 20.07 |
| /predict/eta | 90 | 12.33 | 15.42 | 18.13 |
| /support/ask | 20 | 2,189.33 | 5,852.73 | 7,511.46 |

The prediction endpoints answer in milliseconds; `/support/ask` runs a 0.5B language model on CPU and dominates the tail, so it should
run on its own workers (or a GPU) with its own latency budget. The P99 matters more than the average because the slowest 1 percent of requests is what real customers experience at checkout at peak
hours (thousands of orders an hour means dozens of customers every hour hit the tail), and an average hides those spikes completely.
Twenty sample log lines are pasted in the verification log.

## 5. Drift detection (`mlops/drift.py`)

Reference `data/train.csv`. KS = two-sample Kolmogorov-Smirnov; PSI with 10 reference-quantile bins (duplicate edges dropped; the
number of bins actually used is shown), 1e-4 for empty bins. Weather PSI uses the four categories clear, rain, heavy_rain and missing
(missing weather: 193 of 9,568 training rows, 46 of 2,392 test rows).
Status: no drift (PSI below 0.1), monitor (0.1 to 0.2), significant drift (above 0.2).

### (a) training versus test

| feature | model_use | bins_used | ks_statistic | ks_p_value | psi | status |
|---|---|---|---|---|---|---|
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear/rain/heavy_rain/missing) | model feature | 4 |  |  | 0.0007 | no drift |

### (b) training versus shifted test copy

The shifted copy adds 4 km to `distance_km` and relabels randomly chosen (seed 42) non-heavy-rain rows, including rows with missing
weather, as `heavy_rain` until it is 25 percent of rows: 184 -> 598 of 2,392 (414 rows relabelled).

| feature | model_use | bins_used | ks_statistic | ks_p_value | psi | status |
|---|---|---|---|---|---|---|
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear/rain/heavy_rain/missing) | model feature | 4 |  |  | 0.2333 | significant drift |

The unshifted test set shows no feature above 0.1, while the shifted set flags `distance_km` (PSI 4.89) and weather
(PSI 0.23) as significant drift, exactly the two inputs that were changed. `promo_used` collapses to a single bin,
so its PSI is 0 by definition and the KS test is its only check. `prep_time_min` is monitored as a data input although it is not a model feature.

**Retraining rule.** If any model input shows PSI above 0.2 for two consecutive weekly windows, or the weekly ETA RMSE or cancel PR-AUC
measured on matured labels moves more than 10 percent from its release value, we retrain on the latest 16 weeks and release only if all three
gates pass. PSI between 0.1 and 0.2 opens an investigation ticket but does not trigger retraining on its own.

## 6. Responsible AI

### (i) Fairness of the cancel-risk flag by city (test set, threshold 0.57)

| city | orders | positives | selection_rate | tpr | fpr | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1892 | 0.6061 | 0.1608 | 0.2041 |
| Delhi | 450 | 25 | 0.1578 | 0.5600 | 0.1341 | 0.1972 |
| Hyderabad | 426 | 29 | 0.1831 | 0.6897 | 0.1461 | 0.2564 |
| Mumbai | 525 | 29 | 0.2286 | 0.6897 | 0.2016 | 0.1667 |
| Pune | 473 | 41 | 0.1903 | 0.5366 | 0.1574 | 0.2444 |

* Demographic parity difference (max - min selection rate): **0.0708**
* Equal-opportunity difference (max - min true-positive rate): **0.1531**
* Selection ratio (lowest / highest selection rate): **0.690** -> **flagged** (below 0.80)

Interpretation: Mumbai is flagged most often (22.9%) and Delhi least
(15.8%); that ratio is what trips the 0.80 rule. City is not a model input, so any gap comes from how distance, payment mode, weather and basket value differ between
cities. Each city has only about 31 actual cancellations in the test set, so one or two orders move a city's TPR by several points;
differences of this size are within sampling noise and should be re-checked on a larger window before acting. A mitigation would be
city-specific thresholds chosen to equalise the true-positive rate; the trade-off is a higher total cost (each city moves away from the
single cost-optimal threshold) and the operational complexity of explaining why the same order is flagged in one city but not another.

### (ii) Privacy

| file | column(s) / key(s) | class | reason |
|---|---|---|---|
| restaurants.csv | restaurant_id | non-identifying (person) | identifies a business, not a person |
| restaurants.csv | cuisine / rating / avg_prep_min / price_tier | non-identifying | business attributes |
| customers.csv | customer_id | direct identifier | stable key that points to one customer |
| customers.csv | city | quasi-identifier | location; narrows a person down when combined |
| customers.csv | monthly_orders / avg_order_value_inr | quasi-identifier | behavioural profile can single out a customer |
| customers.csv | promo_share / late_night_share | quasi-identifier | habits; combined with city they can re-identify |
| orders.csv | order_id | direct identifier | links to exactly one customer's order |
| orders.csv | customer_id | direct identifier | links to a person |
| orders.csv | restaurant_id | quasi-identifier | with time and distance it localises where someone ate |
| orders.csv | order_ts | quasi-identifier | exact time of a personal event |
| orders.csv | city | quasi-identifier | location |
| orders.csv | distance_km | quasi-identifier | distance from a known restaurant approximates a home address |
| orders.csv | order_value_inr / payment_mode | quasi-identifier | spending and payment habits |
| orders.csv | items / prep_time_min / rider_load / weather / promo_used | non-identifying | operational or environmental |
| orders.csv | delivery_time_min / cancelled / refund_issued | non-identifying | outcomes; sensitive only if linked to an id |
| anomaly_truth.csv | order_id | direct identifier | points to specific orders |
| interactions.csv | user_id | direct identifier | key of one panel member |
| interactions.csv | restaurant_id | quasi-identifier | taste profile across restaurants can single out a user |
| interactions.csv | rating | non-identifying | opinion score |
| tickets.csv | ticket_id | direct identifier | links to the customer who wrote it |
| tickets.csv | text | direct identifier (potentially) | free text can contain names, phone numbers or addresses |
| tickets.csv | category | non-identifying | label |
| help_center.json | doc_id / text | non-identifying | public policy text |
| golden_set.json | question / expected_doc_id | non-identifying | synthetic evaluation questions |

Pseudonymisation replaces an identifier with a token (for example a keyed hash) that can be linked back to the person by whoever holds the key,
so the data are still personal data. Anonymisation removes or aggregates identifying information so that no one can link the record to a person
by any reasonably likely means. **Decision:** prediction logs store identifiers **not at all**. The API does not accept a customer identifier, and
the log holds only model version, endpoint, prediction, confidence and latency, which is enough to monitor drift, latency and flag rates. If a support
investigation ever needs to join a log line to an order, the order id would be added as a keyed HMAC pseudonym with the key kept outside the log
store and a 30-day retention, never in clear text.

### (iii) Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` (intended use, training data, overall and segment metrics, limitations,
ethical considerations) and `docs/decisions.md` (decision records and a risk register).

### (iv) Human oversight

Bands come from the Stage 2 out-of-fold cost sweep (`experiments/cancel_cost_sweep.csv`). The high band starts at the cost-optimal threshold
for a human call (INR 15 per call, INR 120 per missed cancellation): **0.57**. The medium band starts at the threshold that minimises the
same sweep re-costed for an automated confirmation message, assumed to cost INR 2 and to recover half of what a call recovers (INR 60):
**0.22**. Volumes are the share of test orders in each band, scaled to 1,000 orders.

| band | probability_range | action | orders_per_1000 | cancellations_per_1000 | contact_cost_inr_per_1000 | cost_if_cancellations_missed_inr_per_1000 |
|---|---|---|---|---|---|---|
| low | [0.00, 0.22) | no action | 420.6 | 6.7 | 0.0 | 802.7 |
| medium | [0.22, 0.57) | proactive confirmation message (automated, INR 2) | 388.4 | 18.8 | 776.8 | 2,257.5 |
| high | [0.57, 1.00) | human support call before dispatch (INR 15) | 191.1 | 40.1 | 2,865.8 | 4,816.1 |

Cost implication: per 1,000 orders the high band costs about INR 2,866 in calls and the medium band about INR 777
in messages, against INR 7,074 of wasted dispatches if the cancellations in those two bands went unnoticed.
A human makes the final call in the high band; the model never cancels or refuses an order on its own.
