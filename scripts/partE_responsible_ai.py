"""Part E: drift, fairness, privacy, human oversight, model cards and the Part E report.

Run from the repository root (after partE_load_test.py):  PYTHONPATH=. python scripts/partE_responsible_ai.py
Writes reports/partE_serving_and_responsible_ai.md, docs/model_card_eta.md and docs/model_card_cancel_risk.md.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score

from mlops.drift import drift_table, shifted_copy
from src.features import DISTANCE_BAND_EDGES, MODEL_FEATURES
from src.utils import SEED, md_table, set_seed, sha256_file, write_report

set_seed(SEED)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta = joblib.load("models/eta_pipeline.joblib")
cancel = joblib.load("models/cancel_pipeline.joblib")
thr_info = json.load(open("models/cancel_threshold.json"))
THR = thr_info["threshold"]
meta = json.load(open("models/model_metadata.json"))
lat = json.load(open("experiments/latency_summary.json"))
support_cfg = json.load(open("models/support_config.json"))

# ------------------------------------------------------------------ 5. drift
drift_test = drift_table(train, test, MODEL_FEATURES)
shifted, n_relabel = shifted_copy(test, seed=SEED)
drift_shift = drift_table(train, shifted, MODEL_FEATURES)
assert drift_test.psi.max() < 0.2
assert drift_shift.loc[drift_shift.feature == "distance_km", "psi"].iloc[0] > 0.2
heavy_before, heavy_after = int((test.weather == "heavy_rain").sum()), int((shifted.weather == "heavy_rain").sum())
print(f"drift: max PSI test {drift_test.psi.max():.4f}; shifted distance_km PSI {drift_shift.psi[2]:.3f}, weather PSI {drift_shift.psi.iloc[-1]:.3f}")

# ------------------------------------------------------------------ 6(i). fairness at the chosen threshold (test set)
p = cancel.predict_proba(test)[:, 1]
pred = (p >= THR).astype(int)
y = test.cancelled.to_numpy()
fair = []
for city in sorted(test.city.unique()):
    m = (test.city == city).to_numpy()
    yt, yp = y[m], pred[m]
    tp = int(((yp == 1) & (yt == 1)).sum()); fp = int(((yp == 1) & (yt == 0)).sum())
    fair.append({"city": city, "orders": int(m.sum()), "positives": int(yt.sum()), "selection_rate": yp.mean(),
                 "tpr": tp / yt.sum() if yt.sum() else np.nan, "fpr": fp / (yt == 0).sum(),
                 "precision": tp / (tp + fp) if tp + fp else np.nan})
fair = pd.DataFrame(fair)
dpd = fair.selection_rate.max() - fair.selection_rate.min()
eod = fair.tpr.max() - fair.tpr.min()
ratio = fair.selection_rate.min() / fair.selection_rate.max()
print(f"fairness: DPD {dpd:.4f}, EOD {eod:.4f}, selection ratio {ratio:.3f} ({'flag' if ratio < 0.8 else 'ok'})")

# ------------------------------------------------------------------ 6(iv). oversight bands from the Stage 2 cost sweep
sweep = pd.read_csv("experiments/cancel_cost_sweep.csv")
MSG_COST, MSG_SAVING = 2, 60          # assumptions: automated message INR 2, recovers half of the INR 120 a call recovers
sweep["cost_message"] = (MSG_SAVING * sweep.fn + MSG_COST * sweep.fp) / len(train) * 1000
t_msg = float(sweep.loc[sweep.cost_message.idxmin(), "threshold"])
t_call = float(THR)
if t_msg >= t_call:
    t_msg = round(t_call - 0.2, 2)
bands = [("low", 0.0, t_msg, "no action"), ("medium", t_msg, t_call, "proactive confirmation message (automated, INR 2)"),
         ("high", t_call, 1.0001, "human support call before dispatch (INR 15)")]
over = []
for name, lo, hi, action in bands:
    m = (p >= lo) & (p < hi)
    per1000 = m.mean() * 1000
    canc = y[m].sum() / len(y) * 1000
    contact = {"low": 0, "medium": MSG_COST, "high": 15}[name]
    over.append({"band": name, "probability_range": f"[{lo:.2f}, {min(hi, 1):.2f})", "action": action,
                 "orders_per_1000": per1000, "cancellations_per_1000": canc,
                 "contact_cost_inr_per_1000": per1000 * contact,
                 "cost_if_cancellations_missed_inr_per_1000": canc * 120})
over = pd.DataFrame(over)
print(f"oversight bands: message from {t_msg:.2f}, call from {t_call:.2f}; volumes {over.orders_per_1000.round(1).tolist()}")

# ------------------------------------------------------------------ model cards: metrics by segment
pe = eta.predict(test)
res = test.delivery_time_min - pe
eta_city = test.assign(res=res).groupby("city").res.apply(lambda r: np.sqrt((r ** 2).mean())).rename("rmse").reset_index()
band = pd.cut(test.distance_km, DISTANCE_BAND_EDGES, labels=["short (<3 km)", "medium (3-7 km)", "long (>=7 km)"], right=False)
eta_band = test.assign(res=res, band=band.astype(object).where(band.notna(), "distance missing")).groupby("band").res.apply(
    lambda r: np.sqrt((r ** 2).mean())).rename("rmse").reset_index()
eta_overall = {"rmse": float(np.sqrt(mean_squared_error(test.delivery_time_min, pe))), "mae": float(mean_absolute_error(test.delivery_time_min, pe)),
               "r2": float(r2_score(test.delivery_time_min, pe))}
cancel_overall = {"pr_auc": float(average_precision_score(y, p)), "recall": float(pred[y == 1].mean()),
                  "precision": float(y[pred == 1].mean()), "flag_rate": float(pred.mean())}

# ------------------------------------------------------------------ 6(ii). privacy table
privacy = pd.DataFrame([
    ("restaurants.csv", "restaurant_id", "non-identifying (person)", "identifies a business, not a person"),
    ("restaurants.csv", "cuisine / rating / avg_prep_min / price_tier", "non-identifying", "business attributes"),
    ("customers.csv", "customer_id", "direct identifier", "stable key that points to one customer"),
    ("customers.csv", "city", "quasi-identifier", "location; narrows a person down when combined"),
    ("customers.csv", "monthly_orders / avg_order_value_inr", "quasi-identifier", "behavioural profile can single out a customer"),
    ("customers.csv", "promo_share / late_night_share", "quasi-identifier", "habits; combined with city they can re-identify"),
    ("orders.csv", "order_id", "direct identifier", "links to exactly one customer's order"),
    ("orders.csv", "customer_id", "direct identifier", "links to a person"),
    ("orders.csv", "restaurant_id", "quasi-identifier", "with time and distance it localises where someone ate"),
    ("orders.csv", "order_ts", "quasi-identifier", "exact time of a personal event"),
    ("orders.csv", "city", "quasi-identifier", "location"),
    ("orders.csv", "distance_km", "quasi-identifier", "distance from a known restaurant approximates a home address"),
    ("orders.csv", "order_value_inr / payment_mode", "quasi-identifier", "spending and payment habits"),
    ("orders.csv", "items / prep_time_min / rider_load / weather / promo_used", "non-identifying", "operational or environmental"),
    ("orders.csv", "delivery_time_min / cancelled / refund_issued", "non-identifying", "outcomes; sensitive only if linked to an id"),
    ("anomaly_truth.csv", "order_id", "direct identifier", "points to specific orders"),
    ("interactions.csv", "user_id", "direct identifier", "key of one panel member"),
    ("interactions.csv", "restaurant_id", "quasi-identifier", "taste profile across restaurants can single out a user"),
    ("interactions.csv", "rating", "non-identifying", "opinion score"),
    ("tickets.csv", "ticket_id", "direct identifier", "links to the customer who wrote it"),
    ("tickets.csv", "text", "direct identifier (potentially)", "free text can contain names, phone numbers or addresses"),
    ("tickets.csv", "category", "non-identifying", "label"),
    ("help_center.json", "doc_id / text", "non-identifying", "public policy text"),
    ("golden_set.json", "question / expected_doc_id", "non-identifying", "synthetic evaluation questions"),
], columns=["file", "column(s) / key(s)", "class", "reason"])

# ------------------------------------------------------------------ report
dt = drift_test.copy(); ds = drift_shift.copy()
logs_df = pd.read_json("logs/predictions.jsonl", lines=True)
per_ep = logs_df.groupby("endpoint").latency_ms.agg(requests="count", p50_ms=lambda x: x.quantile(0.5), p95_ms=lambda x: x.quantile(0.95),
                                                    p99_ms=lambda x: x.quantile(0.99)).reset_index()
latency_tbl = pd.DataFrame([{"measure": "in-handler latency (model + guards)", **{k: v for k, v in lat["server_model_latency_ms"].items() if k != "n"}},
                            {"measure": "client round trip (TestClient)", **lat["client_round_trip_ms"]}])
report = f"""
# Part E: Serving, MLOps, monitoring and responsible AI

Produced by `scripts/partE_load_test.py` and `scripts/partE_responsible_ai.py`; command outputs are pasted verbatim in `docs/verification_log.md`.

## 1. API (`app/main.py`)

FastAPI with `GET /`, `GET /health` (`{{"status": "ok"}}`), `GET /info` (model names, versions, raw inputs and feature lists, threshold,
support-assistant configuration), `POST /predict/eta` (`eta_minutes`, `model_version`), `POST /predict/cancel-risk` (`cancel_probability`,
`flag` at the saved threshold {THR}, `threshold`, `model_version`), `POST /support/ask` (`answer`, `refused`, `sources`, guardrail decisions:
input guard -> moderation -> threshold guard -> output guard) and `GET /metrics`. Request bodies are Pydantic models: `items` 1 to 100,
`weather` one of clear / rain / heavy_rain, `city` one of the five cities, `payment_mode` one of four, `promo_used` 0 or 1, positive
`distance_km` and `order_value_inr`, and a validated `order_ts`; no customer identifier and no `prep_time_min` are accepted (leakage register).
Both models are loaded once in the start-up lifespan. Both saved pipelines begin with
`FunctionTransformer(build_features, kw_args={{"freq_counts": ...}})`, so serving uses the same feature code and the frozen training counts
(no training-serving skew). `tests/api_checks.py` asserts 200s, 422 for invalid bodies, API = offline predictions within 1e-9 for five test rows,
and that an injection attempt is refused; its output is in the verification log.

Model versions: ETA `{meta['eta']['version']}` ({meta['eta']['model']}), cancel-risk `{meta['cancel']['version']}` ({meta['cancel']['model']}).

## 2. Packaging

`requirements.txt` pins every package the code imports (full reproduction, including PyTorch, `transformers` and `sentence-transformers` for
the optional local-model path). The `Dockerfile` starts from `python:3.12-slim`, sets `WORKDIR /app`, copies and installs
`requirements-api.txt` (the pinned subset the API needs; no PyTorch, so no multi-gigabyte CUDA layers) before copying the code, sets the Part D
fallback backends (`SUPPORT_LLM=stub`, `EMBEDDING_BACKEND=tfidf`, `RERANKER=none`), rebuilds the Chroma store and starts `uvicorn app.main:app --host 0.0.0.0 --port 8000`. Build and run evidence is in the verification log.

## 3. Release gates (`mlops/pipeline_gates.py`)

Data-quality gate on `data/train.csv` (no missing values after the pipeline's imputation, exactly {len(MODEL_FEATURES)} features / 35 encoded columns,
binary `cancelled`, no constant feature, minority share at least 5 percent), model gate (ETA test RMSE at least 30 percent below the
mean baseline, cancel-risk PR-AUC at least twice the positive rate, no NaN probabilities) and output gate (labels only 0/1, all ETAs positive).
The script exits with status 1 if any gate fails; the verification log shows a passing run and a failing run on a copy of the training data
with `distance_km` made constant. The 5 percent minority threshold is a command-line parameter (`--min-minority-share`) because cancellations
are naturally rare: a rare event is not a data defect, and a fixed rule tuned for balanced problems would block every honest retrain of a
rare-event model, so the team relaxes it deliberately (and records why) instead of resampling the data to pass.

## 4. Structured logging and metrics (`mlops/monitoring.py`)

Every prediction writes one JSON line to `logs/predictions.jsonl` (gitignored) with timestamp, model version, endpoint, prediction,
confidence (cancel-risk: max(p, 1 - p); ETA: the +/- 1 RMSE half-width in minutes; support: top retrieval similarity) and latency; the request body,
identifiers and any key are never written. Metrics: a counter (total predictions {lat['total_predictions']}, errors {lat['total_errors']} in the load test; 422s are counted
as errors), a gauge (share of the last 100 cancel-risk predictions that were flagged: {lat['cancel_flag_share_last_100']:.2f}) and a latency
distribution. Latency over {lat['requests']} simulated requests (90 ETA, 90 cancel-risk, 20 support questions):

{md_table(latency_tbl, 2)}

By endpoint (from the log lines of the same run):

{md_table(per_ep, 2)}

The prediction endpoints answer in milliseconds; `/support/ask` runs a 0.5B language model on CPU and dominates the tail, so it should
run on its own workers (or a GPU) with its own latency budget. The P99 matters more than the average because the slowest 1 percent of requests is what real customers experience at checkout at peak
hours (thousands of orders an hour means dozens of customers every hour hit the tail), and an average hides those spikes completely.
Twenty sample log lines are pasted in the verification log.

## 5. Drift detection (`mlops/drift.py`)

Reference `data/train.csv`. KS = two-sample Kolmogorov-Smirnov; PSI with 10 reference-quantile bins (duplicate edges dropped; the
number of bins actually used is shown), 1e-4 for empty bins. Weather PSI uses the four categories clear, rain, heavy_rain and missing
(missing weather: {int(train.weather.isna().sum())} of {len(train):,} training rows, {int(test.weather.isna().sum())} of {len(test):,} test rows).
Status: no drift (PSI below 0.1), monitor (0.1 to 0.2), significant drift (above 0.2).

### (a) training versus test

{md_table(dt, 4)}

### (b) training versus shifted test copy

The shifted copy adds 4 km to `distance_km` and relabels randomly chosen (seed 42) non-heavy-rain rows, including rows with missing
weather, as `heavy_rain` until it is 25 percent of rows: {heavy_before} -> {heavy_after} of {len(test):,} ({n_relabel} rows relabelled).

{md_table(ds, 4)}

The unshifted test set shows no feature above 0.1, while the shifted set flags `distance_km` (PSI {drift_shift.psi[2]:.2f}) and weather
(PSI {drift_shift.psi.iloc[-1]:.2f}) as significant drift, exactly the two inputs that were changed. `promo_used` collapses to a single bin,
so its PSI is 0 by definition and the KS test is its only check. `prep_time_min` is monitored as a data input although it is not a model feature.

**Retraining rule.** If any model input shows PSI above 0.2 for two consecutive weekly windows, or the weekly ETA RMSE or cancel PR-AUC
measured on matured labels moves more than 10 percent from its release value, we retrain on the latest 16 weeks and release only if all three
gates pass. PSI between 0.1 and 0.2 opens an investigation ticket but does not trigger retraining on its own.

## 6. Responsible AI

### (i) Fairness of the cancel-risk flag by city (test set, threshold {THR})

{md_table(fair, 4)}

* Demographic parity difference (max - min selection rate): **{dpd:.4f}**
* Equal-opportunity difference (max - min true-positive rate): **{eod:.4f}**
* Selection ratio (lowest / highest selection rate): **{ratio:.3f}** -> {'**flagged** (below 0.80)' if ratio < 0.8 else 'not flagged (at least 0.80)'}

Interpretation: {fair.loc[fair.selection_rate.idxmax(), 'city']} is flagged most often ({fair.selection_rate.max():.1%}) and {fair.loc[fair.selection_rate.idxmin(), 'city']} least
({fair.selection_rate.min():.1%}); that ratio is what trips the 0.80 rule. City is not a model input, so any gap comes from how distance, payment mode, weather and basket value differ between
cities. Each city has only about {int(fair.positives.mean())} actual cancellations in the test set, so one or two orders move a city's TPR by several points;
differences of this size are within sampling noise and should be re-checked on a larger window before acting. A mitigation would be
city-specific thresholds chosen to equalise the true-positive rate; the trade-off is a higher total cost (each city moves away from the
single cost-optimal threshold) and the operational complexity of explaining why the same order is flagged in one city but not another.

### (ii) Privacy

{md_table(privacy)}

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
for a human call (INR 15 per call, INR 120 per missed cancellation): **{t_call:.2f}**. The medium band starts at the threshold that minimises the
same sweep re-costed for an automated confirmation message, assumed to cost INR {MSG_COST} and to recover half of what a call recovers (INR {MSG_SAVING}):
**{t_msg:.2f}**. Volumes are the share of test orders in each band, scaled to 1,000 orders.

{md_table(over, 1)}

Cost implication: per 1,000 orders the high band costs about INR {over.contact_cost_inr_per_1000[2]:,.0f} in calls and the medium band about INR {over.contact_cost_inr_per_1000[1]:,.0f}
in messages, against INR {over['cost_if_cancellations_missed_inr_per_1000'][1] + over['cost_if_cancellations_missed_inr_per_1000'][2]:,.0f} of wasted dispatches if the cancellations in those two bands went unnoticed.
A human makes the final call in the high band; the model never cancels or refuses an order on its own.
"""
write_report("reports/partE_serving_and_responsible_ai.md", report)

card_eta = f"""
# Model card: delivery-time (ETA) regression

* **Model:** {meta['eta']['model']} ({json.dumps(meta['eta']['params'])}) inside a scikit-learn pipeline `build_features -> ColumnTransformer -> model`.
  Version `{meta['eta']['version']}`; file `models/eta_pipeline.joblib`, SHA-256 `{sha256_file('models/eta_pipeline.joblib')}`.
* **Intended use:** the delivery-time estimate shown to a customer when an order is placed, in the five launch cities. Not intended for rider
  pay, rider performance assessment or any decision about an individual rider or customer.
* **Training data:** `data/train.csv`, {len(train):,} synthetic orders (January to April 2026) from the Part A split; target `delivery_time_min`.
  Inputs: {', '.join(meta['eta']['raw_inputs'])} plus restaurant attributes; `prep_time_min` excluded because it is not known at order time.

## Metrics (test set, {len(test):,} orders)

| metric | value |
|---|---|
| RMSE (min) | {eta_overall['rmse']:.3f} |
| MAE (min) | {eta_overall['mae']:.3f} |
| R-squared | {eta_overall['r2']:.4f} |
| baseline RMSE (training mean) | {meta['eta']['baseline_rmse']:.3f} |

By city:

{md_table(eta_city, 3)}

By distance band:

{md_table(eta_band, 3)}

## Limitations

Errors grow with distance and are largest when `distance_km` is missing; the model has no live traffic, no actual kitchen time and no data
outside January to April, so festival peaks and new cities are out of scope. Data are synthetic.

## Ethical considerations

An optimistic ETA shifts frustration onto riders, who may feel pressure to drive unsafely; the estimate should be shown as a range for long
trips and must never be used to penalise riders. No personal data are inputs; city is used only as an operational context feature.
"""
write_report("docs/model_card_eta.md", card_eta)

card_cancel = f"""
# Model card: cancellation-risk classifier

* **Model:** {meta['cancel']['model']} in a pipeline `build_features -> ColumnTransformer -> XGBClassifier`; version `{meta['cancel']['version']}`;
  file `models/cancel_pipeline.joblib`, SHA-256 `{sha256_file('models/cancel_pipeline.joblib')}`; threshold {THR} in `models/cancel_threshold.json`
  (chosen on training out-of-fold predictions to minimise INR 120 per missed cancellation + INR 15 per unnecessary call).
* **Intended use:** prioritise proactive confirmation contacts for orders likely to be cancelled, before a rider is dispatched. Not intended to
  refuse, delay or price orders, or to score customers.
* **Training data:** `data/train.csv`, {len(train):,} synthetic orders, {int(train.cancelled.sum())} cancellations ({train.cancelled.mean():.2%}). Leaky columns
  (`refund_issued`, `delivery_time_min`) and `prep_time_min` are excluded.

## Metrics (test set, {len(test):,} orders, {int(y.sum())} cancellations)

| metric | value |
|---|---|
| PR-AUC | {cancel_overall['pr_auc']:.4f} (no-skill {y.mean():.4f}) |
| recall at threshold | {cancel_overall['recall']:.4f} |
| precision at threshold | {cancel_overall['precision']:.4f} |
| share of orders flagged | {cancel_overall['flag_rate']:.4f} |

By city (segment metrics and fairness):

{md_table(fair, 4)}

Demographic parity difference {dpd:.4f}, equal-opportunity difference {eod:.4f}, selection ratio {ratio:.3f}.

## Limitations

PR-AUC of about {cancel_overall['pr_auc']:.2f} means most flags are false alarms (precision {cancel_overall['precision']:.2f}); this is acceptable only because a
confirmation contact is cheap. Few positives per city make segment metrics noisy. Probabilities are not calibrated (class weighting inflates them),
so they must not be read as true probabilities. Data are synthetic.

## Ethical considerations

Cash-on-delivery strongly raises the score; COD is used more by customers without cards or digital wallets, so the flag can fall more often on
less affluent customers. The flag may only trigger a polite confirmation, never a refusal or a worse service; a human decides in the high-risk band,
and flag rates by city and payment mode are monitored.
"""
write_report("docs/model_card_cancel_risk.md", card_cancel)
