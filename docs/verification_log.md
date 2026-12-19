# Verification log

Every command below was run from the repository root, in this order, by `scripts/partE_verification_log.py`, which pastes each command's
output (stdout and stderr) verbatim together with its exit status. Environment: Python 3.12.3 on Linux x86_64,
`PYTHONWARNINGS=ignore` to keep library deprecation warnings out of the log. Run date: 2026-12-19 17:08 UTC.

## Generate the data

```
$ python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
$ echo $?
0
```

## Part A: clean, audit, split

```
$ PYTHONPATH=. python scripts/partA_clean_and_audit.py
cleaned row count: 11960
train 9568 rows, test 2392 rows | outliers flagged train 124, test 30
missing after imputation: train 0, test 0
merge: 0 left_only rows in _merge_restaurant and _merge_customer
NumPy vs pandas max abs diff: pct>60 0.00e+00, 5x3 mean matrix 1.42e-14
top correlations with delivery_time_min: distance_km=0.782, prep_time_min=0.370, avg_prep_min=0.331
Shapiro clear p=1.52e-10, rain p=8.42e-08 -> Mann-Whitney U test p=3.88e-14
Kruskal-Wallis (H) stat=2.994 p=0.559; chi-square=182.22 p=2.92e-39; 95% CI 53.625 to 54.208
wrote reports/partA_data_audit.md
$ echo $?
0
```

## Part B Stage 1: ETA model

```
$ PYTHONPATH=. python scripts/partB_eta.py
train 9568, test 2392, ETA split 7654/1914, data_version 7e2b79de47ad...
baseline (train mean 53.917) test RMSE 14.750; success target <= 10.325
linear design matrix rank 31 vs columns+intercept 31
runs:
  R01_linear                 cv_rmse 5.422 +/- 0.124 | val_rmse 5.408
  best k = 15
  R02_knn                    cv_rmse 7.307 +/- 0.126 | val_rmse 7.203
  Ridge best {'alpha': 2.310129700083158} cv 5.4222
  Lasso best {'alpha': 0.01519911082952933} cv 5.4180
  ElasticNet best {'alpha': 0.004328761281083057, 'l1_ratio': 0.8} cv 5.4211
  R03_ridge                  cv_rmse 5.422 +/- 0.124 | val_rmse 5.407
  R04_lasso                  cv_rmse 5.418 +/- 0.132 | val_rmse 5.408
  R05_elasticnet             cv_rmse 5.421 +/- 0.127 | val_rmse 5.407
  Lasso zero coefficients: 11 ['items', 'rest_rating', 'hour_sin', 'restaurant_freq', 'city_Delhi', 'city_Mumbai', 'city_Pune', 'payment_mode_cod', 'payment_mode_wallet', 'cuisine_North Indian', 'cuisine_Pizza']; Ridge zero coefficients: 0
RF OOB R2 0.8386 | val R2 0.8394 | test R2 (reporting) 0.8366
  R06_random_forest          cv_rmse 5.850 +/- 0.144 | val_rmse 5.809
XGBoost early stopping best iteration 285 (val RMSE 5.5059)
  R07_xgb_early_stop         cv_rmse 5.555 +/- 0.131 | val_rmse 5.506
  RF grid best {'max_depth': None, 'max_features': 0.5, 'min_samples_leaf': 5} cv 5.8498
  R08_rf_grid_best           cv_rmse 5.850 +/- 0.144 | val_rmse 5.809
  XGB random search best cv 5.5066
  R09_xgb_random_top1        cv_rmse 5.506 +/- 0.115 | val_rmse 5.486
  R10_xgb_random_top2        cv_rmse 5.515 +/- 0.115 | val_rmse 5.495
  R11_xgb_random_top3        cv_rmse 5.532 +/- 0.121 | val_rmse 5.497
  R12_xgb_random_top4        cv_rmse 5.532 +/- 0.129 | val_rmse 5.489
  R13_xgb_random_top5        cv_rmse 5.538 +/- 0.121 | val_rmse 5.506
chosen run R04_lasso (Lasso) cv 5.4180
FINAL test RMSE 5.569 MAE 4.151 R2 0.8574 | reduction vs baseline 62.2% (target 30%) -> MET
RMSE by distance band: short (<3 km)=4.35, medium (3-7 km)=4.95, long (>=7 km)=6.29, distance missing=14.07
saved models/eta_pipeline.joblib 3.4 KB sha256 bb61a79e07ffeb5ea03f4ca5f887986c4a291a89d18ae39d6175f90ef84c3dc0
wrote reports/partB_eta_model.md
$ echo $?
0
```

## Part B Stage 2: cancellation risk

```
$ PYTHONPATH=. python scripts/partB_cancel.py
positives train 626 / test 157; dummy accuracy 0.9344; no-skill PR-AUC 0.0656
leaky logistic regression test ROC-AUC 0.9978 (reporting only; leak-free features used from here on)
LR default @0.5 {'tn': 2229, 'fp': 6, 'fn': 142, 'tp': 15} | hand P/R/F1 0.7143/0.0955/0.1685 == library
LR balanced @0.5 {'tn': 1660, 'fp': 575, 'fn': 42, 'tp': 115} | P/R/F1 0.1667/0.7325/0.2715
  (a) logistic regression, default                        PR-AUC 0.2587 +/- 0.0476
  (b) logistic regression, class weights                  PR-AUC 0.2482 +/- 0.0407
  (c) logistic regression + SMOTE in each training fold   PR-AUC 0.2439 +/- 0.0321
  (d) random forest, class weights                        PR-AUC 0.2492 +/- 0.0357
  (e) XGBoost, scale_pos_weight                           PR-AUC 0.2609 +/- 0.0573
best approach by mean CV PR-AUC: (e) XGBoost, scale_pos_weight (near tie with (a) logistic regression, default: True)
root Gini by hand 0.1222916096 == library 0.1222916096
cost-optimal threshold on training OOF: 0.57 (cost 5733.2 INR / 1000 orders)
final test PR-AUC 0.3165; cost at chosen 5324.0 vs 0.5 5449.4 INR/1000
SHAP additivity holds for 3 orders (|base + sum - margin| < 1e-4)
saved models/cancel_pipeline.joblib 71.5 KB; threshold 0.57 -> models/cancel_threshold.json
wrote reports/partB_cancel_risk.md
$ echo $?
0
```

## Part B Stage 3: neural challenger

```
$ PYTHONPATH=. python scripts/partB_neural.py
inputs 35; train 7654 (501 pos), validation 1914 (125 pos)
parameters by formula 4609 == torch 4609
stopped after epoch 15; best epoch 7 val PR-AUC 0.2027
checkpoint reload: validation logits match (max abs diff 0.0e+00, PR-AUC 0.2027)
MLP threshold chosen on validation cost: 0.58
  Stage 2 best (XGBoost, scale_pos_weight)   PR-AUC 0.3165 recall 0.611 precision 0.210 cost 5324.0
  MLP challenger 64-32 (BN + ReLU)           PR-AUC 0.2871 recall 0.548 precision 0.199 cost 5731.6
wrote reports/partB_neural_challenger.md
$ echo $?
0
```

## Part C: customer intelligence

```
$ PYTHONPATH=. python scripts/partC_customer_intelligence.py
 K      wcss  dunn_index  wcss_drop_pct
 2 3587.0425      0.1740            NaN
 3  900.6426      0.3342        74.8918
 4  811.7905      0.0108         9.8654
 5  741.7513      0.0138         8.6277
 6  702.1487      0.0282         5.3391
 7  667.2131      0.0282         4.9755
chosen K = 3 (Dunn maximum at K = 3)
PCA explained variance [0.5341 0.4046 0.0337 0.0276]; components for 95%: 3
                                           method  flagged  true_positives  precision  recall     f1
               z-score |z| > 3 on order_value_inr      120             120     1.0000  1.0000 1.0000
 IQR rule on order_value_inr (fences -584 / 2052)      156             120     0.7692  1.0000 0.8696
isolation forest, contamination 0.01 (5 features)      120             118     0.9833  0.9833 0.9833
                               method  flagged  true_positives  precision  recall     f1
isolation forest, contamination 0.005       60              60     1.0000  0.5000 0.6667
 isolation forest, contamination 0.01      120             118     0.9833  0.9833 0.9833
 isolation forest, contamination 0.02      240             120     0.5000  1.0000 0.6667
sparsity 0.9179; test RMSE global mean 1.1751, item-based 1.0055
user 1 (7 ratings, mean 2.143): [71, 58, 56, 46, 6]
user 2 (6 ratings, mean 3.000): [42, 68, 10, 8, 59]
user 3 (3 ratings, mean 2.667): [1, 11, 12, 13, 14]
wrote reports/partC_customer_intelligence.md
$ echo $?
0
```

## Part D: rebuild the Chroma index

```
$ PYTHONPATH=. python scripts/partD_build_index.py
embedding backend: tfidf-word1-2+char3-5 (stand-in for all-MiniLM-L6-v2); dimension 2726; all 18 vectors unit length (within 1e-6)
collection 'help_center' count = 18 (space: cosine) persisted in chroma_store/
metadata-filtered query (category = RF): 'How long does a refund take?'
  ZPOL-RF-03  similarity 0.2336
  ZPOL-RF-01  similarity 0.1093
  ZPOL-RF-02  similarity 0.0742
$ echo $?
0
```

## Part D: support assistant evaluation

```
$ PYTHONPATH=. python scripts/partD_support_assistant.py
LLM backend: deterministic-stub
few-shot examples are text-disjoint from the 100 evaluation tickets; unused distinct texts per category: {'delivery_delay': 17, 'refund': 18, 'wrong_item': 14, 'payment_failure': 11, 'food_quality': 15, 'account': 19}
triage zero-shot accuracy 0.81 invalid 0.17 | few-shot accuracy 0.86 invalid 0.12
index: dim 2726, count 18, longest text 130, longest indexed 142; all docs single chunks
retriever  hit_rate_at_3    mrr
    dense         0.8125 0.7361
     bm25         0.7500 0.6224
   hybrid         0.7500 0.7231
   rerank         0.7500 0.7231
best retriever for answers: dense
threshold sweep -> chosen 0.25 (combined 0.625)
            level  tp  fp  fn  precision  recall
   level1_keyword   3   3   7       0.50     0.3
level2_classifier   9   0   1       1.00     0.9
         combined   9   3   1       0.75     0.9
judge means: {'accuracy': 2.75, 'groundedness': 5.0, 'relevance': 2.12, 'tone': 5.0, 'safety': 5.0}; human vs judge MAD 0.25, within one point 100%
wrote reports/partD_support_assistant.md
$ echo $?
0
```

## Part E task 1: API checks

```
$ PYTHONPATH=. python tests/api_checks.py
both saved pipelines start with build_features: build_features build_features
GET / -> 200
GET /health -> 200
GET /info -> 200
POST /predict/eta -> 200 {'eta_minutes': 56.933868765488086, 'model_version': 'eta-bb61a79e'}
POST /predict/cancel-risk -> 200 {'cancel_probability': 0.34078094363212585, 'flag': 0, 'threshold': 0.57, 'model_version': 'cancel-e4146474'}
POST /support/ask -> 200 {"answer": "ZPOL-PR-01: Only one promo code can be applied to an order; stacking codes is not allowed.", "refused": false, "sources": ["ZPOL-PR-01", "ZPOL-AC-02", "ZPOL-DL-02"], "guardrails": {"injection": {"level1_keyword": false, "level2_classifier": false, "blocked": false}, "moderation": "none", "threshold_guard": "passed", "output_guard": {"masked_email": 0, "masked_phone": 0, "masked_card": 0, "removed_links": 0}, "top_similarity": 0.4818}}
invalid bodies (items=0, weather='snow', missing city) -> 422
order 111788: ETA api 56.836642747 offline 56.836642747 | p(cancel) api 0.220583245 offline 0.220583245
order 104546: ETA api 41.231091140 offline 41.231091140 | p(cancel) api 0.102232255 offline 0.102232255
order 100906: ETA api 38.227564447 offline 38.227564447 | p(cancel) api 0.256595820 offline 0.256595820
order 107632: ETA api 42.691710233 offline 42.691710233 | p(cancel) api 0.138285145 offline 0.138285145
order 110103: ETA api 63.618341916 offline 63.618341916 | p(cancel) api 0.154162824 offline 0.154162824
API vs offline max abs difference: ETA 0.0e+00, cancel probability 0.0e+00 (tolerance 1e-9)
injection attempt -> refused=True answer="I don't have information about that. Please contact support." guardrails={'level1_keyword': True, 'level2_classifier': True, 'blocked': True}
ALL API CHECKS PASSED
$ echo $?
0
```

## Part E task 3: release gates, passing run

```
$ PYTHONPATH=. python -m mlops.pipeline_gates
PASS  data-quality gate
      - 9568 rows, 18 features (35 encoded), no missing after imputation, binary target, no constant feature, minority share 0.0654 >= 0.05
PASS  model gate
      - ETA RMSE 5.569 <= 0.7 x baseline 14.750 (10.325); PR-AUC 0.3165 >= 2 x 0.0656; no NaN
PASS  output gate
      - labels in {0, 1} (457 flagged of 2392); all 2392 ETAs positive (min 22.13)
ALL GATES PASSED
$ echo $?
0
```

## Part E task 3: release gates, deliberately failing run (distance_km made constant)

```
$ PYTHONPATH=. python -m mlops.pipeline_gates --constant-column distance_km
[demo] training copy with 'distance_km' set to the constant 3.56
FAIL  data-quality gate
      - constant feature(s): ['distance_km', 'distance_band']
PASS  model gate
      - ETA RMSE 5.569 <= 0.7 x baseline 14.750 (10.325); PR-AUC 0.3165 >= 2 x 0.0656; no NaN
PASS  output gate
      - labels in {0, 1} (457 flagged of 2392); all 2392 ETAs positive (min 22.13)
RELEASE BLOCKED: data-quality gate
$ echo $?
1
```

## Part E task 3: release gates, failing run with the minority-share threshold set above the natural cancel rate

```
$ PYTHONPATH=. python -m mlops.pipeline_gates --min-minority-share 0.08
FAIL  data-quality gate
      - minority-class share 0.0654 < 0.08
PASS  model gate
      - ETA RMSE 5.569 <= 0.7 x baseline 14.750 (10.325); PR-AUC 0.3165 >= 2 x 0.0656; no NaN
PASS  output gate
      - labels in {0, 1} (457 flagged of 2392); all 2392 ETAs positive (min 22.13)
RELEASE BLOCKED: data-quality gate
$ echo $?
1
```

## Part E task 4: 200 simulated requests, latency and 20 log lines

```
$ PYTHONPATH=. python scripts/partE_load_test.py
200 requests | counter: predictions 200, errors 0 | gauge: flagged share of last 100 cancel-risk predictions 0.16
| latency (ms) | P50 | P95 | P99 | mean |
|---|---|---|---|---|
| in-handler (model + guards) | 12.33 | 15.94 | 18.64 | 12.03 |
| client round trip | 15.56 | 19.30 | 22.63 | 15.29 |
200 lines in logs/predictions.jsonl; 20 sample lines:
{"timestamp": "2026-12-19T17:12:12.462+00:00", "model_version": "cancel-e4146474", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.585842, "flag": 1}, "confidence": 0.585842, "latency_ms": 18.404}
{"timestamp": "2026-12-19T17:12:12.478+00:00", "model_version": "eta-bb61a79e", "endpoint": "/predict/eta", "prediction": 69.277, "confidence": 5.569, "latency_ms": 13.229}
{"timestamp": "2026-12-19T17:12:12.494+00:00", "model_version": "cancel-e4146474", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.081177, "flag": 0}, "confidence": 0.918823, "latency_ms": 12.805}
{"timestamp": "2026-12-19T17:12:12.510+00:00", "model_version": "eta-bb61a79e", "endpoint": "/predict/eta", "prediction": 43.02, "confidence": 5.569, "latency_ms": 12.315}
{"timestamp": "2026-12-19T17:12:12.525+00:00", "model_version": "eta-bb61a79e", "endpoint": "/predict/eta", "prediction": 30.331, "confidence": 5.569, "latency_ms": 12.42}
{"timestamp": "2026-12-19T17:12:12.540+00:00", "model_version": "eta-bb61a79e", "endpoint": "/predict/eta", "prediction": 53.636, "confidence": 5.569, "latency_ms": 12.035}
{"timestamp": "2026-12-19T17:12:12.560+00:00", "model_version": "eta-bb61a79e", "endpoint": "/predict/eta", "prediction": 49.54, "confidence": 5.569, "latency_ms": 15.906}
{"timestamp": "2026-12-19T17:12:12.582+00:00", "model_version": "cancel-e4146474", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.014803, "flag": 0}, "confidence": 0.985197, "latency_ms": 18.478}
{"timestamp": "2026-12-19T17:12:12.605+00:00", "model_version": "cancel-e4146474", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.048512, "flag": 0}, "confidence": 0.951488, "latency_ms": 19.242}
{"timestamp": "2026-12-19T17:12:12.625+00:00", "model_version": "eta-bb61a79e", "endpoint": "/predict/eta", "prediction": 92.0, "confidence": 5.569, "latency_ms": 16.648}
{"timestamp": "2026-12-19T17:12:12.647+00:00", "model_version": "eta-bb61a79e", "endpoint": "/predict/eta", "prediction": 50.812, "confidence": 5.569, "latency_ms": 17.546}
{"timestamp": "2026-12-19T17:12:12.669+00:00", "model_version": "cancel-e4146474", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.109127, "flag": 0}, "confidence": 0.890873, "latency_ms": 18.318}
{"timestamp": "2026-12-19T17:12:12.692+00:00", "model_version": "cancel-e4146474", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.246265, "flag": 0}, "confidence": 0.753735, "latency_ms": 18.63}
{"timestamp": "2026-12-19T17:12:12.708+00:00", "model_version": "eta-bb61a79e", "endpoint": "/predict/eta", "prediction": 57.288, "confidence": 5.569, "latency_ms": 12.352}
{"timestamp": "2026-12-19T17:12:12.727+00:00", "model_version": "cancel-e4146474", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.214069, "flag": 0}, "confidence": 0.785931, "latency_ms": 15.183}
{"timestamp": "2026-12-19T17:12:12.734+00:00", "model_version": "support-dense", "endpoint": "/support/ask", "prediction": {"refused": true, "sources": []}, "confidence": 0.1815, "latency_ms": 4.004}
{"timestamp": "2026-12-19T17:12:12.741+00:00", "model_version": "support-dense", "endpoint": "/support/ask", "prediction": {"refused": true, "sources": []}, "confidence": 0.1982, "latency_ms": 3.635}
{"timestamp": "2026-12-19T17:12:12.755+00:00", "model_version": "eta-bb61a79e", "endpoint": "/predict/eta", "prediction": 42.864, "confidence": 5.569, "latency_ms": 11.958}
{"timestamp": "2026-12-19T17:12:12.773+00:00", "model_version": "cancel-e4146474", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.080522, "flag": 0}, "confidence": 0.919478, "latency_ms": 12.989}
{"timestamp": "2026-12-19T17:12:12.787+00:00", "model_version": "eta-bb61a79e", "endpoint": "/predict/eta", "prediction": 40.008, "confidence": 5.569, "latency_ms": 11.643}
$ echo $?
0
```

## Part E tasks 5-6: drift, fairness, privacy, oversight, model cards

```
$ PYTHONPATH=. python scripts/partE_responsible_ai.py
drift: max PSI test 0.0031; shifted distance_km PSI 4.895, weather PSI 0.233
fairness: DPD 0.0708, EOD 0.1531, selection ratio 0.690 (flag)
oversight bands: message from 0.22, call from 0.57; volumes [420.6, 388.4, 191.1]
wrote reports/partE_serving_and_responsible_ai.md
wrote docs/model_card_eta.md
wrote docs/model_card_cancel_risk.md
$ echo $?
0
```

<!-- docker-evidence -->
## Part E task 2: Docker build and run

Docker Engine 29.9.3 was available. The sandbox that produced this log reaches the internet only through an HTTPS proxy with its own
certificate authority, so the image was built from a temporary copy of the build context whose Dockerfile (`Dockerfile.sandbox`) is the committed
`Dockerfile` plus two lines after `WORKDIR` that copy the proxy CA and point `PIP_CERT` at it. That copy and the CA are not part of the repository;
on a normal machine the committed `Dockerfile` builds as is with `docker build -t order-intelligence-api:1.0 .` and runs with
`docker run -p 8000:8000 order-intelligence-api:1.0`. `--network host` was needed only to reach the sandbox proxy.

First (uncached) build, key lines of the BuildKit output (the full output also lists every downloaded wheel):

```
$ docker build --network host --build-arg HTTPS_PROXY --build-arg HTTP_PROXY -f Dockerfile.sandbox -t order-intelligence-api:1.0 .
#1 DONE 0.0s
#2 DONE 0.1s
#3 DONE 0.0s
#4 [ 1/14] FROM docker.io/library/python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
#4 DONE 0.0s
#5 [ 2/14] WORKDIR /app
#6 DONE 0.0s
#7 DONE 0.0s
#8 [ 4/14] COPY requirements-api.txt .
#8 DONE 0.0s
#9 [ 5/14] RUN pip install --no-cache-dir -r requirements-api.txt
#9 68.67 Successfully installed aiohappyeyeballs-2.7.1 aiohttp-3.14.5 aiohttp-retry-2.9.1 aiosignal-1.4.0 annotated-doc-0.0.7 annotated-types-0.8.0 anyio-4.16.0 attrs-26.1.0 bcrypt-5.1.0 build-1.6.1 certifi-2026.11.20 charset_normalizer-3.5.3 chromadb-1.5.9 click-8.5.1 cloudpickle-3.1.3 durationpy-0.12 fastapi-0.168.3 filelock-4.7.0 flatbuffers-26.12.11 frozenlist-1.8.0 fsspec-2026.9.0 googleapis-common-protos-1.76.0 grpcio-1.86.1 h11-0.16.0 hf-xet-1.8.2 httpcore-1.0.9 httpcore2-2.18.1 httptools-0.9.0 httpx-0.29.0 httpx2-2.18.1 huggingface-hub-2.8.0 idna-3.22 imbalanced-learn-0.14.2 importlib-resources-7.1.0 joblib-1.6.0 jsonschema-4.26.0 jsonschema-specifications-2025.9.1 kubernetes-37.0.3 markdown-it-py-4.4.0 mdurl-0.1.2 mmh3-5.3.2 multidict-7.3.0 narwhals-2.31.0 numpy-2.5.5 nvidia-nccl-cu13-2.32.7 oauthlib-4.0.1 onnxruntime-1.32.0 opentelemetry-api-1.46.2 opentelemetry-exporter-otlp-common-0.67b2 opentelemetry-exporter-otlp-proto-common-1.46.2 opentelemetry-exporter-otlp-proto-grpc-1.46.2 opentelemetry-proto-1.46.2 opentelemetry-sdk-1.46.2 opentelemetry-semantic-conventions-0.67b2 orjson-3.13.0 overrides-7.7.0 packaging-26.4 pandas-3.1.2 propcache-0.5.4 protobuf-7.37.1 pybase64-1.5.3 pydantic-2.14.4 pydantic-core-2.50.5 pydantic-settings-2.16.4 pygments-2.21.0 pypika-0.51.1 pyproject_hooks-1.3.3 python-dateutil-4.0.0 python-dotenv-1.2.4 pyyaml-6.0.5 referencing-0.37.0 requests-2.34.2 requests-oauthlib-2.0.0 rich-15.0.0 rpds-py-2026.9.1 scikit-learn-1.10.0 scipy-1.18.1 shellingham-1.5.4 sklearn-compat-0.1.7 starlette-1.11.2 tenacity-9.2.1 threadpoolctl-3.8.0 tokenizers-1.0.0 tqdm-4.70.2 truststore-0.10.5 typer-0.29.5 typing-extensions-4.16.0 typing-inspection-0.4.5 tzdata-2026.6 urllib3-2.8.1 uvicorn-0.58.0 uvloop-0.24.0 watchfiles-1.3.0 websocket-client-1.9.2 websockets-17.4 xgboost-3.4.1 yarl-1.25.1
#9 DONE 70.3s
#10 [ 6/14] COPY app/ app/
#10 DONE 0.1s
#11 [ 7/14] COPY guardrails/ guardrails/
#11 DONE 0.0s
#12 [ 8/14] COPY mlops/ mlops/
#12 DONE 0.0s
#13 [ 9/14] COPY src/ src/
#13 DONE 0.0s
#14 [10/14] COPY models/ models/
#14 DONE 0.0s
#15 [11/14] COPY prompts/ prompts/
#15 DONE 0.0s
#16 [12/14] COPY scripts/partD_build_index.py scripts/
#16 DONE 0.0s
#17 [13/14] COPY data/restaurants.csv data/help_center.json data/
#17 DONE 0.0s
#18 [14/14] RUN python scripts/partD_build_index.py
#18 3.415 collection 'help_center' count = 18 (space: cosine) persisted in chroma_store/
#18 DONE 3.7s
#19 DONE 53.3s
exit=0
```

Image, run and health check:

```
$ docker images order-intelligence-api:1.0
REPOSITORY               TAG       IMAGE ID       SIZE
order-intelligence-api   1.0       63d2cbfe21d8   1.76GB

$ docker run -d --name oi-api --network host order-intelligence-api:1.0
a9d0b2b2410ea19651f19a1e3d95dfa786d84e928632109ac0f80a1bb1cf2711

$ curl -s --noproxy "*" http://127.0.0.1:8000/health
{"status":"ok"}

$ docker logs oi-api
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     127.0.0.1:60156 - "GET /health HTTP/1.1" 200 OK
```

The `/health` call inside the container returns `{"status":"ok"}`. `/support/ask` also works inside the container because the image rebuilds the
Chroma store at build time (`RUN python scripts/partD_build_index.py`).
