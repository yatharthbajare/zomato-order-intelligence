# Model card: cancellation-risk classifier

* **Model:** (e) XGBoost, scale_pos_weight in a pipeline `build_features -> ColumnTransformer -> XGBClassifier`; version `cancel-e4146474`;
  file `models/cancel_pipeline.joblib`, SHA-256 `e41464743f29ddb3a32b633d55008021346d80ed564c50bf165efb3093c138b8`; threshold 0.57 in `models/cancel_threshold.json`
  (chosen on training out-of-fold predictions to minimise INR 120 per missed cancellation + INR 15 per unnecessary call).
* **Intended use:** prioritise proactive confirmation contacts for orders likely to be cancelled, before a rider is dispatched. Not intended to
  refuse, delay or price orders, or to score customers.
* **Training data:** `data/train.csv`, 9,568 synthetic orders, 626 cancellations (6.54%). Leaky columns
  (`refund_issued`, `delivery_time_min`) and `prep_time_min` are excluded.

## Metrics (test set, 2,392 orders, 157 cancellations)

| metric | value |
|---|---|
| PR-AUC | 0.3165 (no-skill 0.0656) |
| recall at threshold | 0.6115 |
| precision at threshold | 0.2101 |
| share of orders flagged | 0.1911 |

By city (segment metrics and fairness):

| city | orders | positives | selection_rate | tpr | fpr | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1892 | 0.6061 | 0.1608 | 0.2041 |
| Delhi | 450 | 25 | 0.1578 | 0.5600 | 0.1341 | 0.1972 |
| Hyderabad | 426 | 29 | 0.1831 | 0.6897 | 0.1461 | 0.2564 |
| Mumbai | 525 | 29 | 0.2286 | 0.6897 | 0.2016 | 0.1667 |
| Pune | 473 | 41 | 0.1903 | 0.5366 | 0.1574 | 0.2444 |

Demographic parity difference 0.0708, equal-opportunity difference 0.1531, selection ratio 0.690.

## Limitations

PR-AUC of about 0.32 means most flags are false alarms (precision 0.21); this is acceptable only because a
confirmation contact is cheap. Few positives per city make segment metrics noisy. Probabilities are not calibrated (class weighting inflates them),
so they must not be read as true probabilities. Data are synthetic.

## Ethical considerations

Cash-on-delivery strongly raises the score; COD is used more by customers without cards or digital wallets, so the flag can fall more often on
less affluent customers. The flag may only trigger a polite confirmation, never a refusal or a worse service; a human decides in the high-risk band,
and flag rates by city and payment mode are monitored.
