# Part B Stage 2: Cancellation-risk classifier

Produced by `scripts/partB_cancel.py` (seed 42). Same Part A split as Stage 1, the same `build_features` step and the same leak-free
feature list (18 features: `prep_time_min` excluded, `rider_load` kept, see below).

## 9. Framing and imbalance

Positive class: `cancelled = 1` (the order is cancelled before delivery). The model is scored at order time.

| set | completed (0) | cancelled (1) | positive_rate |
|---|---|---|---|
| train | 8,942 | 626 | 0.0654 |
| test | 2,235 | 157 | 0.0656 |

* "Never cancelled" dummy classifier: test accuracy **0.9344** while catching zero cancellations.
* No-skill precision-recall AUC = positive rate = **0.0656** (test).

Accuracy is a poor headline metric because a model that never flags anything already scores about 93%; ROC-AUC is also flattering
here because its false-positive rate is divided by the huge number of negatives, so thousands of wasted calls barely move it.
Precision-recall AUC looks only at how well the model ranks the rare cancellations and how pure its flags are, which is what the
operations team pays for, and its no-skill level (0.066) makes any lift easy to read.

## 10. Leakage audit

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` reaches test **ROC-AUC = 0.9978** (reporting figure only).
That near-perfect score is the leak: `refund_issued` is set to 1 for every cancelled order after the fact, and `delivery_time_min`
exists only once an order has been delivered. Neither is known when the order is placed, so both are removed and every model below uses
the leak-free feature set.

Leakage register additions for the cancellation task (the Stage 1 register still applies):

| column | decision | reason |
|---|---|---|
| `refund_issued` | excluded | recorded after the outcome; equals 1 for every cancellation |
| `delivery_time_min` | excluded | only known after delivery (and the Stage 1 target) |
| `cancelled` | excluded | the target |
| `order_id`, `customer_id` | excluded | identifiers |
| `prep_time_min` | excluded | actual kitchen time is not known at order time (same decision as Stage 1; `avg_prep_min` from the restaurant is used) |
| `rider_load` | kept | live dispatch signal known when the order is placed (same decision as Stage 1) |

## 11. Logistic regression

`LogisticRegression` with default settings (only `max_iter` raised to 2000 so the solver converges), test set, threshold 0.5:

| model | tn | fp | fn | tp | precision | recall | f1 |
|---|---|---|---|---|---|---|---|
| LR default @0.5 | 2,229 | 6 | 142 | 15 | 0.7143 | 0.0955 | 0.1685 |
| LR class_weight=balanced @0.5 | 1,660 | 575 | 42 | 115 | 0.1667 | 0.7325 | 0.2715 |

Hand calculation from the confusion-matrix cells versus scikit-learn (asserted equal to 1e-12):

| metric | hand | library |
|---|---|---|
| precision = TP/(TP+FP) | 0.714286 | 0.714286 |
| recall = TP/(TP+FN) | 0.095541 | 0.095541 |
| F1 = 2PR/(P+R) | 0.168539 | 0.168539 |

Class predictions versus predicted probabilities for five test orders:

| order_id | actual | predicted_probability | predicted_class_at_0.5 |
|---|---|---|---|
| 104,118 | 0 | 0.0562 | 0 |
| 107,096 | 0 | 0.0080 | 0 |
| 101,059 | 0 | 0.0207 | 0 |
| 109,284 | 0 | 0.0261 | 0 |
| 102,076 | 0 | 0.0086 | 0 |

The default model's probabilities rarely cross 0.5 because only 6.5% of orders are cancelled, so `predict` almost never says 1 and recall is tiny.
The class-weighted model multiplies the loss of each cancellation by about 14, which shifts probabilities upwards: recall jumps
and precision falls. Neither 0.5 cut-off is a business choice, which is why task 14 tunes the threshold by cost.

## 12. Five approaches, stratified 5-fold CV on the training set

Same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` folds for every approach. SMOTE sits inside an
`imblearn.pipeline.Pipeline` (`build_features -> preprocess -> SMOTE -> model`): the sampler runs only during `fit`, i.e. on each training fold,
and is skipped at `predict` time, so validation folds and the test set are never oversampled. XGBoost uses
`scale_pos_weight = negatives/positives = 14.284`.

| approach | precision | recall | f1 | pr_auc | pr_auc_fold_std | roc_auc |
|---|---|---|---|---|---|---|
| (a) logistic regression, default | 0.4431 | 0.0448 | 0.0811 | 0.2587 | 0.0476 | 0.7807 |
| (b) logistic regression, class weights | 0.1521 | 0.6837 | 0.2489 | 0.2482 | 0.0407 | 0.7799 |
| (c) logistic regression + SMOTE in each training fold | 0.1535 | 0.6885 | 0.2510 | 0.2439 | 0.0321 | 0.7777 |
| (d) random forest, class weights | 0.2044 | 0.5353 | 0.2958 | 0.2492 | 0.0357 | 0.7765 |
| (e) XGBoost, scale_pos_weight | 0.1737 | 0.6167 | 0.2709 | 0.2609 | 0.0573 | 0.7761 |

Best by mean CV precision-recall AUC: **(e) XGBoost, scale_pos_weight** (0.2609).
The gap to the runner-up ((a) logistic regression, default, 0.2587) is smaller than one fold standard deviation (0.0573), so this is a statistical near-tie; the stated criterion still picks the higher mean.
Note that precision, recall and F1 in this table are at the default 0.5 cut-off, which is why the unweighted default looks poor on recall;
the ranking metric PR-AUC does not depend on the cut-off.

## 13. Decision tree and pruning

| tree | train_pr_auc | test_pr_auc | gap |
|---|---|---|---|
| unpruned (depth 21, 743 leaves) | 1.0000 | 0.0772 | 0.9228 |
| pruned (max_depth 4, min_samples_leaf 50, 14 leaves) | 0.2033 | 0.2041 | -0.0008 |

The unpruned tree memorises the training set (training PR-AUC near 1) and generalises badly; pruning to depth 4 with at least 50 orders
per leaf cuts the train-test gap from 0.923 to -0.001.

Root-node Gini impurity by hand, 1 - (p0^2 + p1^2) with p1 = 0.065426: **0.1222916096**; library `tree_.impurity[0]` = 0.1222916096 (asserted equal within 1e-9).

Pruned tree rules (depth at most 4; numeric thresholds are in standardised units):

```
|--- distance_km <= 1.517
|   |--- payment_mode_cod <= 0.500
|   |   |--- order_value_inr <= 0.021
|   |   |   |--- rider_load <= 0.361
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.361
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.021
|   |   |   |--- rider_load <= 1.073
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.073
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.500
|   |   |--- rider_load <= 1.784
|   |   |   |--- order_value_inr <= 0.049
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.049
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.784
|   |   |   |--- class: 0
|--- distance_km >  1.517
|   |--- rider_load <= 0.361
|   |   |--- payment_mode_cod <= 0.500
|   |   |   |--- order_value_inr <= -0.001
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.001
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.500
|   |   |   |--- class: 0
|   |--- rider_load >  0.361
|   |   |--- order_value_inr <= -0.161
|   |   |   |--- avg_prep_min <= 0.052
|   |   |   |   |--- class: 0
|   |   |   |--- avg_prep_min >  0.052
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.161
|   |   |   |--- hour_cos <= -1.082
|   |   |   |   |--- class: 0
|   |   |   |--- hour_cos >  -1.082
|   |   |   |   |--- class: 0
```

## 14. Threshold tuning by business cost

False negative (missed cancellation, wasted rider dispatch) = INR 120; false positive (unnecessary confirmation call) = INR 15.
Expected cost per 1,000 orders = (120 FN + 15 FP) / orders x 1000. Thresholds 0.05 to 0.95 in steps of 0.01 are swept on **5-fold
out-of-fold probabilities of the chosen model on the training set** (full sweep in `experiments/cancel_cost_sweep.csv`; every 0.05 shown below plus the optimum):

| threshold | fn | fp | tp | flag_rate | cost_per_1000 |
|---|---|---|---|---|---|
| 0.0500 | 7 | 8,334 | 619 | 0.9357 | 13,153.2191 |
| 0.1000 | 24 | 7,268 | 602 | 0.8225 | 11,695.2341 |
| 0.1500 | 44 | 6,226 | 582 | 0.7115 | 10,312.5000 |
| 0.2000 | 70 | 5,262 | 556 | 0.6081 | 9,127.2993 |
| 0.2500 | 95 | 4,438 | 531 | 0.5193 | 8,149.0385 |
| 0.3000 | 122 | 3,740 | 504 | 0.4436 | 7,393.3946 |
| 0.3500 | 147 | 3,158 | 479 | 0.3801 | 6,794.5234 |
| 0.4000 | 178 | 2,682 | 448 | 0.3271 | 6,437.0819 |
| 0.4500 | 207 | 2,234 | 419 | 0.2773 | 6,098.4532 |
| 0.5000 | 240 | 1,837 | 386 | 0.2323 | 5,889.9457 |
| 0.5500 | 276 | 1,464 | 350 | 0.1896 | 5,756.6890 |
| 0.5700 | 291 | 1,329 | 335 | 0.1739 | 5,733.1731 |
| 0.6000 | 321 | 1,139 | 305 | 0.1509 | 5,811.5594 |
| 0.6500 | 355 | 859 | 271 | 0.1181 | 5,799.0176 |
| 0.7000 | 402 | 611 | 224 | 0.0873 | 5,999.6865 |
| 0.7500 | 451 | 398 | 175 | 0.0599 | 6,280.3094 |
| 0.8000 | 496 | 236 | 130 | 0.0383 | 6,590.7191 |
| 0.8500 | 540 | 109 | 86 | 0.0204 | 6,943.4574 |
| 0.9000 | 591 | 27 | 35 | 0.0065 | 7,454.5360 |
| 0.9500 | 622 | 1 | 4 | 0.0005 | 7,802.5711 |

**Chosen threshold: 0.57** (lowest training OOF cost, 5733.2 INR per 1,000 orders), saved in `models/cancel_threshold.json`.
For perfectly calibrated probabilities the cost-optimal cut-off would be 15 / (120 + 15) = 0.111. The chosen model is
trained with class weighting, which multiplies the odds of every order by about 14.3, so that calibrated cut-off corresponds to about 0.64 on this model's probability scale, close to the threshold found by the sweep.
Applied unchanged to the test set:

| threshold | tn | fp | fn | tp | precision | recall | cost_inr_per_1000 |
|---|---|---|---|---|---|---|---|
| chosen 0.57 | 1,874 | 361 | 61 | 96 | 0.2101 | 0.6115 | 5,323.9967 |
| default 0.50 | 1,766 | 469 | 50 | 107 | 0.1858 | 0.6815 | 5,449.4147 |

For reference, flagging nothing would cost 7876.3 INR per 1,000 test orders. Test PR-AUC of the final model 0.3165
(ROC-AUC 0.7941).

## 15. SHAP explanation (XGBoost, tree explainer)

Global importance (mean absolute SHAP value on the test set, log-odds units):

| feature | mean_abs_shap |
|---|---|
| rider_load | 0.5026 |
| order_value_inr | 0.4689 |
| distance_km | 0.4566 |
| payment_mode_cod | 0.4242 |
| promo_used | 0.2545 |

Three test orders (base value = 0.1228 log-odds; additivity base + sum of SHAP = raw margin asserted within 1e-4):

| order | order_id | probability | base_value | top_1 | top_2 | top_3 | base_plus_sum | raw_margin |
|---|---|---|---|---|---|---|---|---|
| highest risk | 106,784 | 0.9474 | 0.1228 | distance_km +0.826 | payment_mode_cod +0.640 | rider_load +0.482 | 2.8911 | 2.8911 |
| near median | 106,699 | 0.2675 | 0.1228 | payment_mode_cod +0.749 | distance_km -0.741 | rider_load -0.660 | -1.0076 | -1.0076 |
| lowest risk | 104,266 | 0.0084 | 0.1228 | rider_load -1.264 | avg_prep_min -0.910 | promo_used -0.739 | -4.7734 | -4.7734 |

| order_id | distance_km | rider_load | weather | payment_mode | order_value_inr | promo_used | order |
|---|---|---|---|---|---|---|---|
| 106,784 | 10.77 | 4.00 |  | cod | 1,328.00 | 0 | highest risk |
| 106,699 | 2.15 | 1.00 | clear | cod | 513.00 | 0 | near median |
| 104,266 |  | 0.00 | clear | wallet | 919.00 | 1 | lowest risk |

* **highest risk** (order 106784; cod payment, weather missing, distance 10.77 km, rider load 4.0, basket INR 1328.0, promo 0; probability 0.947): mainly the delivery distance pushes the risk up (+0.83), cash-on-delivery payment pushes the risk up (+0.64), the rider's current load pushes the risk up (+0.48), so flag it for a confirmation call before a rider is dispatched.
* **near median** (order 106699; cod payment, weather clear, distance 2.15 km, rider load 1.0, basket INR 513.0, promo 0; probability 0.267): mainly cash-on-delivery payment pushes the risk up (+0.75), the delivery distance pulls the risk down (-0.74), the rider's current load pulls the risk down (-0.66), so no action is needed.
* **lowest risk** (order 104266; wallet payment, weather clear, distance missing km, rider load 0.0, basket INR 919.0, promo 1; probability 0.008): mainly the rider's current load pulls the risk down (-1.26), the restaurant's usual prep time pulls the risk down (-0.91), the promo flag pulls the risk down (-0.74), so no action is needed.

## 16. Saved artefacts

* `models/cancel_pipeline.joblib`: (e) XGBoost, scale_pos_weight, steps build_features -> preprocess -> model; 71.5 KB; SHA-256 `e41464743f29ddb3a32b633d55008021346d80ed564c50bf165efb3093c138b8`.
* `models/cancel_threshold.json`: threshold 0.57 with the costs it was chosen under.
* Never load a joblib file from an untrusted source: unpickling runs code.
