# Part B Stage 1: Delivery-time (ETA) regression

Produced by `scripts/partB_eta.py` (seed 42). Data: `data/train.csv` (9,568 rows) and `data/test.csv` (2,392 rows) from Part A.

## 1. Problem framing

"Show customers a delivery time they can trust" becomes: predict `delivery_time_min` (minutes from order to doorstep) for each
order at the moment the order is placed. It is a **supervised regression** problem. The success metric is **RMSE in minutes**
(it punishes large misses, which are what break customer trust); MAE and R-squared are reported alongside.

* Baseline: predict the training-set mean (53.92 min) for every order. **Baseline test RMSE = 14.750 min** (reporting figure, not used for any choice).
* Success criterion: the final model must reduce test RMSE by at least 30 percent, i.e. reach **10.325 min or less**.
* Result: the `FINAL` row of `experiments/experiment_log.csv` gives test RMSE **5.569 min**, a reduction of **62.2%**, so the criterion is **met**.

## 2. Features and leakage register

`src/features.build_features(df, freq_counts)` (a) left-joins `restaurants.csv` (cuisine, rating, average prep time, price tier);
(b) extracts `hour` from `order_ts` and the peak flag `is_peak` (19 to 21 inclusive); (c) encodes the hour cyclically as
`hour_sin`, `hour_cos`; (d) frequency-encodes `restaurant_id` as `restaurant_freq` by looking it up in `freq_counts` (training-set
order counts, unseen id -> 0); (e) builds the interaction `distance_x_rain` = `distance_km` x (weather is rain or heavy rain) and the binned
feature `distance_band` (short below 3 km, medium 3 to 7 km, long 7 km and above, plus `missing`).
It is the first step of every saved pipeline as `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. The counts
use no target information, so computing them once on the whole training set (rather than per CV fold) is acceptable; they are frozen
inside the pickled pipeline and never recomputed from request data.

After it, a `ColumnTransformer` applies median imputation + standard scaling to the 13 numeric features and
most-frequent imputation + one-hot encoding (`handle_unknown="ignore"`) to the 5 categorical ones, all fitted on training data inside the
pipeline (so inside each CV fold). Linear-family models use `OneHotEncoder(drop="first")`; tree models keep every dummy.
Rank check on the linear design matrix with an intercept column: **rank = 31, columns + 1 = 31** (full column rank).

Model feature list (18): `items`, `order_value_inr`, `distance_km`, `rider_load`, `promo_used`, `rest_rating`, `avg_prep_min`, `price_tier`, `hour_sin`, `hour_cos`, `is_peak`, `restaurant_freq`, `distance_x_rain`, `city`, `weather`, `payment_mode`, `cuisine`, `distance_band`.

| column of orders.csv | decision | reason |
|---|---|---|
| `order_id` | excluded | row identifier, carries no causal signal; a model could memorise it |
| `customer_id` | excluded | identifier (personal data); high-cardinality with few orders per customer |
| `restaurant_id` | excluded as raw id | used only to join restaurant attributes and for the frequency encoding |
| `order_ts` | excluded as raw text | used only through `hour`, `is_peak`, `hour_sin`, `hour_cos` |
| `delivery_time_min` | excluded | the target itself |
| `cancelled` | excluded | outcome known only after the order ends; cancelled orders never complete |
| `refund_issued` | excluded | recorded after the order outcome (leaky by construction) |
| `prep_time_min` | **excluded** | it is the *actual* kitchen preparation time, measured when the food is ready, i.e. after the estimate is shown. The restaurant's historical `avg_prep_min` (known in advance) is used instead |
| `rider_load` | **kept** | number of orders already assigned to the rider, a live dispatch signal the platform knows when it computes the estimate |
| `is_value_outlier` | excluded | Part A audit flag, not a business input |
| `city`, `items`, `order_value_inr`, `distance_km`, `weather`, `payment_mode`, `promo_used` | kept | all known when the customer places the order |

The serving feature list in Part E follows this register (no `prep_time_min` in the request body).

## 3. Linear regression and k-nearest neighbours

Five-fold CV (shuffled, seed 42) on the training set, k over odd values 3 to 31:

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.0349 | 0.1083 |
| 5 | 7.6131 | 0.1294 |
| 7 | 7.4519 | 0.1161 |
| 9 | 7.3622 | 0.1162 |
| 11 | 7.3362 | 0.1149 |
| 13 | 7.3116 | 0.1254 |
| 15 | 7.3071 | 0.1260 |
| 17 | 7.3117 | 0.1287 |
| 19 | 7.3177 | 0.1425 |
| 21 | 7.3364 | 0.1415 |
| 23 | 7.3633 | 0.1298 |
| 25 | 7.3678 | 0.1285 |
| 27 | 7.3766 | 0.1322 |
| 29 | 7.3932 | 0.1345 |
| 31 | 7.4028 | 0.1353 |

Chosen **k = 15**. kNN is clearly worse than the linear model because many scaled one-hot and weak features dilute the distance.

Linear regression, three largest coefficients by absolute value (numeric features are standardised):

* `weather_heavy_rain`: +13.901 min compared with the baseline category `weather=clear` (dropped dummy), all else equal
* `distance_km`: +11.114 min per one standard deviation (2.711 units), i.e. +4.099 min per unit
* `weather_rain`: +5.827 min compared with the baseline category `weather=clear` (dropped dummy), all else equal

Dummy coefficients are differences from the dropped baseline category of that variable (baselines: city=Bengaluru, weather=clear, payment_mode=card, cuisine=Biryani, distance_band=long),
not absolute effects.

## 4. Regularisation

Penalty chosen by 5-fold CV over 12 log-spaced alphas from 1e-4 to 100 (ElasticNet also over l1_ratio 0.2, 0.5, 0.8):

| alpha | ridge_cv_rmse | lasso_cv_rmse | EN l1_ratio=0.2 | EN l1_ratio=0.5 | EN l1_ratio=0.8 |
|---|---|---|---|---|---|
| 0.0001 | 5.4222 | 5.4221 | 5.4222 | 5.4222 | 5.4221 |
| 0.0004 | 5.4222 | 5.4220 | 5.4221 | 5.4221 | 5.4220 |
| 0.0012 | 5.4222 | 5.4216 | 5.4224 | 5.4220 | 5.4217 |
| 0.0043 | 5.4222 | 5.4202 | 5.4283 | 5.4239 | 5.4211 |
| 0.0152 | 5.4222 | 5.4180 | 5.4767 | 5.4491 | 5.4263 |
| 0.0534 | 5.4222 | 5.4308 | 5.6673 | 5.5886 | 5.4933 |
| 0.1874 | 5.4222 | 5.5812 | 6.0947 | 5.9569 | 5.7924 |
| 0.6579 | 5.4222 | 6.2787 | 7.3380 | 6.9072 | 6.4713 |
| 2.3101 | 5.4222 | 7.8312 | 10.2169 | 9.6806 | 8.7589 |
| 8.1113 | 5.4226 | 12.1712 | 13.0559 | 13.2307 | 13.1497 |
| 28.4804 | 5.4294 | 14.5577 | 14.3541 | 14.5577 | 14.5577 |
| 100.0000 | 5.4819 | 14.5577 | 14.5577 | 14.5577 | 14.5577 |

| model | chosen_params | cv_rmse |
|---|---|---|
| Ridge | {"alpha": 2.310129700083158} | 5.4222 |
| Lasso | {"alpha": 0.01519911082952933} | 5.4180 |
| ElasticNet | {"alpha": 0.004328761281083057, "l1_ratio": 0.8} | 5.4211 |

At the chosen strength, **Lasso sets 11 coefficient(s) exactly to zero**: `items`, `rest_rating`, `hour_sin`, `restaurant_freq`, `city_Delhi`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_North Indian`, `cuisine_Pizza`.
A zeroed dummy means "no different from the baseline category". Ridge sets 0 to zero. Lasso can do this because its L1 penalty
has a corner at zero: below a threshold the penalty's slope outweighs the gain in fit, so the optimum sits exactly at zero. Ridge's squared
L2 penalty has zero slope at zero, so it only shrinks coefficients towards zero and never makes them exactly zero.

## 5. Tree ensembles (ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)`)

Random forest ({'n_estimators': 200, 'min_samples_leaf': 5, 'max_features': 0.5}) fitted on the 80 percent part with out-of-bag scoring:

| measure | R-squared |
|---|---|
| out-of-bag (80% part) | 0.8386 |
| ETA validation split (20%) | 0.8394 |
| test set (reporting only) | 0.8366 |

The OOB estimate and the validation R-squared agree closely, so OOB is an honest free validation for the forest.

XGBoost with early stopping (learning rate 0.03, depth 4, patience 100) evaluated on the same ETA validation split:
**best iteration = 285** (validation RMSE 5.506). `early_stopping_rounds` is used only in this single fit;
every cross-validated XGBoost uses a fixed `n_estimators`.

Five most important random-forest features by two methods:

| rank | impurity_feature | impurity_importance | permutation_feature | permutation_rmse_increase_min |
|---|---|---|---|---|
| 1 | distance_km | 0.4191 | distance_km | 6.4299 |
| 2 | distance_band_long | 0.1301 | avg_prep_min | 2.9142 |
| 3 | avg_prep_min | 0.1256 | distance_x_rain | 0.9088 |
| 4 | distance_x_rain | 0.0779 | distance_band_long | 0.7936 |
| 5 | distance_band_short | 0.0670 | rider_load | 0.7097 |

They can disagree because impurity importance is computed on the training data and favours continuous, high-cardinality features that
offer many split points, while permutation importance measures the actual loss of accuracy on held-out data and splits credit between
correlated features (for example `distance_km`, `distance_x_rain` and `distance_band` carry the same information).

## 6. Validation protocol, tuning and experiment log

Every run is scored by 5-fold CV on the full training set (`cv_rmse_mean`, `cv_rmse_std`) and by a fit on the 80 percent part of the ETA
validation split scored on its 20 percent (`val_rmse`). Tuning: an **exhaustive grid search** for the random forest
(6 configurations) and a **randomised search with 24 sampled configurations** for XGBoost.
The single model with the lowest `cv_rmse_mean` is chosen, refitted on the whole training set and evaluated once on the test set (`FINAL` row).
`data_version` is the SHA-256 of `data/train.csv`: `7e2b79de47ad0ae5d54c8eb0a11ac16263a5c8eda8fcc0cc8f8c3a9ba12b2daa`.

Random-forest grid:

| max_depth | max_features | min_samples_leaf | cv_rmse_mean | cv_rmse_std |
|---|---|---|---|---|
|  | 0.5000 | 5 | 5.8498 | 0.1442 |
|  | 0.5000 | 10 | 5.8857 | 0.1502 |
|  | 0.5000 | 20 | 6.0117 | 0.1591 |
| 12.0000 | 0.5000 | 5 | 5.8523 | 0.1454 |
| 12.0000 | 0.5000 | 10 | 5.8884 | 0.1511 |
| 12.0000 | 0.5000 | 20 | 6.0126 | 0.1562 |

XGBoost randomised search (all 24 configurations, best first):

| colsample_bytree | learning_rate | max_depth | min_child_weight | n_estimators | reg_lambda | subsample | cv_rmse_mean | cv_rmse_std |
|---|---|---|---|---|---|---|---|---|
| 0.7486 | 0.0246 | 2 | 17 | 848 | 2.5271 | 0.8011 | 5.5066 | 0.1151 |
| 0.5078 | 0.0356 | 2 | 12 | 797 | 0.1030 | 0.9262 | 5.5158 | 0.1141 |
| 0.5115 | 0.0482 | 3 | 16 | 339 | 0.1616 | 0.8474 | 5.5316 | 0.1212 |
| 0.9316 | 0.0647 | 3 | 1 | 197 | 0.7133 | 0.8675 | 5.5316 | 0.1289 |
| 0.7594 | 0.0822 | 2 | 17 | 591 | 16.3916 | 0.7007 | 5.5379 | 0.1218 |
| 0.7136 | 0.1159 | 2 | 3 | 508 | 0.2393 | 0.8136 | 5.5638 | 0.1199 |
| 0.9144 | 0.0291 | 5 | 13 | 190 | 0.4805 | 0.6661 | 5.5717 | 0.1349 |
| 0.8534 | 0.0888 | 2 | 5 | 639 | 0.6681 | 0.6463 | 5.5774 | 0.1399 |
| 0.6154 | 0.0206 | 5 | 7 | 577 | 1.3785 | 0.6138 | 5.5870 | 0.1267 |
| 0.9416 | 0.0264 | 5 | 7 | 339 | 0.1792 | 0.6912 | 5.5939 | 0.1333 |
| 0.9609 | 0.0130 | 5 | 8 | 874 | 0.7841 | 0.7085 | 5.5997 | 0.1297 |
| 0.9547 | 0.0217 | 5 | 2 | 539 | 0.3009 | 0.8271 | 5.6194 | 0.1370 |
| 0.8804 | 0.0537 | 4 | 9 | 356 | 0.9634 | 0.6102 | 5.6264 | 0.1408 |
| 0.8122 | 0.0242 | 6 | 6 | 177 | 0.3182 | 0.7666 | 5.6402 | 0.1374 |
| 0.5539 | 0.0110 | 2 | 4 | 883 | 0.2092 | 0.8418 | 5.6437 | 0.1263 |
| 0.7424 | 0.0796 | 3 | 12 | 813 | 14.7796 | 0.7293 | 5.6611 | 0.1248 |
| 0.7699 | 0.0184 | 6 | 7 | 848 | 3.9694 | 0.9522 | 5.6705 | 0.1312 |
| 0.6912 | 0.1902 | 2 | 3 | 634 | 2.5002 | 0.6682 | 5.6816 | 0.1217 |
| 0.8330 | 0.0588 | 4 | 3 | 888 | 0.1884 | 0.8853 | 5.7662 | 0.1265 |
| 0.5157 | 0.1247 | 5 | 2 | 351 | 11.4558 | 0.8392 | 5.7748 | 0.1472 |
| 0.5500 | 0.0396 | 6 | 4 | 813 | 3.1457 | 0.6226 | 5.7815 | 0.1137 |
| 0.8610 | 0.1664 | 3 | 1 | 609 | 2.5552 | 0.6028 | 5.8887 | 0.1537 |
| 0.5325 | 0.1716 | 5 | 14 | 391 | 0.7706 | 0.6064 | 6.0502 | 0.1446 |
| 0.6873 | 0.1725 | 4 | 8 | 850 | 2.3625 | 0.7783 | 6.1127 | 0.1634 |

Chosen configuration: **R04_lasso (Lasso, {"alpha": 0.01519911082952933})** with CV RMSE 5.418.
The regularised linear models beat both tree ensembles by about 0.1 min (XGBoost) and 0.4 min (random forest). That is what
the data suggest: delivery time grows roughly additively with distance, weather, rider load and the peak flag, so a linear model
captures the structure exactly while the trees have to approximate straight lines with steps. The gaps between Lasso, Ridge and
ElasticNet (under 0.005 min) are far smaller than one fold standard deviation, so the choice among them is practically a tie,
and the sparser Lasso model is also the simplest to explain.

`experiments/experiment_log.csv` (hash shortened here only):

| run_id | model | data_version | params_json | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| R01_linear | LinearRegression | 7e2b79de47ad... | {} | 5.4222 | 0.1236 | 5.4080 |  |  |  |  |
| R02_knn | KNeighborsRegressor | 7e2b79de47ad... | {"n_neighbors": 15} | 7.3071 | 0.1260 | 7.2030 |  |  |  | k chosen by 5-fold CV over odd k 3..31 |
| R03_ridge | Ridge | 7e2b79de47ad... | {"alpha": 2.310129700083158} | 5.4222 | 0.1239 | 5.4074 |  |  |  | penalty chosen by 5-fold CV over 12 log-spaced alphas |
| R04_lasso | Lasso | 7e2b79de47ad... | {"alpha": 0.01519911082952933} | 5.4180 | 0.1321 | 5.4084 |  |  |  | penalty chosen by 5-fold CV over 12 log-spaced alphas |
| R05_elasticnet | ElasticNet | 7e2b79de47ad... | {"alpha": 0.004328761281083057, "l1_ratio": 0.8} | 5.4211 | 0.1265 | 5.4071 |  |  |  | penalty chosen by 5-fold CV over 12 log-spaced alphas |
| R06_random_forest | RandomForestRegressor | 7e2b79de47ad... | {"max_features": 0.5, "min_samples_leaf": 5, "n_estimators": 200} | 5.8498 | 0.1442 | 5.8086 |  |  |  | OOB R2 0.8386 on the 80% part |
| R07_xgb_early_stop | XGBRegressor | 7e2b79de47ad... | {"colsample_bytree": 0.8, "learning_rate": 0.03, "max_depth": 4, "n_estimators": 286, "subsample": 0.8} | 5.5554 | 0.1306 | 5.5059 |  |  |  | n_estimators = best_iteration + 1 from early stopping on the ETA validation split; no early stopping inside CV |
| R08_rf_grid_best | RandomForestRegressor | 7e2b79de47ad... | {"max_depth": null, "max_features": 0.5, "min_samples_leaf": 5, "n_estimators": 200} | 5.8498 | 0.1442 | 5.8086 |  |  |  | exhaustive GridSearchCV over 6 configurations |
| R09_xgb_random_top1 | XGBRegressor | 7e2b79de47ad... | {"colsample_bytree": 0.748624, "learning_rate": 0.024629, "max_depth": 2, "min_child_weight": 17, "n_estimators": 848, "reg_lambda": 2.52712, "subsample": 0.801072} | 5.5065 | 0.1150 | 5.4858 |  |  |  | RandomizedSearchCV (24 sampled configurations), rank 1 |
| R10_xgb_random_top2 | XGBRegressor | 7e2b79de47ad... | {"colsample_bytree": 0.507818, "learning_rate": 0.035552, "max_depth": 2, "min_child_weight": 12, "n_estimators": 797, "reg_lambda": 0.102969, "subsample": 0.926185} | 5.5149 | 0.1153 | 5.4955 |  |  |  | RandomizedSearchCV (24 sampled configurations), rank 2 |
| R11_xgb_random_top3 | XGBRegressor | 7e2b79de47ad... | {"colsample_bytree": 0.511531, "learning_rate": 0.048167, "max_depth": 3, "min_child_weight": 16, "n_estimators": 339, "reg_lambda": 0.161617, "subsample": 0.847354} | 5.5316 | 0.1212 | 5.4967 |  |  |  | RandomizedSearchCV (24 sampled configurations), rank 3 |
| R12_xgb_random_top4 | XGBRegressor | 7e2b79de47ad... | {"colsample_bytree": 0.931552, "learning_rate": 0.064704, "max_depth": 3, "min_child_weight": 1, "n_estimators": 197, "reg_lambda": 0.713286, "subsample": 0.867537} | 5.5324 | 0.1294 | 5.4892 |  |  |  | RandomizedSearchCV (24 sampled configurations), rank 4 |
| R13_xgb_random_top5 | XGBRegressor | 7e2b79de47ad... | {"colsample_bytree": 0.759395, "learning_rate": 0.082158, "max_depth": 2, "min_child_weight": 17, "n_estimators": 591, "reg_lambda": 16.391553, "subsample": 0.700713} | 5.5382 | 0.1213 | 5.5060 |  |  |  | RandomizedSearchCV (24 sampled configurations), rank 5 |
| FINAL | Lasso | 7e2b79de47ad... | {"alpha": 0.01519911082952933} | 5.4180 | 0.1321 | 5.4084 | 5.5689 | 4.1514 | 0.8574 | chosen by lowest cv_rmse_mean (R04_lasso); refit on full training set; test evaluated once |

## 7. Residual and segment analysis (test set, final model)

Residual = actual - predicted: mean **+0.010 min**, standard deviation **5.570 min**. Test MAE 4.15 min, R-squared 0.8574.

By city:

| city | orders | rmse | residual_mean | residual_std |
|---|---|---|---|---|
| Bengaluru | 518 | 5.319 | -0.006 | 5.324 |
| Delhi | 450 | 5.419 | 0.185 | 5.422 |
| Hyderabad | 426 | 5.420 | -0.033 | 5.426 |
| Mumbai | 525 | 5.413 | 0.198 | 5.414 |
| Pune | 473 | 6.240 | -0.309 | 6.239 |

By distance band (cut points 3 km and 7 km; orders with missing `distance_km` reported separately):

| band | orders | rmse | residual_mean | residual_std |
|---|---|---|---|---|
| short (<3 km) | 943 | 4.349 | 0.101 | 4.350 |
| medium (3-7 km) | 1,027 | 4.955 | -0.175 | 4.954 |
| long (>=7 km) | 331 | 6.294 | 0.240 | 6.299 |
| distance missing | 91 | 14.072 | 0.316 | 14.147 |

The spread of errors **widens with distance**: the residual standard deviation
goes from 4.35 min (short) to 4.95 (medium) and 6.30 (long).
This matches how the data were generated (the noise grows with distance), so a single point estimate is over-confident for long trips:
the app should show a range whose width grows with distance (for example plus or minus one residual standard deviation of that band).
The 91 orders with a missing distance have RMSE 14.07 min, the worst segment, because the model has to fall back on the
median distance.

In business language: a typical estimate is off by about **4.2 minutes** (MAE), and about two thirds of orders land within
**5.6 minutes** of the estimate. Cities behave alike (RMSE 5.32 to 6.24).

Limitations: the model never sees the actual kitchen preparation time or live traffic, so part of the error is irreducible at order time,
and it is least reliable for long-distance orders and for orders whose distance is unknown. It was trained on four months of synthetic
data, so seasonal effects, new cities and festival peaks are outside what it has seen.

## 8. Artefact

`models/eta_pipeline.joblib` (Lasso, steps: build_features -> preprocess -> model), saved with `joblib.dump(..., compress=3)`.
Size **3.4 KB** (limit 25 MB). SHA-256: `bb61a79e07ffeb5ea03f4ca5f887986c4a291a89d18ae39d6175f90ef84c3dc0`. The script reloads it and predicts five test rows to confirm it works.

**Security note:** a joblib/pickle file executes code when it is loaded. Never load a model file from an untrusted source; verify the
SHA-256 above before loading.
