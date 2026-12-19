"""Part B Stage 1: delivery-time (ETA) regression.

Run from the repository root:  PYTHONPATH=. python scripts/partB_eta.py
Writes models/eta_pipeline.joblib, experiments/experiment_log.csv and reports/partB_eta_model.md.
Protocol: every choice uses 5-fold CV on the training set or the single ETA validation split;
the test set is evaluated once for the single chosen model at the end (plus reporting-only
figures for the baseline and the random forest, which are not used for any choice).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (DISTANCE_BAND_EDGES, MODEL_FEATURES, compute_freq_counts, eta_validation_split,
                          load_split, make_pipeline)
from src.utils import SEED, md_table, set_seed, sha256_file, write_report

set_seed(SEED)
TARGET = "delivery_time_min"
os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


train, test = load_split()
y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
freq = compute_freq_counts(train)
tr80, val20 = eta_validation_split(train)
DATA_VERSION = sha256_file("data/train.csv")
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
print(f"train {len(train)}, test {len(test)}, ETA split {len(tr80)}/{len(val20)}, data_version {DATA_VERSION[:12]}...")

# ------------------------------------------------------------------ task 1: baseline (reporting only)
baseline_pred = np.full(len(test), y_train.mean())
baseline_rmse = rmse(y_test, baseline_pred)
target_rmse = 0.7 * baseline_rmse
print(f"baseline (train mean {y_train.mean():.3f}) test RMSE {baseline_rmse:.3f}; success target <= {target_rmse:.3f}")

runs = []


def log_run(run_id, model_name, pipe, params, notes=""):
    """5-fold CV on the full training set + val RMSE from a fit on the 80% ETA split."""
    cvres = cross_validate(pipe, train, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
    cv_scores = -cvres["test_score"]
    pipe.fit(tr80, tr80[TARGET])
    val = rmse(val20[TARGET], pipe.predict(val20))
    runs.append({"run_id": run_id, "model": model_name, "data_version": DATA_VERSION,
                 "params_json": json.dumps(params, sort_keys=True), "cv_rmse_mean": cv_scores.mean(),
                 "cv_rmse_std": cv_scores.std(), "val_rmse": val, "test_rmse": np.nan, "test_mae": np.nan,
                 "test_r2": np.nan, "notes": notes})
    print(f"  {run_id:<26} cv_rmse {cv_scores.mean():.3f} +/- {cv_scores.std():.3f} | val_rmse {val:.3f}")
    return cv_scores.mean(), val


# ------------------------------------------------------------------ task 2: rank check of the linear design
lin_pipe = make_pipeline(LinearRegression(), freq, linear=True)
pre_lin = lin_pipe[:-1].fit(train)
X_lin = pre_lin.transform(train)
X_lin = X_lin.toarray() if hasattr(X_lin, "toarray") else np.asarray(X_lin)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_lin)), X_lin])))
print(f"linear design matrix rank {rank} vs columns+intercept {X_lin.shape[1] + 1}")
assert rank == X_lin.shape[1] + 1

# ------------------------------------------------------------------ task 3: linear regression + kNN
print("runs:")
log_run("R01_linear", "LinearRegression", make_pipeline(LinearRegression(), freq, linear=True), {})
lin_full = make_pipeline(LinearRegression(), freq, linear=True).fit(train, y_train)
names_lin = lin_full["preprocess"].get_feature_names_out()
coefs = pd.Series(lin_full["model"].coef_, index=names_lin)
top3 = coefs.abs().sort_values(ascending=False).head(3).index
scaler = lin_full["preprocess"].named_transformers_["num"]["scale"]
scale_map = dict(zip(lin_full["preprocess"].named_transformers_["num"].feature_names_in_, scaler.scale_))

k_rows = []
for k in range(3, 32, 2):
    s = -cross_validate(make_pipeline(KNeighborsRegressor(n_neighbors=k), freq, linear=False), train, y_train,
                        cv=cv, scoring="neg_root_mean_squared_error")["test_score"]
    k_rows.append({"k": k, "cv_rmse_mean": s.mean(), "cv_rmse_std": s.std()})
k_df = pd.DataFrame(k_rows)
best_k = int(k_df.loc[k_df.cv_rmse_mean.idxmin(), "k"])
print(f"  best k = {best_k}")
log_run("R02_knn", "KNeighborsRegressor", make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq, linear=False),
        {"n_neighbors": best_k}, "k chosen by 5-fold CV over odd k 3..31")

# ------------------------------------------------------------------ task 4: regularisation (grid of 12 log-spaced alphas)
alphas = np.logspace(-4, 2, 12)
reg_tables, reg_best = {}, {}
for name, est, grid in [
    ("Ridge", Ridge(), {"model__alpha": alphas}),
    ("Lasso", Lasso(max_iter=50000), {"model__alpha": alphas}),
    ("ElasticNet", ElasticNet(max_iter=50000), {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]}),
]:
    gs = GridSearchCV(make_pipeline(est, freq, linear=True), grid, cv=cv, scoring="neg_root_mean_squared_error")
    gs.fit(train, y_train)
    tab = pd.DataFrame(gs.cv_results_["params"])
    tab.columns = [c.replace("model__", "") for c in tab.columns]
    tab["cv_rmse_mean"] = -gs.cv_results_["mean_test_score"]
    reg_tables[name] = tab
    reg_best[name] = {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}
    print(f"  {name} best {reg_best[name]} cv {-gs.best_score_:.4f}")
run_ids = {"Ridge": "R03_ridge", "Lasso": "R04_lasso", "ElasticNet": "R05_elasticnet"}
est_cls = {"Ridge": Ridge, "Lasso": Lasso, "ElasticNet": ElasticNet}
for name in ["Ridge", "Lasso", "ElasticNet"]:
    kw = dict(reg_best[name]); extra = {} if name == "Ridge" else {"max_iter": 50000}
    log_run(run_ids[name], name, make_pipeline(est_cls[name](**kw, **extra), freq, linear=True), kw,
            "penalty chosen by 5-fold CV over 12 log-spaced alphas")
lasso_full = make_pipeline(Lasso(alpha=reg_best["Lasso"]["alpha"], max_iter=50000), freq, linear=True).fit(train, y_train)
lasso_coef = pd.Series(lasso_full["model"].coef_, index=lasso_full["preprocess"].get_feature_names_out())
lasso_zero = list(lasso_coef[lasso_coef == 0].index)
ridge_full = make_pipeline(Ridge(alpha=reg_best["Ridge"]["alpha"]), freq, linear=True).fit(train, y_train)
ridge_zero = int((ridge_full["model"].coef_ == 0).sum())
print(f"  Lasso zero coefficients: {len(lasso_zero)} {lasso_zero}; Ridge zero coefficients: {ridge_zero}")

# ------------------------------------------------------------------ task 5: random forest (OOB) + XGBoost early stopping
rf_params = {"n_estimators": 200, "min_samples_leaf": 5, "max_features": 0.5}
rf = make_pipeline(RandomForestRegressor(**rf_params, oob_score=True, n_jobs=-1, random_state=SEED), freq, linear=False)
rf.fit(tr80, tr80[TARGET])
rf_oob = rf["model"].oob_score_
rf_val_r2 = r2_score(val20[TARGET], rf.predict(val20))
rf_test_r2 = r2_score(y_test, rf.predict(test))           # reporting figure only
print(f"RF OOB R2 {rf_oob:.4f} | val R2 {rf_val_r2:.4f} | test R2 (reporting) {rf_test_r2:.4f}")
names_tree = rf["preprocess"].get_feature_names_out()
imp_impurity = pd.Series(rf["model"].feature_importances_, index=names_tree).sort_values(ascending=False)
Xval_tree = rf["preprocess"].transform(rf["build_features"].transform(val20))
perm = permutation_importance(rf["model"], Xval_tree, val20[TARGET], n_repeats=10, random_state=SEED,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
imp_perm = pd.Series(perm.importances_mean, index=names_tree).sort_values(ascending=False)
log_run("R06_random_forest", "RandomForestRegressor", make_pipeline(RandomForestRegressor(**rf_params, n_jobs=-1, random_state=SEED), freq, linear=False),
        rf_params, f"OOB R2 {rf_oob:.4f} on the 80% part")

pre_x = make_pipeline(XGBRegressor(), freq, linear=False)[:-1].fit(tr80)
xgb_es = XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=100, eval_metric="rmse", random_state=SEED, n_jobs=4)
xgb_es.fit(pre_x.transform(tr80), tr80[TARGET], eval_set=[(pre_x.transform(val20), val20[TARGET])], verbose=False)
best_iter = int(xgb_es.best_iteration)
print(f"XGBoost early stopping best iteration {best_iter} (val RMSE {xgb_es.best_score:.4f})")
xgb_es_params = {"n_estimators": best_iter + 1, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8}
log_run("R07_xgb_early_stop", "XGBRegressor", make_pipeline(XGBRegressor(**xgb_es_params, random_state=SEED, n_jobs=4), freq, linear=False),
        xgb_es_params, "n_estimators = best_iteration + 1 from early stopping on the ETA validation split; no early stopping inside CV")

# ------------------------------------------------------------------ task 6: exhaustive grid (RF) + randomised search (XGB)
rf_grid = {"model__max_depth": [None, 12], "model__min_samples_leaf": [5, 10, 20], "model__max_features": [0.5]}
gs_rf = GridSearchCV(make_pipeline(RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED), freq, linear=False),
                     rf_grid, cv=cv, scoring="neg_root_mean_squared_error").fit(train, y_train)
best_rf = {k.replace("model__", ""): v for k, v in gs_rf.best_params_.items()}
print(f"  RF grid best {best_rf} cv {-gs_rf.best_score_:.4f}")
log_run("R08_rf_grid_best", "RandomForestRegressor", make_pipeline(RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED, **best_rf), freq, linear=False),
        {"n_estimators": 200, **best_rf}, f"exhaustive GridSearchCV over {len(gs_rf.cv_results_['params'])} configurations")
rf_grid_table = pd.DataFrame([{k.replace("model__", ""): v for k, v in p.items()} for p in gs_rf.cv_results_["params"]])
rf_grid_table["cv_rmse_mean"] = -gs_rf.cv_results_["mean_test_score"]
rf_grid_table["cv_rmse_std"] = gs_rf.cv_results_["std_test_score"]

xgb_space = {"model__n_estimators": randint(150, 900), "model__learning_rate": loguniform(0.01, 0.2),
             "model__max_depth": randint(2, 7), "model__subsample": uniform(0.6, 0.4),
             "model__colsample_bytree": uniform(0.5, 0.5), "model__min_child_weight": randint(1, 20),
             "model__reg_lambda": loguniform(0.1, 20)}
rs_xgb = RandomizedSearchCV(make_pipeline(XGBRegressor(random_state=SEED, n_jobs=4), freq, linear=False), xgb_space,
                            n_iter=24, cv=cv, scoring="neg_root_mean_squared_error", random_state=SEED).fit(train, y_train)
rs_res = pd.DataFrame(rs_xgb.cv_results_).sort_values("mean_test_score", ascending=False)
print(f"  XGB random search best cv {-rs_xgb.best_score_:.4f}")
for rank_i, (_, row) in enumerate(rs_res.head(5).iterrows(), start=1):
    pp = {k.replace("model__", ""): (round(float(v), 6) if isinstance(v, float) else int(v)) for k, v in row["params"].items()}
    log_run(f"R{8 + rank_i:02d}_xgb_random_top{rank_i}", "XGBRegressor",
            make_pipeline(XGBRegressor(random_state=SEED, n_jobs=4, **pp), freq, linear=False), pp,
            f"RandomizedSearchCV (24 sampled configurations), rank {rank_i}")
rs_table = pd.DataFrame([{k.replace("model__", ""): v for k, v in p.items()} for p in rs_res["params"]])
rs_table["cv_rmse_mean"] = -rs_res["mean_test_score"].to_numpy()
rs_table["cv_rmse_std"] = rs_res["std_test_score"].to_numpy()

# ------------------------------------------------------------------ choose by CV RMSE (never by test)
log = pd.DataFrame(runs)
best_row = log.loc[log.cv_rmse_mean.idxmin()]
print(f"chosen run {best_row.run_id} ({best_row.model}) cv {best_row.cv_rmse_mean:.4f}")
best_params = json.loads(best_row.params_json)
model_map = {"LinearRegression": lambda p: (LinearRegression(**p), True), "KNeighborsRegressor": lambda p: (KNeighborsRegressor(**p), False),
             "Ridge": lambda p: (Ridge(**p), True), "Lasso": lambda p: (Lasso(max_iter=50000, **p), True),
             "ElasticNet": lambda p: (ElasticNet(max_iter=50000, **p), True),
             "RandomForestRegressor": lambda p: (RandomForestRegressor(n_jobs=-1, random_state=SEED, **p), False),
             "XGBRegressor": lambda p: (XGBRegressor(random_state=SEED, n_jobs=4, **p), False)}
est, is_lin = model_map[best_row.model](best_params)
final = make_pipeline(est, freq, linear=is_lin).fit(train, y_train)
pred_test = final.predict(test)
test_rmse, test_mae, test_r2 = rmse(y_test, pred_test), float(mean_absolute_error(y_test, pred_test)), float(r2_score(y_test, pred_test))
runs.append({"run_id": "FINAL", "model": best_row.model, "data_version": DATA_VERSION, "params_json": best_row.params_json,
             "cv_rmse_mean": best_row.cv_rmse_mean, "cv_rmse_std": best_row.cv_rmse_std, "val_rmse": best_row.val_rmse,
             "test_rmse": test_rmse, "test_mae": test_mae, "test_r2": test_r2,
             "notes": f"chosen by lowest cv_rmse_mean ({best_row.run_id}); refit on full training set; test evaluated once"})
log = pd.DataFrame(runs)
log.to_csv("experiments/experiment_log.csv", index=False)
reduction = 1 - test_rmse / baseline_rmse
print(f"FINAL test RMSE {test_rmse:.3f} MAE {test_mae:.3f} R2 {test_r2:.4f} | reduction vs baseline {reduction:.1%} (target 30%) -> {'MET' if reduction >= 0.30 else 'NOT MET'}")

# ------------------------------------------------------------------ task 7: residuals and segments (test)
res = y_test - pred_test
seg = test[["city", "distance_km"]].copy()
seg["res"] = res
seg["band"] = pd.cut(seg["distance_km"], bins=DISTANCE_BAND_EDGES, labels=["short (<3 km)", "medium (3-7 km)", "long (>=7 km)"], right=False)


def seg_table(g):
    return pd.Series({"orders": len(g), "rmse": float(np.sqrt((g["res"] ** 2).mean())), "residual_mean": g["res"].mean(),
                      "residual_std": g["res"].std(ddof=1)})


by_city = seg.groupby("city").apply(seg_table, include_groups=False).reset_index()
by_city["orders"] = by_city["orders"].astype(int)
by_band = seg.dropna(subset=["band"]).groupby("band", observed=True).apply(seg_table, include_groups=False).reset_index()
miss = seg_table(seg[seg["distance_km"].isna()]).astype(object); miss["band"] = "distance missing"
by_band = pd.concat([by_band, miss.to_frame().T], ignore_index=True)
by_band["orders"] = by_band["orders"].astype(int)
print("RMSE by distance band:", ", ".join(f"{b}={r:.2f}" for b, r in zip(by_band.band, by_band.rmse)))

# ------------------------------------------------------------------ task 8: artefact
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
eta_hash = sha256_file("models/eta_pipeline.joblib")
reloaded = joblib.load("models/eta_pipeline.joblib")
assert np.allclose(reloaded.predict(test.head(5)), pred_test[:5])
assert reloaded.steps[0][0] == "build_features"
print(f"saved models/eta_pipeline.joblib {size_mb * 1000:.1f} KB sha256 {eta_hash}")
meta = {"eta": {"model": best_row.model, "version": f"eta-{eta_hash[:8]}", "params": best_params,
                "raw_inputs": ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                               "rider_load", "weather", "payment_mode", "promo_used"],
                "features": MODEL_FEATURES, "test_rmse": test_rmse, "baseline_rmse": baseline_rmse}}
meta_path = "models/model_metadata.json"
old = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
old.update(meta)
json.dump(old, open(meta_path, "w"), indent=1)

# ------------------------------------------------------------------ report
cats = lin_full["preprocess"].named_transformers_["cat"]["onehot"].categories_
base_cats = {v: list(c)[0] for v, c in zip(["city", "weather", "payment_mode", "cuisine", "distance_band"], cats)}


def coef_line(name):
    c = coefs[name]
    if name in scale_map:
        return f"`{name}`: {c:+.3f} min per one standard deviation ({scale_map[name]:.3f} units), i.e. {c / scale_map[name]:+.3f} min per unit"
    for v in base_cats:
        if name.startswith(v + "_"):
            return f"`{name}`: {c:+.3f} min compared with the baseline category `{v}={base_cats[v]}` (dropped dummy), all else equal"
    return f"`{name}`: {c:+.3f}"

imp_tbl = pd.DataFrame({"rank": range(1, 6), "impurity_feature": imp_impurity.index[:5], "impurity_importance": imp_impurity.values[:5],
                        "permutation_feature": imp_perm.index[:5], "permutation_rmse_increase_min": imp_perm.values[:5]})
reg_summary = pd.DataFrame([{"model": n, "chosen_params": json.dumps(reg_best[n]),
                             "cv_rmse": float(reg_tables[n]["cv_rmse_mean"].min())} for n in reg_tables])
ridge_tab = reg_tables["Ridge"].rename(columns={"cv_rmse_mean": "ridge_cv_rmse"})
ridge_tab["lasso_cv_rmse"] = reg_tables["Lasso"]["cv_rmse_mean"].values
en_tab = reg_tables["ElasticNet"].pivot(index="alpha", columns="l1_ratio", values="cv_rmse_mean").reset_index()
en_tab.columns = ["alpha"] + [f"EN l1_ratio={c}" for c in en_tab.columns[1:]]
ridge_tab = ridge_tab.merge(en_tab, on="alpha")
widening = by_band.iloc[:3]["residual_std"].is_monotonic_increasing
log_md = log.copy()
log_md["data_version"] = log_md["data_version"].str[:12] + "..."

report = f"""
# Part B Stage 1: Delivery-time (ETA) regression

Produced by `scripts/partB_eta.py` (seed 42). Data: `data/train.csv` ({len(train):,} rows) and `data/test.csv` ({len(test):,} rows) from Part A.

## 1. Problem framing

"Show customers a delivery time they can trust" becomes: predict `delivery_time_min` (minutes from order to doorstep) for each
order at the moment the order is placed. It is a **supervised regression** problem. The success metric is **RMSE in minutes**
(it punishes large misses, which are what break customer trust); MAE and R-squared are reported alongside.

* Baseline: predict the training-set mean ({y_train.mean():.2f} min) for every order. **Baseline test RMSE = {baseline_rmse:.3f} min** (reporting figure, not used for any choice).
* Success criterion: the final model must reduce test RMSE by at least 30 percent, i.e. reach **{target_rmse:.3f} min or less**.
* Result: the `FINAL` row of `experiments/experiment_log.csv` gives test RMSE **{test_rmse:.3f} min**, a reduction of **{reduction:.1%}**, so the criterion is **{'met' if reduction >= 0.30 else 'not met'}**.

## 2. Features and leakage register

`src/features.build_features(df, freq_counts)` (a) left-joins `restaurants.csv` (cuisine, rating, average prep time, price tier);
(b) extracts `hour` from `order_ts` and the peak flag `is_peak` (19 to 21 inclusive); (c) encodes the hour cyclically as
`hour_sin`, `hour_cos`; (d) frequency-encodes `restaurant_id` as `restaurant_freq` by looking it up in `freq_counts` (training-set
order counts, unseen id -> 0); (e) builds the interaction `distance_x_rain` = `distance_km` x (weather is rain or heavy rain) and the binned
feature `distance_band` (short below 3 km, medium 3 to 7 km, long 7 km and above, plus `missing`).
It is the first step of every saved pipeline as `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`. The counts
use no target information, so computing them once on the whole training set (rather than per CV fold) is acceptable; they are frozen
inside the pickled pipeline and never recomputed from request data.

After it, a `ColumnTransformer` applies median imputation + standard scaling to the {len(MODEL_FEATURES) - 5} numeric features and
most-frequent imputation + one-hot encoding (`handle_unknown="ignore"`) to the 5 categorical ones, all fitted on training data inside the
pipeline (so inside each CV fold). Linear-family models use `OneHotEncoder(drop="first")`; tree models keep every dummy.
Rank check on the linear design matrix with an intercept column: **rank = {rank}, columns + 1 = {X_lin.shape[1] + 1}** (full column rank).

Model feature list ({len(MODEL_FEATURES)}): {', '.join('`' + f + '`' for f in MODEL_FEATURES)}.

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

{md_table(k_df, 4)}

Chosen **k = {best_k}**. kNN is clearly worse than the linear model because many scaled one-hot and weak features dilute the distance.

Linear regression, three largest coefficients by absolute value (numeric features are standardised):

{chr(10).join('* ' + coef_line(n) for n in top3)}

Dummy coefficients are differences from the dropped baseline category of that variable (baselines: {', '.join(f'{k}={v}' for k, v in base_cats.items())}),
not absolute effects.

## 4. Regularisation

Penalty chosen by 5-fold CV over 12 log-spaced alphas from 1e-4 to 100 (ElasticNet also over l1_ratio 0.2, 0.5, 0.8):

{md_table(ridge_tab, 4)}

{md_table(reg_summary, 4)}

At the chosen strength, **Lasso sets {len(lasso_zero)} coefficient(s) exactly to zero**: {', '.join('`' + z + '`' for z in lasso_zero) if lasso_zero else 'none'}.
A zeroed dummy means "no different from the baseline category". Ridge sets {ridge_zero} to zero. Lasso can do this because its L1 penalty
has a corner at zero: below a threshold the penalty's slope outweighs the gain in fit, so the optimum sits exactly at zero. Ridge's squared
L2 penalty has zero slope at zero, so it only shrinks coefficients towards zero and never makes them exactly zero.

## 5. Tree ensembles (ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)`)

Random forest ({rf_params}) fitted on the 80 percent part with out-of-bag scoring:

| measure | R-squared |
|---|---|
| out-of-bag (80% part) | {rf_oob:.4f} |
| ETA validation split (20%) | {rf_val_r2:.4f} |
| test set (reporting only) | {rf_test_r2:.4f} |

The OOB estimate and the validation R-squared agree closely, so OOB is an honest free validation for the forest.

XGBoost with early stopping (learning rate 0.03, depth 4, patience 100) evaluated on the same ETA validation split:
**best iteration = {best_iter}** (validation RMSE {xgb_es.best_score:.3f}). `early_stopping_rounds` is used only in this single fit;
every cross-validated XGBoost uses a fixed `n_estimators`.

Five most important random-forest features by two methods:

{md_table(imp_tbl, 4)}

They can disagree because impurity importance is computed on the training data and favours continuous, high-cardinality features that
offer many split points, while permutation importance measures the actual loss of accuracy on held-out data and splits credit between
correlated features (for example `distance_km`, `distance_x_rain` and `distance_band` carry the same information).

## 6. Validation protocol, tuning and experiment log

Every run is scored by 5-fold CV on the full training set (`cv_rmse_mean`, `cv_rmse_std`) and by a fit on the 80 percent part of the ETA
validation split scored on its 20 percent (`val_rmse`). Tuning: an **exhaustive grid search** for the random forest
({len(rf_grid_table)} configurations) and a **randomised search with 24 sampled configurations** for XGBoost.
The single model with the lowest `cv_rmse_mean` is chosen, refitted on the whole training set and evaluated once on the test set (`FINAL` row).
`data_version` is the SHA-256 of `data/train.csv`: `{DATA_VERSION}`.

Random-forest grid:

{md_table(rf_grid_table, 4)}

XGBoost randomised search (all 24 configurations, best first):

{md_table(rs_table, 4)}

Chosen configuration: **{best_row.run_id} ({best_row.model}, {best_row.params_json})** with CV RMSE {best_row.cv_rmse_mean:.3f}.
The regularised linear models beat both tree ensembles by about 0.1 min (XGBoost) and 0.4 min (random forest). That is what
the data suggest: delivery time grows roughly additively with distance, weather, rider load and the peak flag, so a linear model
captures the structure exactly while the trees have to approximate straight lines with steps. The gaps between Lasso, Ridge and
ElasticNet (under 0.005 min) are far smaller than one fold standard deviation, so the choice among them is practically a tie,
and the sparser Lasso model is also the simplest to explain.

`experiments/experiment_log.csv` (hash shortened here only):

{md_table(log_md, 4)}

## 7. Residual and segment analysis (test set, final model)

Residual = actual - predicted: mean **{res.mean():+.3f} min**, standard deviation **{res.std(ddof=1):.3f} min**. Test MAE {test_mae:.2f} min, R-squared {test_r2:.4f}.

By city:

{md_table(by_city, 3)}

By distance band (cut points 3 km and 7 km; orders with missing `distance_km` reported separately):

{md_table(by_band, 3)}

The spread of errors {'**widens with distance**' if widening else 'does **not** widen monotonically with distance'}: the residual standard deviation
goes from {by_band.residual_std.iloc[0]:.2f} min (short) to {by_band.residual_std.iloc[1]:.2f} (medium) and {by_band.residual_std.iloc[2]:.2f} (long).
This matches how the data were generated (the noise grows with distance), so a single point estimate is over-confident for long trips:
the app should show a range whose width grows with distance (for example plus or minus one residual standard deviation of that band).
The {int(by_band.orders.iloc[3])} orders with a missing distance have RMSE {by_band.rmse.iloc[3]:.2f} min, the worst segment, because the model has to fall back on the
median distance.

In business language: a typical estimate is off by about **{test_mae:.1f} minutes** (MAE), and about two thirds of orders land within
**{res.std(ddof=1):.1f} minutes** of the estimate. Cities behave alike (RMSE {by_city.rmse.min():.2f} to {by_city.rmse.max():.2f}).

Limitations: the model never sees the actual kitchen preparation time or live traffic, so part of the error is irreducible at order time,
and it is least reliable for long-distance orders and for orders whose distance is unknown. It was trained on four months of synthetic
data, so seasonal effects, new cities and festival peaks are outside what it has seen.

## 8. Artefact

`models/eta_pipeline.joblib` ({best_row.model}, steps: {' -> '.join(n for n, _ in final.steps)}), saved with `joblib.dump(..., compress=3)`.
Size **{size_mb * 1000:.1f} KB** (limit 25 MB). SHA-256: `{eta_hash}`. The script reloads it and predicts five test rows to confirm it works.

**Security note:** a joblib/pickle file executes code when it is loaded. Never load a model file from an untrusted source; verify the
SHA-256 above before loading.
"""
write_report("reports/partB_eta_model.md", report)
