"""Part B Stage 2: cancellation-risk classifier for a rare event.

Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel.py
Writes models/cancel_pipeline.joblib, models/cancel_threshold.json, experiments/cancel_cost_sweep.csv
and reports/partB_cancel_risk.md. No choice (model, threshold) uses the test set.
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES, build_features,
                          compute_freq_counts, load_split, make_pipeline)
from src.utils import SEED, md_table, set_seed, sha256_file, write_report

warnings.filterwarnings("ignore", category=UserWarning)
set_seed(SEED)
TARGET = "cancelled"
COST_FN, COST_FP = 120, 15

train, test = load_split()
y, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
freq = compute_freq_counts(train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def cost_per_1000(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000


# ------------------------------------------------------------------ task 9: framing and imbalance
counts = pd.DataFrame({"set": ["train", "test"], "completed (0)": [(y == 0).sum(), (y_test == 0).sum()],
                       "cancelled (1)": [(y == 1).sum(), (y_test == 1).sum()],
                       "positive_rate": [y.mean(), y_test.mean()]})
dummy_acc = float((y_test == 0).mean())
noskill_prauc = float(y_test.mean())
print(f"positives train {y.sum()} / test {y_test.sum()}; dummy accuracy {dummy_acc:.4f}; no-skill PR-AUC {noskill_prauc:.4f}")


# ------------------------------------------------------------------ task 10: leakage demonstration
def build_features_leaky(df, freq_counts):
    out = build_features(df, freq_counts)
    out["refund_issued"] = df["refund_issued"].to_numpy().astype(float)
    out["delivery_time_min"] = df["delivery_time_min"].to_numpy().astype(float)
    return out


leaky_pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
     NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES)])
leaky = Pipeline([("build_features", FunctionTransformer(build_features_leaky, kw_args={"freq_counts": freq})),
                  ("preprocess", leaky_pre), ("model", LogisticRegression(max_iter=2000))]).fit(train, y)
leaky_auc = roc_auc_score(y_test, leaky.predict_proba(test)[:, 1])
print(f"leaky logistic regression test ROC-AUC {leaky_auc:.4f} (reporting only; leak-free features used from here on)")

# ------------------------------------------------------------------ task 11: logistic regression
def eval_at(pipe, thr=0.5):
    p = pipe.predict_proba(test)[:, 1]
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return p, pred, dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


lr = make_pipeline(LogisticRegression(max_iter=2000), freq, linear=True).fit(train, y)
p_lr, pred_lr, cm_lr = eval_at(lr)
hand_p = cm_lr["tp"] / (cm_lr["tp"] + cm_lr["fp"]) if cm_lr["tp"] + cm_lr["fp"] else 0.0
hand_r = cm_lr["tp"] / (cm_lr["tp"] + cm_lr["fn"])
hand_f1 = 2 * hand_p * hand_r / (hand_p + hand_r) if hand_p + hand_r else 0.0
lib = (precision_score(y_test, pred_lr, zero_division=0), recall_score(y_test, pred_lr), f1_score(y_test, pred_lr))
assert abs(hand_p - lib[0]) < 1e-12 and abs(hand_r - lib[1]) < 1e-12 and abs(hand_f1 - lib[2]) < 1e-12
print(f"LR default @0.5 {cm_lr} | hand P/R/F1 {hand_p:.4f}/{hand_r:.4f}/{hand_f1:.4f} == library")
five = test.sample(5, random_state=SEED).index
five_tbl = pd.DataFrame({"order_id": test.loc[five, "order_id"].values, "actual": y_test[five],
                         "predicted_probability": p_lr[five], "predicted_class_at_0.5": pred_lr[five]})
lrw = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq, linear=True).fit(train, y)
p_lrw, pred_lrw, cm_lrw = eval_at(lrw)
hand_pw = cm_lrw["tp"] / (cm_lrw["tp"] + cm_lrw["fp"]); hand_rw = cm_lrw["tp"] / (cm_lrw["tp"] + cm_lrw["fn"])
hand_f1w = 2 * hand_pw * hand_rw / (hand_pw + hand_rw)
assert abs(hand_pw - precision_score(y_test, pred_lrw)) < 1e-12 and abs(hand_f1w - f1_score(y_test, pred_lrw)) < 1e-12
print(f"LR balanced @0.5 {cm_lrw} | P/R/F1 {hand_pw:.4f}/{hand_rw:.4f}/{hand_f1w:.4f}")

# ------------------------------------------------------------------ task 12: five approaches, same stratified folds
spw = float((y == 0).sum() / (y == 1).sum())
approaches = {
    "(a) logistic regression, default": make_pipeline(LogisticRegression(max_iter=2000), freq, linear=True),
    "(b) logistic regression, class weights": make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq, linear=True),
    "(c) logistic regression + SMOTE in each training fold": make_pipeline(LogisticRegression(max_iter=2000), freq, linear=True,
                                                                           sampler=SMOTE(random_state=SEED)),
    "(d) random forest, class weights": make_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight="balanced",
                                                                             n_jobs=-1, random_state=SEED), freq, linear=False),
    "(e) XGBoost, scale_pos_weight": make_pipeline(XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                                                                 colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                                                                 random_state=SEED, n_jobs=4), freq, linear=False),
}
scoring = {"precision": make_scorer(precision_score, zero_division=0), "recall": "recall", "f1": "f1",
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cmp_rows = []
for name, pipe in approaches.items():
    r = cross_validate(pipe, train, y, cv=skf, scoring=scoring)
    cmp_rows.append({"approach": name, "precision": r["test_precision"].mean(), "recall": r["test_recall"].mean(),
                     "f1": r["test_f1"].mean(), "pr_auc": r["test_pr_auc"].mean(), "pr_auc_fold_std": r["test_pr_auc"].std(),
                     "roc_auc": r["test_roc_auc"].mean()})
    print(f"  {name:<55} PR-AUC {r['test_pr_auc'].mean():.4f} +/- {r['test_pr_auc'].std():.4f}")
cmp_df = pd.DataFrame(cmp_rows)
ordered = cmp_df.sort_values("pr_auc", ascending=False).reset_index(drop=True)
best_name = ordered.loc[0, "approach"]
near_tie = (ordered.loc[0, "pr_auc"] - ordered.loc[1, "pr_auc"]) < ordered.loc[0, "pr_auc_fold_std"]
print(f"best approach by mean CV PR-AUC: {best_name} (near tie with {ordered.loc[1, 'approach']}: {near_tie})")
best_pipe = approaches[best_name]

# ------------------------------------------------------------------ task 13: decision tree and pruning
pre_tree = make_pipeline(DecisionTreeClassifier(), freq, linear=False)[:-1].fit(train)
Xtr_t, Xte_t = pre_tree.transform(train), pre_tree.transform(test)
tree_names = list(pre_tree.named_steps["preprocess"].get_feature_names_out())
full_tree = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xtr_t, y)
pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=SEED).fit(Xtr_t, y)
tree_tbl = pd.DataFrame([
    {"tree": f"unpruned (depth {full_tree.get_depth()}, {full_tree.get_n_leaves()} leaves)",
     "train_pr_auc": average_precision_score(y, full_tree.predict_proba(Xtr_t)[:, 1]),
     "test_pr_auc": average_precision_score(y_test, full_tree.predict_proba(Xte_t)[:, 1])},
    {"tree": f"pruned (max_depth 4, min_samples_leaf 50, {pruned.get_n_leaves()} leaves)",
     "train_pr_auc": average_precision_score(y, pruned.predict_proba(Xtr_t)[:, 1]),
     "test_pr_auc": average_precision_score(y_test, pruned.predict_proba(Xte_t)[:, 1])}])
tree_tbl["gap"] = tree_tbl["train_pr_auc"] - tree_tbl["test_pr_auc"]
p1 = y.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = float(full_tree.tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9
print(f"root Gini by hand {gini_hand:.10f} == library {gini_lib:.10f}")
rules = export_text(pruned, feature_names=tree_names, max_depth=4, decimals=3)

# ------------------------------------------------------------------ task 14: threshold by business cost (training OOF only)
oof = cross_val_predict(best_pipe, train, y, cv=skf, method="predict_proba")[:, 1]
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
sweep = []
for t in thresholds:
    pred = (oof >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sweep.append({"threshold": t, "fn": fn, "fp": fp, "tp": tp, "flag_rate": pred.mean(),
                  "cost_per_1000": (COST_FN * fn + COST_FP * fp) / len(y) * 1000})
sweep = pd.DataFrame(sweep)
sweep.to_csv("experiments/cancel_cost_sweep.csv", index=False)
best_t = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
print(f"cost-optimal threshold on training OOF: {best_t:.2f} (cost {sweep.cost_per_1000.min():.1f} INR / 1000 orders)")

final = best_pipe.fit(train, y)
p_test = final.predict_proba(test)[:, 1]
test_rows = []
for label, t in [(f"chosen {best_t:.2f}", best_t), ("default 0.50", 0.5)]:
    pred = (p_test >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    test_rows.append({"threshold": label, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                      "precision": precision_score(y_test, pred, zero_division=0), "recall": recall_score(y_test, pred),
                      "cost_inr_per_1000": cost_per_1000(y_test, pred)})
test_tbl = pd.DataFrame(test_rows)
test_prauc = average_precision_score(y_test, p_test)
test_rocauc = roc_auc_score(y_test, p_test)
print(f"final test PR-AUC {test_prauc:.4f}; cost at chosen {test_tbl.cost_inr_per_1000[0]:.1f} vs 0.5 {test_tbl.cost_inr_per_1000[1]:.1f} INR/1000")
implied = spw * (15 / 120) / (1 + spw * (15 / 120))
nothing_cost = COST_FN * y_test.sum() / len(y_test) * 1000
# risk bands for Part E oversight: low < chosen threshold <= medium < high (high = threshold where OOF precision >= 0.5 or 2x chosen)
json.dump({"threshold": best_t, "chosen_on": "training out-of-fold probabilities (5-fold stratified, seed 42)",
           "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP, "model": best_name,
           "oof_cost_per_1000": float(sweep.cost_per_1000.min())}, open("models/cancel_threshold.json", "w"), indent=1)

# ------------------------------------------------------------------ task 15: SHAP on the XGBoost model
import shap  # noqa: E402

xgb_pipe = approaches["(e) XGBoost, scale_pos_weight"]
if best_name != "(e) XGBoost, scale_pos_weight":
    xgb_pipe = xgb_pipe.fit(train, y)
pre_x = xgb_pipe[:-1]
xgb_model = xgb_pipe.named_steps["model"]
Xte_x = pre_x.transform(test)
x_names = list(pre_x.named_steps["preprocess"].get_feature_names_out())
explainer = shap.TreeExplainer(xgb_model)
sv = explainer.shap_values(Xte_x)
base_value = float(np.ravel(explainer.expected_value)[0])
margin = xgb_model.predict(Xte_x, output_margin=True)
glob = pd.Series(np.abs(sv).mean(axis=0), index=x_names).sort_values(ascending=False).head(5)
glob_tbl = pd.DataFrame({"feature": glob.index, "mean_abs_shap": glob.values})
p_x = xgb_model.predict_proba(Xte_x)[:, 1]
order_idx = {"highest risk": int(np.argmax(p_x)), "near median": int(np.argsort(p_x)[len(p_x) // 2]), "lowest risk": int(np.argmin(p_x))}
shap_rows, shap_sentences = [], []
raw_cols = ["order_id", "distance_km", "rider_load", "weather", "payment_mode", "order_value_inr", "promo_used"]
for label, i in order_idx.items():
    total = base_value + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4, (label, total, margin[i])
    top = pd.Series(sv[i], index=x_names).reindex(pd.Series(sv[i], index=x_names).abs().sort_values(ascending=False).index[:3])
    shap_rows.append({"order": label, "order_id": int(test.iloc[i]["order_id"]), "probability": p_x[i], "base_value": base_value,
                      "top_1": f"{top.index[0]} {top.iloc[0]:+.3f}", "top_2": f"{top.index[1]} {top.iloc[1]:+.3f}",
                      "top_3": f"{top.index[2]} {top.iloc[2]:+.3f}", "base_plus_sum": total, "raw_margin": float(margin[i])})
    r = test.iloc[i]
    shap_sentences.append((label, r, top, p_x[i]))
print("SHAP additivity holds for 3 orders (|base + sum - margin| < 1e-4)")
shap_tbl = pd.DataFrame(shap_rows)
order_ctx = pd.DataFrame([{c: test.iloc[i][c] for c in raw_cols} | {"order": lbl} for lbl, i in order_idx.items()])

# ------------------------------------------------------------------ task 16: save
joblib.dump(final, "models/cancel_pipeline.joblib", compress=3)
size_kb = os.path.getsize("models/cancel_pipeline.joblib") / 1e3
cancel_hash = sha256_file("models/cancel_pipeline.joblib")
assert final.steps[0][0] == "build_features"
print(f"saved models/cancel_pipeline.joblib {size_kb:.1f} KB; threshold {best_t:.2f} -> models/cancel_threshold.json")
meta_path = "models/model_metadata.json"
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
meta["cancel"] = {"model": best_name, "version": f"cancel-{cancel_hash[:8]}", "features": MODEL_FEATURES,
                  "threshold": best_t, "test_pr_auc": float(test_prauc)}
json.dump(meta, open(meta_path, "w"), indent=1)


NICE = {"distance_km": "the delivery distance", "rider_load": "the rider's current load", "order_value_inr": "the basket value",
        "payment_mode_cod": "cash-on-delivery payment", "promo_used": "the promo flag", "avg_prep_min": "the restaurant's usual prep time",
        "weather_heavy_rain": "heavy rain", "distance_x_rain": "distance in rain", "items": "the item count"}


def describe(label, r, top, prob):
    def val(c):
        v = r.get(c, np.nan)
        return "missing" if pd.isna(v) else v
    facts = (f"{val('payment_mode')} payment, weather {val('weather')}, distance {val('distance_km')} km, rider load {val('rider_load')}, "
             f"basket INR {val('order_value_inr')}, promo {val('promo_used')}")
    parts = [f"{NICE.get(n, '`' + n + '`')} {'pushes the risk up' if v > 0 else 'pulls the risk down'} ({v:+.2f})" for n, v in top.items()]
    action = ("flag it for a confirmation call before a rider is dispatched" if prob >= best_t else "no action is needed")
    return f"* **{label}** (order {int(r['order_id'])}; {facts}; probability {prob:.3f}): mainly {', '.join(parts)}, so {action}."


cm_tbl = pd.DataFrame([{"model": "LR default @0.5", **cm_lr, "precision": lib[0], "recall": lib[1], "f1": lib[2]},
                       {"model": "LR class_weight=balanced @0.5", **cm_lrw, "precision": hand_pw, "recall": hand_rw, "f1": hand_f1w}])
hand_tbl = pd.DataFrame([{"metric": "precision = TP/(TP+FP)", "hand": hand_p, "library": lib[0]},
                         {"metric": "recall = TP/(TP+FN)", "hand": hand_r, "library": lib[1]},
                         {"metric": "F1 = 2PR/(P+R)", "hand": hand_f1, "library": lib[2]}])
t_int = (sweep.threshold * 100).round().astype(int)
sweep_show = sweep[(t_int % 5 == 0) | (t_int == round(best_t * 100))]

report = f"""
# Part B Stage 2: Cancellation-risk classifier

Produced by `scripts/partB_cancel.py` (seed 42). Same Part A split as Stage 1, the same `build_features` step and the same leak-free
feature list ({len(MODEL_FEATURES)} features: `prep_time_min` excluded, `rider_load` kept, see below).

## 9. Framing and imbalance

Positive class: `cancelled = 1` (the order is cancelled before delivery). The model is scored at order time.

{md_table(counts, 4)}

* "Never cancelled" dummy classifier: test accuracy **{dummy_acc:.4f}** while catching zero cancellations.
* No-skill precision-recall AUC = positive rate = **{noskill_prauc:.4f}** (test).

Accuracy is a poor headline metric because a model that never flags anything already scores about {dummy_acc:.0%}; ROC-AUC is also flattering
here because its false-positive rate is divided by the huge number of negatives, so thousands of wasted calls barely move it.
Precision-recall AUC looks only at how well the model ranks the rare cancellations and how pure its flags are, which is what the
operations team pays for, and its no-skill level ({noskill_prauc:.3f}) makes any lift easy to read.

## 10. Leakage audit

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` reaches test **ROC-AUC = {leaky_auc:.4f}** (reporting figure only).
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

{md_table(cm_tbl, 4)}

Hand calculation from the confusion-matrix cells versus scikit-learn (asserted equal to 1e-12):

{md_table(hand_tbl, 6)}

Class predictions versus predicted probabilities for five test orders:

{md_table(five_tbl, 4)}

The default model's probabilities rarely cross 0.5 because only {y.mean():.1%} of orders are cancelled, so `predict` almost never says 1 and recall is tiny.
The class-weighted model multiplies the loss of each cancellation by about {spw:.0f}, which shifts probabilities upwards: recall jumps
and precision falls. Neither 0.5 cut-off is a business choice, which is why task 14 tunes the threshold by cost.

## 12. Five approaches, stratified 5-fold CV on the training set

Same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` folds for every approach. SMOTE sits inside an
`imblearn.pipeline.Pipeline` (`build_features -> preprocess -> SMOTE -> model`): the sampler runs only during `fit`, i.e. on each training fold,
and is skipped at `predict` time, so validation folds and the test set are never oversampled. XGBoost uses
`scale_pos_weight = negatives/positives = {spw:.3f}`.

{md_table(cmp_df, 4)}

Best by mean CV precision-recall AUC: **{best_name}** ({ordered.loc[0, 'pr_auc']:.4f}).
{'The gap to the runner-up (' + ordered.loc[1, 'approach'] + f", {ordered.loc[1, 'pr_auc']:.4f}) is smaller than one fold standard deviation ({ordered.loc[0, 'pr_auc_fold_std']:.4f}), so this is a statistical near-tie; the stated criterion still picks the higher mean." if near_tie else 'The gap to the runner-up is larger than one fold standard deviation.'}
Note that precision, recall and F1 in this table are at the default 0.5 cut-off, which is why the unweighted default looks poor on recall;
the ranking metric PR-AUC does not depend on the cut-off.

## 13. Decision tree and pruning

{md_table(tree_tbl, 4)}

The unpruned tree memorises the training set (training PR-AUC near 1) and generalises badly; pruning to depth 4 with at least 50 orders
per leaf cuts the train-test gap from {tree_tbl.gap[0]:.3f} to {tree_tbl.gap[1]:.3f}.

Root-node Gini impurity by hand, 1 - (p0^2 + p1^2) with p1 = {p1:.6f}: **{gini_hand:.10f}**; library `tree_.impurity[0]` = {gini_lib:.10f} (asserted equal within 1e-9).

Pruned tree rules (depth at most 4; numeric thresholds are in standardised units):

```
{rules}```

## 14. Threshold tuning by business cost

False negative (missed cancellation, wasted rider dispatch) = INR {COST_FN}; false positive (unnecessary confirmation call) = INR {COST_FP}.
Expected cost per 1,000 orders = (120 FN + 15 FP) / orders x 1000. Thresholds 0.05 to 0.95 in steps of 0.01 are swept on **5-fold
out-of-fold probabilities of the chosen model on the training set** (full sweep in `experiments/cancel_cost_sweep.csv`; every 0.05 shown below plus the optimum):

{md_table(sweep_show, 4)}

**Chosen threshold: {best_t:.2f}** (lowest training OOF cost, {sweep.cost_per_1000.min():.1f} INR per 1,000 orders), saved in `models/cancel_threshold.json`.
For perfectly calibrated probabilities the cost-optimal cut-off would be 15 / (120 + 15) = 0.111. The chosen model is
{'trained with class weighting, which multiplies the odds of every order by about ' + f'{spw:.1f}' + ', so that calibrated cut-off corresponds to about ' + f'{implied:.2f}' + ' on this model' + chr(39) + 's probability scale, close to the threshold found by the sweep' if 'scale_pos_weight' in best_name or 'class weights' in best_name or 'SMOTE' in best_name else 'unweighted, so its probabilities are roughly calibrated and the sweep lands near that value'}.
Applied unchanged to the test set:

{md_table(test_tbl, 4)}

For reference, flagging nothing would cost {nothing_cost:.1f} INR per 1,000 test orders. Test PR-AUC of the final model {test_prauc:.4f}
(ROC-AUC {test_rocauc:.4f}).

## 15. SHAP explanation (XGBoost, tree explainer)

Global importance (mean absolute SHAP value on the test set, log-odds units):

{md_table(glob_tbl, 4)}

Three test orders (base value = {base_value:.4f} log-odds; additivity base + sum of SHAP = raw margin asserted within 1e-4):

{md_table(shap_tbl, 4)}

{md_table(order_ctx, 2)}

{chr(10).join(describe(*s) for s in shap_sentences)}

## 16. Saved artefacts

* `models/cancel_pipeline.joblib`: {best_name}, steps {' -> '.join(n for n, _ in final.steps)}; {size_kb:.1f} KB; SHA-256 `{cancel_hash}`.
* `models/cancel_threshold.json`: threshold {best_t:.2f} with the costs it was chosen under.
* Never load a joblib file from an untrusted source: unpickling runs code.
"""
write_report("reports/partB_cancel_risk.md", report)
