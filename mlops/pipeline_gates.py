"""Release gates: data quality, model quality and output sanity. Exits non-zero if any gate fails.

    PYTHONPATH=. python -m mlops.pipeline_gates                                  # normal run on data/train.csv
    PYTHONPATH=. python -m mlops.pipeline_gates --constant-column distance_km    # deliberately failing run
    PYTHONPATH=. python -m mlops.pipeline_gates --min-minority-share 0.03        # relaxed threshold for a rare event
"""
from __future__ import annotations

import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import MODEL_FEATURES, build_features

EXPECTED_RAW_FEATURES = len(MODEL_FEATURES)          # 18 columns produced by build_features


def data_quality_gate(train: pd.DataFrame, cancel_pipe, min_minority_share: float = 0.05) -> tuple[bool, list[str]]:
    reasons = []
    freq = cancel_pipe.named_steps["build_features"].kw_args["freq_counts"]
    feats = build_features(train, freq)
    X = cancel_pipe[:-1].transform(train)
    X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)
    expected_out = len(cancel_pipe.named_steps["preprocess"].get_feature_names_out())
    if np.isnan(X).any():
        reasons.append(f"{int(np.isnan(X).sum())} missing values remain after the pipeline's imputation")
    if feats.shape[1] != EXPECTED_RAW_FEATURES:
        reasons.append(f"feature count {feats.shape[1]} != expected {EXPECTED_RAW_FEATURES}")
    if X.shape[1] != expected_out:
        reasons.append(f"encoded feature count {X.shape[1]} != expected {expected_out}")
    target = set(pd.unique(train["cancelled"].dropna()))
    if not target <= {0, 1} or len(target) != 2:
        reasons.append(f"target 'cancelled' is not binary: values {sorted(target)}")
    constant = [c for c in MODEL_FEATURES if feats[c].nunique(dropna=True) <= 1]
    if constant:
        reasons.append(f"constant feature(s): {constant}")
    share = float(train["cancelled"].mean())
    minority = min(share, 1 - share)
    if minority < min_minority_share:
        reasons.append(f"minority-class share {minority:.4f} < {min_minority_share}")
    return not reasons, reasons or [f"{len(train)} rows, {feats.shape[1]} features ({X.shape[1]} encoded), no missing after imputation, "
                                    f"binary target, no constant feature, minority share {minority:.4f} >= {min_minority_share}"]


def model_gate(train, test, eta_pipe, cancel_pipe) -> tuple[bool, list[str], dict]:
    reasons = []
    eta_pred = eta_pipe.predict(test)
    rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], eta_pred)))
    base = float(np.sqrt(mean_squared_error(test["delivery_time_min"], np.full(len(test), train["delivery_time_min"].mean()))))
    proba = cancel_pipe.predict_proba(test)[:, 1]
    pr_auc = float(average_precision_score(test["cancelled"], proba)) if not np.isnan(proba).any() else float("nan")
    pos = float(test["cancelled"].mean())
    if not rmse <= 0.7 * base:
        reasons.append(f"ETA RMSE {rmse:.3f} is not at least 30% below baseline {base:.3f}")
    if not pr_auc >= 2 * pos:
        reasons.append(f"cancel PR-AUC {pr_auc:.4f} < 2 x positive rate {2 * pos:.4f}")
    if np.isnan(proba).any():
        reasons.append("predicted probabilities contain NaN")
    ok = not reasons
    info = {"eta_rmse": rmse, "eta_baseline": base, "pr_auc": pr_auc, "positive_rate": pos}
    return ok, reasons or [f"ETA RMSE {rmse:.3f} <= 0.7 x baseline {base:.3f} ({0.7 * base:.3f}); PR-AUC {pr_auc:.4f} >= 2 x {pos:.4f}; no NaN"], {"eta": eta_pred, "proba": proba, **info}


def output_gate(eta_pred, proba, threshold) -> tuple[bool, list[str]]:
    reasons = []
    labels = (np.asarray(proba) >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append(f"labels outside {{0, 1}}: {sorted(set(np.unique(labels)))}")
    if not (np.asarray(eta_pred) > 0).all():
        reasons.append(f"{int((np.asarray(eta_pred) <= 0).sum())} non-positive ETA predictions")
    return not reasons, reasons or [f"labels in {{0, 1}} ({int(labels.sum())} flagged of {len(labels)}); all {len(eta_pred)} ETAs positive (min {np.min(eta_pred):.2f})"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority-share", type=float, default=0.05)
    ap.add_argument("--constant-column", default=None, help="make a copy of the training data with this column constant (failing demo)")
    a = ap.parse_args(argv)
    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    if a.constant_column:
        train = train.copy()
        train[a.constant_column] = train[a.constant_column].median()
        print(f"[demo] training copy with '{a.constant_column}' set to the constant {train[a.constant_column].iloc[0]}")
    eta_pipe, cancel_pipe = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]

    results = []
    ok, why = data_quality_gate(train, cancel_pipe, a.min_minority_share); results.append(("data-quality gate", ok, why))
    ok, why, out = model_gate(train, test, eta_pipe, cancel_pipe); results.append(("model gate", ok, why))
    ok, why = output_gate(out["eta"], out["proba"], threshold); results.append(("output gate", ok, why))
    for name, ok, why in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
        for w in why:
            print(f"      - {w}")
    failed = [n for n, ok, _ in results if not ok]
    print("RELEASE BLOCKED: " + ", ".join(failed) if failed else "ALL GATES PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
