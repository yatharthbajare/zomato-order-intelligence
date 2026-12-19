"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI).

PSI uses 10 bins whose edges are the reference quantiles (duplicate edges dropped, outer edges open to +/- infinity),
1e-4 added to empty bins, PSI = sum((actual - expected) * ln(actual / expected)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def _shares(counts: np.ndarray) -> np.ndarray:
    shares = counts / counts.sum()
    return np.where(shares == 0, EPS, shares)


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> tuple[float, int]:
    ref, cur = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    n_bins = max(len(edges) - 1, 1)
    cut = np.r_[-np.inf, edges[1:-1], np.inf] if len(edges) > 1 else np.array([-np.inf, np.inf])
    e = np.histogram(ref, bins=cut)[0].astype(float)
    a = np.histogram(cur, bins=cut)[0].astype(float)
    pe, pa = _shares(e), _shares(a)
    return float(np.sum((pa - pe) * np.log(pa / pe))), n_bins


def psi_categorical(ref: pd.Series, cur: pd.Series, categories=WEATHER_CATS) -> float:
    r = ref.fillna("missing").value_counts().reindex(categories, fill_value=0).to_numpy(float)
    c = cur.fillna("missing").value_counts().reindex(categories, fill_value=0).to_numpy(float)
    pe, pa = _shares(r), _shares(c)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def status(psi: float) -> str:
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, model_features: list[str]) -> pd.DataFrame:
    rows = []
    for col in NUMERIC_INPUTS:
        ks = stats.ks_2samp(ref[col].dropna(), cur[col].dropna())
        psi, nb = psi_numeric(ref[col], cur[col])
        rows.append({"feature": col, "model_use": "model feature" if col in model_features else "not a model feature",
                     "bins_used": nb, "ks_statistic": ks.statistic, "ks_p_value": ks.pvalue, "psi": psi, "status": status(psi)})
    psi_w = psi_categorical(ref["weather"], cur["weather"])
    rows.append({"feature": "weather (clear/rain/heavy_rain/missing)", "model_use": "model feature", "bins_used": 4,
                 "ks_statistic": np.nan, "ks_p_value": np.nan, "psi": psi_w, "status": status(psi_w)})
    return pd.DataFrame(rows)


def shifted_copy(test: pd.DataFrame, seed: int = 42, heavy_share: float = 0.25) -> tuple[pd.DataFrame, int]:
    """distance_km + 4 km; relabel randomly chosen non-heavy_rain rows (missing included) until heavy_rain = 25%."""
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(heavy_share * len(s)))
    current = int((s["weather"] == "heavy_rain").sum())
    candidates = s.index[s["weather"] != "heavy_rain"]          # includes NaN weather
    rng = np.random.default_rng(seed)
    pick = rng.choice(candidates, size=target - current, replace=False)
    s.loc[pick, "weather"] = "heavy_rain"
    return s, target - current
