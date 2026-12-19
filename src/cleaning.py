"""Cleaning, outlier flagging and imputation for the raw orders table (Part A).

Every statistic used to transform data (outlier fences, medians, mode) is learned
from the training set only and then applied to both training and test sets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_PATH = "data/orders.csv"
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER = ["clear", "rain", "heavy_rain"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the raw file keeping the text 'NA' as text (only empty cells become NaN)."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df: pd.DataFrame) -> int:
    """Total missing cells across the four columns that carry missing values."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _parse_value(v) -> float:
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).replace("INR", "").replace(",", "").strip()
    return float(s)


def _parse_ts(s: pd.Series) -> pd.Series:
    """Parse the two timestamp formats, each with its own explicit format string."""
    s = s.astype(str).str.strip()
    year_first = s.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    day_first = s.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[year_first] = pd.to_datetime(s[year_first], format="%Y-%m-%d %H:%M")
    out[day_first] = pd.to_datetime(s[day_first], format="%d/%m/%Y %H:%M")
    return out


def clean_orders(df: pd.DataFrame, log: list | None = None) -> pd.DataFrame:
    """Apply the four cleaning steps in order.

    If ``log`` is a list, one dict per stage (raw + 4 steps) is appended with the row
    count and the missing-cell count, so the caller can write the audit table.
    """
    def record(stage, frame):
        if log is not None:
            log.append({"stage": stage, "rows": len(frame), "missing_cells": missing_cells(frame)})

    df = df.copy()
    record("raw", df)

    # cleaning step 1: exact duplicate rows
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    record("step 1: remove exact duplicates", df)

    # cleaning step 2: standardise strings
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    record("step 2: standardise strings (city, weather 'NA')", df)

    # cleaning step 3: correct types
    df["order_value_inr"] = df["order_value_inr"].map(_parse_value).astype(float)
    df["order_ts"] = _parse_ts(df["order_ts"])
    record("step 3: correct types (order_value_inr, order_ts)", df)

    # cleaning step 4: impossible values (NaN distance is kept; only negative removed)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    record("step 4: remove impossible values", df)
    return df


def assert_clean(df: pd.DataFrame) -> None:
    """Loud post-cleaning checks (plain assert statements)."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "timestamp outside window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    assert set(df["weather"].dropna().unique()) <= set(WEATHER), "unexpected weather value"


def iqr_fences(series: pd.Series) -> tuple[float, float]:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Add is_value_outlier using IQR fences computed on the training set only.

    Flagged rows are kept (neither removed nor capped). Returns (train, test, fences).
    """
    lo, hi = iqr_fences(train["order_value_inr"])
    out = []
    for frame in (train, test):
        f = frame.copy()
        f["is_value_outlier"] = ((f["order_value_inr"] < lo) | (f["order_value_inr"] > hi)).astype(int)
        out.append(f)
    return out[0], out[1], (lo, hi)


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Median (numeric) and mode (weather) learned on train, applied to both."""
    values = {c: float(train[c].median()) for c in NUMERIC_IMPUTE_COLS}
    values["weather"] = train["weather"].mode().iloc[0]
    tr, te = train.copy(), test.copy()
    for c, v in values.items():
        tr[c] = tr[c].fillna(v)
        te[c] = te[c].fillna(v)
    assert tr.isna().sum().sum() == 0 and te.isna().sum().sum() == 0, "missing values after imputation"
    return tr, te, values
