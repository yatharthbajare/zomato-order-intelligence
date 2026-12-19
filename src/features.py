"""Feature engineering shared by training and serving (Part B, reused by Part E).

`build_features(df, freq_counts)` is the first step of every saved pipeline, wrapped as
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, so the
training-set restaurant frequency counts travel inside the pickled pipeline.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RESTAURANTS_PATH = "data/restaurants.csv"
DISTANCE_BAND_EDGES = [0.0, 3.0, 7.0, np.inf]          # short < 3 km, medium 3-7 km, long >= 7 km
DISTANCE_BAND_LABELS = ["short", "medium", "long"]

# Raw request / order columns the pipelines read (prep_time_min is deliberately absent: see leakage register)
RAW_INPUT_COLS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                  "rider_load", "weather", "payment_mode", "promo_used"]

NUMERIC_FEATURES = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used",
                    "rest_rating", "avg_prep_min", "price_tier", "hour_sin", "hour_cos", "is_peak",
                    "restaurant_freq", "distance_x_rain"]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@lru_cache(maxsize=1)
def _restaurants() -> pd.DataFrame:
    r = pd.read_csv(RESTAURANTS_PATH)
    return r.rename(columns={"rating": "rest_rating"})[["restaurant_id", "cuisine", "rest_rating",
                                                         "avg_prep_min", "price_tier"]]


def compute_freq_counts(train: pd.DataFrame) -> dict:
    """{restaurant_id: number of training orders}; uses no target, computed once on the training set."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Return the model feature frame (same code path for training and serving).

    (a) join restaurants.csv; (b) hour + peak flag (19-21 inclusive) from order_ts;
    (c) cyclical sine/cosine of hour; (d) restaurant frequency from training counts (absent id -> 0);
    (e) interaction distance x rain-indicator and a binned distance feature.
    """
    out = df[RAW_INPUT_COLS].copy().reset_index(drop=True)
    out["restaurant_id"] = out["restaurant_id"].astype(int)
    out = out.merge(_restaurants(), on="restaurant_id", how="left")
    ts = pd.to_datetime(out["order_ts"], format="ISO8601")
    hour = ts.dt.hour.astype(float)
    out["is_peak"] = ((hour >= 19) & (hour <= 21)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["restaurant_freq"] = out["restaurant_id"].map(lambda r: freq_counts.get(int(r), 0)).astype(float)
    rain = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    rain[out["weather"].isna()] = np.nan                                  # unknown weather -> unknown interaction
    out["distance_x_rain"] = out["distance_km"].astype(float) * rain
    band = pd.cut(out["distance_km"].astype(float), bins=DISTANCE_BAND_EDGES, labels=DISTANCE_BAND_LABELS, right=False)
    out["distance_band"] = band.astype(object).where(band.notna(), "missing")
    for c in ["items", "order_value_inr", "distance_km", "rider_load", "promo_used", "price_tier"]:
        out[c] = out[c].astype(float)
    for c in ["city", "weather", "payment_mode", "cuisine", "distance_band"]:
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out[MODEL_FEATURES]


def make_preprocessor(linear: bool) -> ColumnTransformer:
    """Imputation + scaling (numeric) and one-hot (categorical), unknown categories ignored.

    linear=True drops the first dummy of every variable (full-rank design next to an intercept).
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    onehot = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", onehot)])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)],
                             verbose_feature_names_out=False)


def make_pipeline(model, freq_counts: dict, linear: bool, sampler=None):
    """build_features -> preprocessing -> (optional sampler) -> model."""
    steps = [("build_features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
             ("preprocess", make_preprocessor(linear))]
    if sampler is not None:
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline(steps + [("sampler", sampler), ("model", model)])
    return Pipeline(steps + [("model", model)])


def load_split():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    return train, test


def eta_validation_split(train: pd.DataFrame):
    """The single ETA validation split used for every val_rmse, the RF comparison and XGBoost early stopping."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
