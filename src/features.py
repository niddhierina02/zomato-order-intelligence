"""Feature engineering shared by training and serving.

build_features is the first step of every saved pipeline (wrapped in a
FunctionTransformer with the training-set restaurant counts passed as
kw_args), so the exact same code runs offline and inside the API.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

# distance bands used as a binned feature (fixed domain cut points, no learning)
BAND_EDGES = [0, 2, 5, np.inf]
BAND_LABELS = ["short", "medium", "long"]

NUM_FEATURES = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used",
                "hour_sin", "hour_cos", "peak_hour", "restaurant_freq", "rating",
                "avg_prep_min", "price_tier", "dist_x_rain"]
CAT_FEATURES = ["weather", "payment_mode", "city", "cuisine", "dist_band"]
MODEL_FEATURES = NUM_FEATURES + CAT_FEATURES

# columns of orders.csv that never reach a model (see the leakage register in the reports)
EXCLUDED = ["order_id", "customer_id", "restaurant_id", "order_ts", "prep_time_min",
            "delivery_time_min", "cancelled", "refund_issued", "is_value_outlier"]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(ROOT / "data" / "restaurants.csv")


def build_features(df, freq_counts):
    """Raw order columns -> engineered frame. `freq_counts` is {restaurant_id: n_train_orders}."""
    df = df.reset_index(drop=True).copy()
    ts = pd.to_datetime(df["order_ts"])
    df = df.merge(_restaurants(), on="restaurant_id", how="left")
    df["hour"] = ts.dt.hour.to_numpy()
    df["peak_hour"] = ((df["hour"] >= 19) & (df["hour"] <= 21)).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["restaurant_freq"] = df["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    df["is_rain"] = df["weather"].isin(["rain", "heavy_rain"]).astype(int)
    df["dist_x_rain"] = df["distance_km"] * df["is_rain"]
    band = pd.cut(df["distance_km"], bins=BAND_EDGES, labels=BAND_LABELS, right=True)
    df["dist_band"] = band.astype(object)          # NaN stays NaN; the pipeline imputes it
    return df


def make_preprocessor(linear=True):
    # drop="first" for the linear family keeps the design matrix full rank
    ohe = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", ohe)])
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])


def make_pipeline(model, freq_counts, linear=True):
    feat = FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
    return Pipeline([("features", feat), ("prep", make_preprocessor(linear)), ("model", model)])


def freq_counts_from(train):
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}


def eta_validation_split(train):
    """The single ETA validation split (80/20, seed 42) reused everywhere."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
