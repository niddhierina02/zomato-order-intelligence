"""Cleaning, splitting, outlier flagging and imputation for the raw orders file.

Everything that learns a statistic (fences, medians, modes) takes the training
frame as its only source. The test frame is only ever transformed.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
MISS_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUM_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]
SEED = 42


def load_raw(path="data/orders.csv"):
    # keep "NA" as text so that step 2 has something to convert
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _missing(df):
    return int(df[MISS_COLS].isna().sum().sum())


def _parse_ts(s):
    s = s.astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2} ")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[iso] = pd.to_datetime(s[iso], format="%Y-%m-%d %H:%M")
    out[~iso] = pd.to_datetime(s[~iso], format="%d/%m/%Y %H:%M")
    return out


def clean_orders(df, log=None):
    """Four cleaning steps in the required order. If `log` is a list, one dict
    per step is appended (step, rows, missing)."""
    df = df.copy()
    log = log if log is not None else []
    log.append({"step": "0 raw file", "rows": len(df), "missing": _missing(df)})

    # step 1: exact duplicates
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append({"step": "1 drop exact duplicates", "rows": len(df), "missing": _missing(df)})

    # step 2: strings
    df["city"] = df["city"].astype(str).str.strip().str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].astype(str).str.strip()
    df["weather"] = df["weather"].replace({"NA": np.nan, "nan": np.nan, "": np.nan})
    log.append({"step": "2 standardise strings", "rows": len(df), "missing": _missing(df)})

    # step 3: types
    df["order_value_inr"] = (df["order_value_inr"].astype(str)
                             .str.replace("INR", "", regex=False)
                             .str.replace(",", "", regex=False).str.strip().astype(float))
    df["order_ts"] = _parse_ts(df["order_ts"])
    log.append({"step": "3 fix types", "rows": len(df), "missing": _missing(df)})

    # step 4: impossible values (extreme baskets deliberately stay)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    log.append({"step": "4 drop impossible rows", "rows": len(df), "missing": _missing(df)})
    return df


def check_cleaned(df):
    assert not df.duplicated().sum(), "duplicate rows survived"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities {df['city'].unique()}"
    assert (df["items"] >= 1).all(), "items < 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamp"
    assert df["order_ts"].min() >= pd.Timestamp("2026-01-01 00:00"), "ts too early"
    assert df["order_ts"].max() <= pd.Timestamp("2026-04-30 23:59"), "ts too late"
    assert pd.api.types.is_float_dtype(df["order_value_inr"]), "order value not numeric"
    return True


def split_orders(df):
    return train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["cancelled"])


def flag_outliers(train, test):
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test, {"q1": q1, "q3": q3, "lo": lo, "hi": hi}


def impute_train_test(train, test):
    med = {c: train[c].median() for c in NUM_IMPUTE}
    mode = train["weather"].mode().iloc[0]
    out = []
    for d in (train, test):
        d = d.copy()
        for c in NUM_IMPUTE:
            d[c] = d[c].fillna(med[c])
        d["weather"] = d["weather"].fillna(mode)
        assert d[MISS_COLS].isna().sum().sum() == 0
        out.append(d)
    return out[0], out[1], {"medians": med, "weather_mode": mode}


def read_split(path):
    """Read a saved split file with timestamps parsed."""
    return pd.read_csv(path, parse_dates=["order_ts"])
