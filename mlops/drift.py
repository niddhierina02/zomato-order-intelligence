"""Drift checks: two-sample KS test and Population Stability Index per feature."""
import numpy as np
import pandas as pd
from scipy import stats

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
NOT_MODEL_FEATURE = {"prep_time_min"}          # excluded in the leakage register (not known at order time)
EPS = 1e-4


def psi_from_shares(expected, actual):
    e = np.where(np.asarray(expected) == 0, EPS, expected)
    a = np.where(np.asarray(actual) == 0, EPS, actual)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(ref, new, bins=10):
    """PSI with `bins` bins whose edges are reference quantiles; duplicate edges are dropped.
    Returns (psi, number of bins actually used)."""
    ref, new = ref.dropna().to_numpy(float), new.dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                                   # a single bin: PSI is 0 by definition
        return 0.0, 1
    inner = edges[1:-1]
    cut = np.concatenate([[-np.inf], inner, [np.inf]])
    e = np.histogram(ref, cut)[0] / len(ref)
    a = np.histogram(new, cut)[0] / len(new)
    return psi_from_shares(e, a), len(cut) - 1


def weather_shares(s):
    s = s.fillna("missing")
    return np.array([(s == c).mean() for c in WEATHER_CATS])


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(ref, new):
    rows = []
    for c in NUMERIC:
        ks = stats.ks_2samp(ref[c].dropna(), new[c].dropna())
        psi, nb = numeric_psi(ref[c], new[c])
        rows.append({"feature": c + ("  (not a model feature)" if c in NOT_MODEL_FEATURE else ""), "bins used": nb,
                     "KS statistic": ks.statistic, "KS p-value": ks.pvalue, "PSI": psi, "flag": flag(psi)})
    pw = psi_from_shares(weather_shares(ref["weather"]), weather_shares(new["weather"]))
    rows.append({"feature": "weather (4 categories incl. missing)", "bins used": 4, "KS statistic": np.nan, "KS p-value": np.nan,
                 "PSI": pw, "flag": flag(pw)})
    return pd.DataFrame(rows)


def make_shifted(test, seed=42):
    """Copy of the test set: distance +4 km, heavy_rain relabelled up to exactly 25% of rows (rounded)."""
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(0.25 * len(s)))
    have = int((s["weather"] == "heavy_rain").sum())
    others = s.index[s["weather"] != "heavy_rain"].to_numpy()          # includes rows with missing weather
    pick = np.random.RandomState(seed).choice(others, target - have, replace=False)
    s.loc[pick, "weather"] = "heavy_rain"
    assert int((s["weather"] == "heavy_rain").sum()) == target
    return s, have, target
