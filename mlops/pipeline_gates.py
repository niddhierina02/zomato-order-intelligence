"""Release gates. Each gate returns (passed, reasons). The script exits non-zero if any gate fails.
Run: PYTHONPATH=. python mlops/pipeline_gates.py [--train-path data/train.csv]"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.cleaning import read_split
from src.features import MODEL_FEATURES, build_features, freq_counts_from

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_TRANSFORMED_COLUMNS = 29      # width of the fitted preprocessing output (printed by scripts/partB_eta.py)
MIN_MINORITY_SHARE = 0.05              # configurable: a naturally rare event can justify a lower value


def data_quality_gate(train_path=ROOT / "data" / "train.csv", min_minority=MIN_MINORITY_SHARE):
    reasons = []
    train = read_split(train_path)
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    X = eta[:-1].transform(train)
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    if np.isnan(X).any():
        reasons.append(f"{int(np.isnan(X).sum())} missing values remain after the pipeline's imputation")
    if X.shape[1] != EXPECTED_TRANSFORMED_COLUMNS:
        reasons.append(f"expected {EXPECTED_TRANSFORMED_COLUMNS} transformed features, got {X.shape[1]}")
    if not set(train["cancelled"].unique()) <= {0, 1} or train["cancelled"].nunique() != 2:
        reasons.append("target `cancelled` is not binary 0/1")
    F = build_features(train, freq_counts_from(train))[MODEL_FEATURES]
    const = [c for c in MODEL_FEATURES if F[c].nunique(dropna=True) <= 1]
    if const:
        reasons.append(f"constant feature(s): {const}")
    share = float(train["cancelled"].mean())
    share = min(share, 1 - share)
    if share < min_minority:
        reasons.append(f"minority-class share {share:.3f} is below {min_minority}")
    return not reasons, reasons


def model_gate():
    reasons = []
    train, test = read_split(ROOT / "data" / "train.csv"), read_split(ROOT / "data" / "test.csv")
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    base = np.sqrt(mean_squared_error(test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean())))
    rmse = np.sqrt(mean_squared_error(test.delivery_time_min, eta.predict(test)))
    if rmse > 0.7 * base:
        reasons.append(f"ETA test RMSE {rmse:.2f} is not 30% below the baseline {base:.2f}")
    p = cancel.predict_proba(test)[:, 1]
    if np.isnan(p).any():
        reasons.append("cancel-risk probabilities contain NaN")
    else:
        pr, rate = average_precision_score(test.cancelled, p), test.cancelled.mean()
        if pr < 2 * rate:
            reasons.append(f"cancel PR-AUC {pr:.3f} is below twice the positive rate {rate:.3f}")
    return not reasons, reasons, {"eta_rmse": rmse, "baseline_rmse": base}


def output_gate():
    reasons = []
    test = read_split(ROOT / "data" / "test.csv")
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    thr = json.load(open(ROOT / "models" / "cancel_threshold.json"))["threshold"]
    labels = (cancel.predict_proba(test)[:, 1] >= thr).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel-risk labels outside {0, 1}")
    if not (eta.predict(test) > 0).all():
        reasons.append("some ETA predictions are not positive")
    return not reasons, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-path", default=str(ROOT / "data" / "train.csv"))
    args = ap.parse_args()
    results = {}
    results["data-quality gate"] = data_quality_gate(args.train_path)
    ok, r, extra = model_gate()
    results["model gate"] = (ok, r)
    results["output gate"] = output_gate()
    failed = False
    for name, (ok, reasons) in results.items():
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
        for r in reasons:
            print(f"   - {r}")
        failed |= not ok
    print("overall:", "FAIL" if failed else "PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
