"""Part B, Stage 2: cancellation-risk classifier for a rare event.
Run: PYTHONPATH=. python scripts/partB_cancel.py"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.cleaning import read_split
from src.features import build_features, freq_counts_from, make_pipeline, make_preprocessor
from src.utils import md_table, seed_all, sha256_file

seed_all()
COST_FN, COST_FP = 120, 15
train, test = read_split("data/train.csv"), read_split("data/test.csv")
y_tr, y_te = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
fc = freq_counts_from(train)
skf = StratifiedKFold(5, shuffle=True, random_state=42)

def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000

def pipe(model, linear=True):
    return make_pipeline(model, fc, linear)

# ---- task 9: imbalance ----
pos_rate_tr, pos_rate_te = y_tr.mean(), y_te.mean()
dummy = DummyClassifier(strategy="most_frequent").fit(train, y_tr)
dummy_acc = dummy.score(test, y_te)
print(f"train positives {y_tr.sum()}/{len(y_tr)}, test positives {y_te.sum()}/{len(y_te)}, dummy acc {dummy_acc:.4f}")

# ---- task 10: leakage demonstration ----
prep_l = make_preprocessor(True)
Ftr, Fte = build_features(train, fc), build_features(test, fc)
Xtr_l, Xte_l = prep_l.fit_transform(Ftr), prep_l.transform(Fte)
leak_cols = ["refund_issued", "delivery_time_min"]
lm_mu, lm_sd = train["delivery_time_min"].mean(), train["delivery_time_min"].std()
def add_leak(X, d):
    return np.column_stack([X, d["refund_issued"].to_numpy(), (d["delivery_time_min"].to_numpy() - lm_mu) / lm_sd])
leaky = LogisticRegression(max_iter=2000).fit(add_leak(Xtr_l, train), y_tr)
leak_auc = roc_auc_score(y_te, leaky.predict_proba(add_leak(Xte_l, test))[:, 1])
clean_lr = LogisticRegression(max_iter=2000).fit(Xtr_l, y_tr)
clean_auc = roc_auc_score(y_te, clean_lr.predict_proba(Xte_l)[:, 1])
print(f"leaky AUC {leak_auc:.4f} vs leak-free AUC {clean_auc:.4f}")

# ---- task 11: logistic regression ----
def metrics_row(name, y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(model=name, TN=tn, FP=fp, FN=fn, TP=tp, precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred, zero_division=0))
lr_def = pipe(LogisticRegression(max_iter=2000)).fit(train, y_tr)
p_def = lr_def.predict_proba(test)[:, 1]
pred_def = (p_def >= 0.5).astype(int)
lr_w = pipe(LogisticRegression(max_iter=2000, class_weight="balanced")).fit(train, y_tr)
p_w = lr_w.predict_proba(test)[:, 1]
pred_w = (p_w >= 0.5).astype(int)
lr_tbl = pd.DataFrame([metrics_row("LR default", y_te, pred_def), metrics_row("LR class_weight=balanced", y_te, pred_w)])
five_idx = np.argsort(-p_def)[[0, 1, 2, 1196, 2391]]
five = pd.DataFrame({"test row": five_idx, "actual": y_te[five_idx], "class prediction": pred_def[five_idx], "predicted probability": p_def[five_idx]})
tn, fp, fn, tp = confusion_matrix(y_te, pred_def, labels=[0, 1]).ravel()
hp, hr = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn)
hf = 2 * hp * hr / (hp + hr) if hp + hr else 0.0
assert abs(hp - precision_score(y_te, pred_def, zero_division=0)) < 1e-12
assert abs(hr - recall_score(y_te, pred_def)) < 1e-12
assert abs(hf - f1_score(y_te, pred_def, zero_division=0)) < 1e-12
print(f"hand-computed precision {hp:.4f} recall {hr:.4f} F1 {hf:.4f} == library values (assert passed)")

# ---- task 12: five approaches in stratified CV ----
neg_pos = (y_tr == 0).sum() / (y_tr == 1).sum()
smote_pipe = ImbPipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": fc})),
                          ("prep", make_preprocessor(True)),
                          ("smote", SMOTE(random_state=42)),
                          ("model", LogisticRegression(max_iter=2000))])
approaches = {
    "(a) LR default": pipe(LogisticRegression(max_iter=2000)),
    "(b) LR class weights": pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
    "(c) LR + SMOTE (inside folds)": smote_pipe,
    "(d) Random forest, class weights": pipe(RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=2, random_state=42), linear=False),
    "(e) XGBoost, scale_pos_weight": pipe(XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                                         scale_pos_weight=neg_pos, n_jobs=2, random_state=42), linear=False),
}
scoring = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cmp_rows = []
for name, p in approaches.items():
    r = cross_validate(p, train, y_tr, cv=skf, scoring=scoring, n_jobs=1)
    cmp_rows.append(dict(approach=name, precision=r["test_precision"].mean(), recall=r["test_recall"].mean(), f1=r["test_f1"].mean(),
                         pr_auc=r["test_pr_auc"].mean(), pr_auc_fold_sd=r["test_pr_auc"].std(), roc_auc=r["test_roc_auc"].mean()))
    print(name, {k: round(v, 4) for k, v in cmp_rows[-1].items() if k != "approach"})
cmp = pd.DataFrame(cmp_rows)
best_i = int(cmp.pr_auc.idxmax())
best_name = cmp.approach[best_i]
srt = cmp.sort_values("pr_auc", ascending=False)
gap = srt.pr_auc.iloc[0] - srt.pr_auc.iloc[1]
near_tie = gap < srt.pr_auc_fold_sd.iloc[0]
print("best by CV PR-AUC:", best_name, "| near tie:", near_tie)

# ---- task 13: decision tree ----
tree_pipe = pipe(DecisionTreeClassifier(criterion="gini", random_state=42), linear=False).fit(train, y_tr)
def pr_auc(p, d, y): return average_precision_score(y, p.predict_proba(d)[:, 1])
full_tr, full_te = pr_auc(tree_pipe, train, y_tr), pr_auc(tree_pipe, test, y_te)
full_depth, full_leaves = tree_pipe["model"].get_depth(), tree_pipe["model"].get_n_leaves()
best_prune, best_cvv = None, -1
for md in [3, 4, 5]:
    for msl in [20, 50, 100]:
        s = cross_validate(pipe(DecisionTreeClassifier(max_depth=md, min_samples_leaf=msl, random_state=42), linear=False),
                           train, y_tr, cv=skf, scoring="average_precision")["test_score"].mean()
        if s > best_cvv: best_prune, best_cvv = (md, msl), s
pr_tree = pipe(DecisionTreeClassifier(max_depth=best_prune[0], min_samples_leaf=best_prune[1], random_state=42), linear=False).fit(train, y_tr)
pr_tr, pr_te = pr_auc(pr_tree, train, y_tr), pr_auc(pr_tree, test, y_te)
p1 = y_tr.mean()
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = tree_pipe["model"].tree_.impurity[0]
assert abs(gini_hand - gini_lib) < 1e-9
print(f"root Gini by hand {gini_hand:.10f} == library {gini_lib:.10f}")
tnames = [n.replace("num__", "").replace("cat__", "") for n in pr_tree["prep"].get_feature_names_out()]
rules = export_text(pr_tree["model"], feature_names=tnames, max_depth=4)

# ---- task 14: threshold by cost on out-of-fold probabilities ----
best_pipe = approaches[best_name]
oof = cross_val_predict(clone(best_pipe), train, y_tr, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
ths = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = pd.DataFrame([{"threshold": t, "cost_per_1000": cost_per_1000(y_tr, (oof >= t).astype(int)),
                       "flagged_per_1000": (oof >= t).mean() * 1000,
                       "recall": recall_score(y_tr, (oof >= t).astype(int)),
                       "precision": precision_score(y_tr, (oof >= t).astype(int), zero_division=0)} for t in ths])
thr = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
os.makedirs("experiments", exist_ok=True)
sweep.to_csv("experiments/cancel_threshold_sweep.csv", index=False)
final = clone(best_pipe).fit(train, y_tr)
p_te = final.predict_proba(test)[:, 1]
res = []
for label, t in [(f"chosen threshold {thr:.2f}", thr), ("default 0.5", 0.5)]:
    pr = (p_te >= t).astype(int)
    row = metrics_row(label, y_te, pr)
    row["cost_per_1000"] = cost_per_1000(y_te, pr)
    res.append(row)
test_tbl = pd.DataFrame(res)
cost_never = cost_per_1000(y_te, np.zeros_like(y_te))
print(test_tbl.to_string(index=False), "\ncost if nothing is flagged:", round(cost_never, 1))
test_pr_auc = average_precision_score(y_te, p_te)
test_roc = roc_auc_score(y_te, p_te)
json.dump({"threshold": thr, "selected_on": "5-fold stratified out-of-fold probabilities, training set only",
           "model": best_name, "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP,
           "oof_cost_per_1000": float(sweep.cost_per_1000.min())}, open("models/cancel_threshold.json", "w"), indent=1)
pd.DataFrame({"order_id": test.order_id, "city": test.city, "cancelled": y_te, "prob": p_te}).to_csv("experiments/cancel_test_probs.csv", index=False)

# ---- task 15: SHAP on the tree model ----
xgb_pipe = approaches["(e) XGBoost, scale_pos_weight"]
xgb_fit = final if best_name.startswith("(e)") else clone(xgb_pipe).fit(train, y_tr)
Xt = xgb_fit[:-1].transform(test)
names = [n.replace("num__", "").replace("cat__", "") for n in xgb_fit["prep"].get_feature_names_out()]
booster = xgb_fit["model"]
expl = shap.TreeExplainer(booster)
sv = expl.shap_values(Xt)
base = float(np.ravel(expl.expected_value)[0])
margin = booster.predict(Xt, output_margin=True)
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
glob = pd.DataFrame({"rank": range(1, 6), "feature": mean_abs.index[:5], "mean |SHAP| (log-odds)": mean_abs.values[:5]})
px = 1 / (1 + np.exp(-margin))
order_idx = {"highest predicted risk": int(np.argmax(px)),
             "near the median": int(np.argsort(px)[len(px) // 2]),
             "lowest predicted risk": int(np.argmin(px))}
nice = {"distance_km": "a long delivery distance", "rider_load": "a busy rider", "order_value_inr": "a large basket value",
        "weather_heavy_rain": "heavy rain", "payment_mode_cod": "cash on delivery", "promo_used": "a promo code"}
shap_rows, sentences = [], []
for lab, i in order_idx.items():
    tot = base + sv[i].sum()
    assert abs(tot - margin[i]) < 1e-4, (lab, tot, margin[i])
    top = np.argsort(-np.abs(sv[i]))[:3]
    contrib = "; ".join(f"{names[j]} ({sv[i][j]:+.3f})" for j in top)
    shap_rows.append([lab, int(i), f"{base:.4f}", contrib, f"{tot:.4f}", f"{margin[i]:.4f}", f"{px[i]:.3f}"])
    up = [names[j] for j in top if sv[i][j] > 0]
    down = [names[j] for j in top if sv[i][j] < 0]
    s = f"Order {lab}: model risk {px[i]*100:.1f}% (raw boosted score, not calibrated). "
    if up: s += "Pushing the risk up: " + ", ".join(nice.get(u, u) for u in up) + ". "
    if down: s += "Pulling it down: " + ", ".join(nice.get(d, d) for d in down) + ". "
    sentences.append(s.strip())
shap_tbl = pd.DataFrame(shap_rows, columns=["order", "test row", "base value", "top-3 contributions", "base + sum(SHAP)", "model margin", "probability"])
print("SHAP additivity assert passed for 3 orders; top feature:", mean_abs.index[0])

# ---- artefact ----
joblib.dump(final, "models/cancel_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/cancel_pipeline.joblib") / 1e6
assert size_mb < 25
back = joblib.load("models/cancel_pipeline.joblib")
assert np.allclose(back.predict_proba(test.head(5)), final.predict_proba(test.head(5)))
mhash = sha256_file("models/cancel_pipeline.joblib")
json.dump({"best": best_name, "threshold": thr, "test_pr_auc": test_pr_auc, "test_roc_auc": test_roc, "pos_rate_test": float(pos_rate_te),
           "pos_rate_train": float(pos_rate_tr), "test_table": test_tbl.to_dict("records"), "sha256": mhash},
          open("reports/_cancel_metrics.json", "w"), indent=1, default=float)

# ---- report ----
leak = pd.DataFrame([
 ["refund_issued", "recorded after the order outcome; it equals 1 for every cancelled order, so it spells out the label"],
 ["delivery_time_min", "the realised delivery time exists only after the order was delivered (or abandoned); it is a Stage 1 target, not an order-time input"],
 ["cancelled", "the target"],
 ["prep_time_min", "same decision as Stage 1: the measured kitchen time of this order is not known at order time (restaurant avg_prep_min is used instead)"],
 ["rider_load", "kept, as in Stage 1: known once the rider is matched, which happens at order time; revisit if matching happens later"],
 ["order_id, customer_id, restaurant_id, order_ts, is_value_outlier", "identifiers or replaced by engineered features, as in the Stage 1 register"],
], columns=["column", "decision and reason"])
R = ["# Part B, Stage 2: cancellation-risk classifier\n"]
R.append("## 1. Framing and imbalance\n")
R.append(f"Positive class = `cancelled == 1`. Training: {int(y_tr.sum())} positives out of {len(y_tr):,} ({pos_rate_tr:.4f}). "
         f"Test: {int(y_te.sum())} out of {len(y_te):,} ({pos_rate_te:.4f}).\n")
R.append(f"- A dummy that always says 'not cancelled' has **accuracy {dummy_acc:.4f}** on the test set.\n"
         f"- A no-skill classifier has a precision-recall AUC equal to the positive rate, **{pos_rate_te:.4f}**.\n")
R.append("Accuracy rewards the model for ignoring the minority class, and ROC-AUC is dominated by the huge pool of true negatives, "
         "so both look good even when few cancellations are caught. Precision-recall AUC only looks at the positives and at how clean the flagged set is, "
         "which is the thing operations will pay for.\n")
R.append("## 2. Leakage audit\n")
R.append(f"A plain logistic regression given `refund_issued` and `delivery_time_min` on top of the normal features reaches a test ROC-AUC of **{leak_auc:.4f}** "
         f"(reporting only), against {clean_auc:.4f} without them. The jump is the label leaking back in. Both columns are written after the outcome, "
         "so they cannot exist when the order is placed. They are removed for everything below.\n")
R.append(md_table(leak))
R.append("\n## 3. Logistic regression at the default threshold\n")
R.append(md_table(lr_tbl))
R.append("\nClass predictions versus probabilities for five test orders (the three riskiest, one in the middle, one at the bottom):\n")
R.append(md_table(five))
R.append("\nThe probabilities are well below 0.5 for almost every order, which is why the default-threshold model flags so few. "
         f"Precision, recall and F1 from the confusion-matrix cells by hand ({hp:.4f}, {hr:.4f}, {hf:.4f}) equal the library values; the assertions pass. "
         "Class weights push many more orders over 0.5: recall rises and precision falls.\n")
R.append("## 4. Five approaches in stratified 5-fold CV\n")
R.append("Same folds for every approach (`StratifiedKFold(5, shuffle=True, random_state=42)`). SMOTE sits inside an `imblearn.pipeline.Pipeline` "
         "after the preprocessing, so it is applied to each training fold only and never to the validation fold or the test set. "
         "(SMOTE interpolates the one-hot columns too, so synthetic rows can have fractional dummies; I kept plain SMOTE for simplicity.)\n")
R.append(md_table(cmp))
R.append(f"\nBest by mean CV precision-recall AUC: **{best_name}** ({cmp.pr_auc.max():.4f}). "
         + (f"The gap to the runner-up ({srt.approach.iloc[1]}, {srt.pr_auc.iloc[1]:.4f}) is {gap:.4f}, smaller than one fold standard deviation "
            f"({srt.pr_auc_fold_sd.iloc[0]:.4f}), so this is a near-tie; I still follow the stated criterion." if near_tie else
            f"The gap to the runner-up ({srt.approach.iloc[1]}) is {gap:.4f}, larger than one fold standard deviation.") + "\n")
R.append("## 5. Decision tree and pruning\n")
R.append(md_table(pd.DataFrame([["unpruned (depth %d, %d leaves)" % (full_depth, full_leaves), full_tr, full_te, full_tr - full_te],
                                [f"pruned (max_depth={best_prune[0]}, min_samples_leaf={best_prune[1]}; CV PR-AUC {best_cvv:.4f})", pr_tr, pr_te, pr_tr - pr_te]],
                               columns=["tree", "train PR-AUC", "test PR-AUC", "gap"])))
R.append(f"\nPruning shrinks the train-test gap from {full_tr - full_te:.3f} to {pr_tr - pr_te:.3f}. Root Gini by hand = 1 - (p^2 + (1-p)^2) = {gini_hand:.10f}; "
         f"the library gives {gini_lib:.10f}; the assertion (tolerance 1e-9) passes.\n")
R.append("Rules of the pruned tree:\n\n```\n" + rules + "```\n")
R.append("## 6. Threshold chosen by business cost\n")
R.append(f"A missed cancellation costs INR {COST_FN} and an unnecessary confirmation call INR {COST_FP}. Using the out-of-fold probabilities of {best_name} on the training set, "
         "I swept thresholds from 0.05 to 0.95 in steps of 0.01 (full table in `experiments/cancel_threshold_sweep.csv`).\n")
R.append(md_table(sweep.iloc[::10].round(4)))
R.append(f"\nCheapest threshold: **{thr:.2f}** (out-of-fold cost INR {sweep.cost_per_1000.min():.0f} per 1,000 orders), saved to `models/cancel_threshold.json`. "
         f"Applied once to the test set (cost in INR per 1,000 orders; flagging nothing would cost INR {cost_never:.0f}):\n")
R.append(md_table(test_tbl))
R.append(f"\nTest PR-AUC of the final model: {test_pr_auc:.4f} (no-skill {pos_rate_te:.4f}); ROC-AUC {test_roc:.4f}.\n")
R.append("## 7. SHAP explanations (XGBoost)\n")
R.append("Global importance, mean absolute SHAP value over the test set:\n")
R.append(md_table(glob))
R.append(f"\nBase value {base:.4f} (log-odds). Local explanations; for each order base value + sum of SHAP values equals the raw margin to within 1e-4 (asserted):\n")
R.append(md_table(shap_tbl))
R.append("\n" + "\n\n".join(sentences) + "\n")
R.append("## 8. Artefacts\n")
R.append(f"`models/cancel_pipeline.joblib` ({size_mb:.2f} MB, SHA-256 `{mhash}`, `build_features` is its first step) and `models/cancel_threshold.json`.\n")
open("reports/partB_cancel_risk.md", "w").write("\n".join(R) + "\n")
print("report written")
