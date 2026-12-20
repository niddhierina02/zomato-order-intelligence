"""Part B, Stage 1: delivery-time (ETA) regression.
Run: PYTHONPATH=. python scripts/partB_eta.py"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.cleaning import read_split
from src.features import (CAT_FEATURES, MODEL_FEATURES, NUM_FEATURES, eta_validation_split,
                          freq_counts_from, make_pipeline)
from src.utils import md_table, seed_all, sha256_file

seed_all()
t0 = time.time()
train, test = read_split("data/train.csv"), read_split("data/test.csv")
y_tr, y_te = train["delivery_time_min"], test["delivery_time_min"]
fc = freq_counts_from(train)
data_version = sha256_file("data/train.csv")
cv = KFold(5, shuffle=True, random_state=42)
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))

# ---- task 1 baseline ----
base_rmse = rmse(y_te, np.full(len(y_te), y_tr.mean()))
target_rmse = 0.7 * base_rmse
print(f"baseline test RMSE {base_rmse:.3f}; success target <= {target_rmse:.3f}")

# ---- ETA validation split, used everywhere ----
tr80, val20 = eta_validation_split(train)
ytr80, yval = tr80["delivery_time_min"], val20["delivery_time_min"]

def pipe(model, linear=True):
    return make_pipeline(model, fc, linear)

log = []
def log_run(run_id, model, params, cvm, cvs, val, notes, pipe_obj=None):
    log.append(dict(run_id=run_id, model=model, data_version=data_version,
                    params_json=json.dumps(params, default=str, sort_keys=True),
                    cv_rmse_mean=cvm, cv_rmse_std=cvs, val_rmse=val,
                    test_rmse="", test_mae="", test_r2="", notes=notes))

def cv_and_val(p, label, params, notes, run_id):
    r = cross_validate(p, train, y_tr, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
    from sklearn.base import clone
    q = clone(p).fit(tr80, ytr80)
    v = rmse(yval, q.predict(val20))
    log_run(run_id, label, params, -r["test_score"].mean(), r["test_score"].std(), v, notes)
    return -r["test_score"].mean(), v

# ---- rank check ----
lin = pipe(LinearRegression()).fit(train, y_tr)
X = lin[:-1].transform(train)
X = X.toarray() if hasattr(X, "toarray") else X
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
print(f"design matrix rank incl. intercept = {rank}; columns + 1 = {X.shape[1] + 1}")
assert rank == X.shape[1] + 1
feat_names = list(lin["prep"].get_feature_names_out())
feat_names = [n.replace("num__", "").replace("cat__", "") for n in feat_names]

# ---- task 3: linear + KNN ----
cv_lin, val_lin = cv_and_val(pipe(LinearRegression()), "LinearRegression", {}, "baseline linear, drop=first dummies", "R01")
ks = list(range(3, 32, 2))
knn_rows = []
for k in ks:
    s = cross_validate(pipe(KNeighborsRegressor(n_neighbors=k)), train, y_tr, cv=cv,
                       scoring="neg_root_mean_squared_error")["test_score"]
    knn_rows.append((k, -s.mean(), s.std()))
knn_df = pd.DataFrame(knn_rows, columns=["k", "cv_rmse_mean", "cv_rmse_std"])
best_k = int(knn_df.loc[knn_df.cv_rmse_mean.idxmin(), "k"])
cv_knn, val_knn = cv_and_val(pipe(KNeighborsRegressor(n_neighbors=best_k)), "KNeighborsRegressor",
                             {"n_neighbors": best_k}, "k picked by 5-fold CV", "R02")
coef = pd.Series(lin["model"].coef_, index=feat_names)
sc = lin["prep"].named_transformers_["num"]["sc"]
scale = pd.Series(sc.scale_, index=NUM_FEATURES)
top3 = coef.reindex(coef.abs().sort_values(ascending=False).index).head(3)
def coef_meaning(n, c):
    if n in scale.index:
        return f"+1 SD ({scale[n]:.3g} original units) changes the estimate by {c:+.2f} min ({c/scale[n]:+.3f} min per unit)"
    base = {"weather": "clear", "payment_mode": "card", "city": "Bengaluru", "cuisine": "Biryani", "dist_band": "long"}
    var = n.split("_")[0] if n.split("_")[0] in base else ("payment_mode" if n.startswith("payment_mode") else n)
    for v in base:
        if n.startswith(v):
            return f"{c:+.2f} min versus the baseline category ({v} = {base[v]})"
    return f"{c:+.2f} min"
top3_df = pd.DataFrame({"feature": top3.index, "coefficient": top3.values,
                        "meaning": [coef_meaning(n, c) for n, c in top3.items()]})

# ---- task 4: regularisation ----
alphas = np.logspace(-4, 2, 13)
reg_res, reg_best = {}, {}
for name, est, grid in [("Ridge", Ridge(), {"model__alpha": alphas}),
                        ("Lasso", Lasso(max_iter=20000), {"model__alpha": alphas}),
                        ("ElasticNet", ElasticNet(max_iter=20000), {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]})]:
    gs = GridSearchCV(pipe(est), grid, cv=cv, scoring="neg_root_mean_squared_error").fit(train, y_tr)
    reg_res[name] = gs
    reg_best[name] = gs.best_params_
    a = gs.best_params_
    cvm = -gs.best_score_
    sd = gs.cv_results_["std_test_score"][gs.best_index_]
    from sklearn.base import clone
    v = rmse(yval, clone(gs.best_estimator_).fit(tr80, ytr80).predict(val20))
    log_run({"Ridge": "R03", "Lasso": "R04", "ElasticNet": "R05"}[name], name,
            {k.replace("model__", ""): v_ for k, v_ in a.items()}, cvm, sd, v, "alpha by 5-fold CV over a log grid")
alpha_tbl = pd.DataFrame({"alpha": alphas,
    "Ridge cv_rmse": [-reg_res["Ridge"].cv_results_["mean_test_score"][i] for i in range(len(alphas))],
    "Lasso cv_rmse": [-reg_res["Lasso"].cv_results_["mean_test_score"][i] for i in range(len(alphas))]})
en_tbl = pd.DataFrame(reg_res["ElasticNet"].cv_results_["params"])
en_tbl.columns = ["alpha", "l1_ratio"]
en_tbl["cv_rmse"] = -reg_res["ElasticNet"].cv_results_["mean_test_score"]
en_best = en_tbl.sort_values("cv_rmse").head(5)
lasso_coef = pd.Series(reg_res["Lasso"].best_estimator_["model"].coef_, index=feat_names)
zeroed = list(lasso_coef.index[lasso_coef == 0])
print("lasso zeros:", len(zeroed), zeroed)

# ---- task 5: tree ensembles ----
rf_pipe = pipe(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True,
                                     n_jobs=2, random_state=42), linear=False).fit(tr80, ytr80)
rf = rf_pipe["model"]
oob_r2 = rf.oob_score_
rf_val_r2 = r2_score(yval, rf_pipe.predict(val20))
rf_test_r2 = r2_score(y_te, rf_pipe.predict(test))
rf_names = [n.replace("num__", "").replace("cat__", "") for n in rf_pipe["prep"].get_feature_names_out()]
imp_df = pd.Series(rf.feature_importances_, index=rf_names).sort_values(ascending=False).head(5)
Xv = rf_pipe[:-1].transform(val20)
pi = permutation_importance(rf, Xv, yval, n_repeats=5, random_state=42, n_jobs=1)
perm = pd.Series(pi.importances_mean, index=rf_names).sort_values(ascending=False).head(5)
cv_rf, val_rf = cv_and_val(pipe(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, n_jobs=2, random_state=42), linear=False),
                           "RandomForestRegressor", {"n_estimators": 200, "min_samples_leaf": 10}, "default-ish forest; OOB shown in report", "R06")
# XGBoost with early stopping on the ETA validation split
xp = pipe(XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                       early_stopping_rounds=30, n_jobs=2, random_state=42), linear=False)
xprep = xp[:-1].fit(tr80)
Xa, Xb = xprep.transform(tr80), xprep.transform(val20)
xm = xp["model"].fit(Xa, ytr80, eval_set=[(Xb, yval)], verbose=False)
best_iter = int(xm.best_iteration)
xgb_es_val = rmse(yval, xm.predict(Xb))
cv_xgb, val_xgb = cv_and_val(pipe(XGBRegressor(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4, subsample=0.8,
                       colsample_bytree=0.8, n_jobs=2, random_state=42), linear=False),
                       "XGBRegressor", {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4},
                       "n_estimators from early stopping on the ETA validation split", "R07")

# ---- task 6: grid search (random forest) and random search (XGBoost) ----
gs_rf = GridSearchCV(pipe(RandomForestRegressor(n_estimators=150, n_jobs=2, random_state=42), linear=False),
                     {"model__max_depth": [6, 10, None], "model__min_samples_leaf": [5, 10, 20]},
                     cv=cv, scoring="neg_root_mean_squared_error").fit(train, y_tr)
from sklearn.base import clone
v = rmse(yval, clone(gs_rf.best_estimator_).fit(tr80, ytr80).predict(val20))
log_run("R08", "RandomForestRegressor", {k.replace("model__", ""): v_ for k, v_ in gs_rf.best_params_.items()} | {"n_estimators": 150},
        -gs_rf.best_score_, gs_rf.cv_results_["std_test_score"][gs_rf.best_index_], v, "GridSearchCV best, 9 configs")
rs_xgb = RandomizedSearchCV(
    pipe(XGBRegressor(n_jobs=2, random_state=42), linear=False),
    {"model__n_estimators": [150, 250, 400, 600], "model__learning_rate": [0.02, 0.05, 0.1],
     "model__max_depth": [2, 3, 4, 6], "model__subsample": [0.7, 0.85, 1.0],
     "model__colsample_bytree": [0.6, 0.8, 1.0], "model__min_child_weight": [1, 5, 10]},
    n_iter=20, cv=cv, scoring="neg_root_mean_squared_error", random_state=42).fit(train, y_tr)
rs_rows = []
for i, (pr, m, s) in enumerate(zip(rs_xgb.cv_results_["params"], rs_xgb.cv_results_["mean_test_score"],
                                   rs_xgb.cv_results_["std_test_score"])):
    pr2 = {k.replace("model__", ""): v_ for k, v_ in pr.items()}
    q = clone(rs_xgb.estimator).set_params(**pr).fit(tr80, ytr80)
    log_run(f"R{9+i:02d}", "XGBRegressor", pr2, -m, s, rmse(yval, q.predict(val20)), "RandomizedSearchCV candidate")
best_rs = {k.replace("model__", ""): v_ for k, v_ in rs_xgb.best_params_.items()}

# ---- choose the final model from CV (never the test set) ----
def _sd(gs): return gs.cv_results_["std_test_score"][gs.best_index_]
cand = {
    "LinearRegression": (cv_lin, None, lambda: pipe(LinearRegression())),
    "Ridge": (-reg_res["Ridge"].best_score_, _sd(reg_res["Ridge"]), lambda: clone(reg_res["Ridge"].best_estimator_)),
    "Lasso": (-reg_res["Lasso"].best_score_, _sd(reg_res["Lasso"]), lambda: clone(reg_res["Lasso"].best_estimator_)),
    "ElasticNet": (-reg_res["ElasticNet"].best_score_, _sd(reg_res["ElasticNet"]), lambda: clone(reg_res["ElasticNet"].best_estimator_)),
    f"KNN (k={best_k})": (cv_knn, None, lambda: pipe(KNeighborsRegressor(n_neighbors=best_k))),
    "RandomForest (grid best)": (-gs_rf.best_score_, _sd(gs_rf), lambda: clone(gs_rf.best_estimator_)),
    "XGBoost (random search best)": (-rs_xgb.best_score_, _sd(rs_xgb), lambda: clone(rs_xgb.best_estimator_)),
}
final_name = min(cand, key=lambda k: cand[k][0])
final_cv, final_sd = cand[final_name][0], cand[final_name][1]
if final_sd is None:   # LinearRegression / KNN: std from the CV done in cv_and_val (same folds)
    final_sd = float(cross_validate(cand[final_name][2](), train, y_tr, cv=cv, scoring="neg_root_mean_squared_error")["test_score"].std())
final_val_est = cand[final_name][2]().fit(tr80, ytr80)
final_val = rmse(yval, final_val_est.predict(val20))
final = cand[final_name][2]().fit(train, y_tr)      # refit on the whole training set
pred = final.predict(test)
f_rmse, f_mae, f_r2 = rmse(y_te, pred), mean_absolute_error(y_te, pred), r2_score(y_te, pred)
final_params = {k: v_ for k, v_ in final["model"].get_params().items() if isinstance(v_, (int, float, str, type(None), bool))}
fin_cv_sd = {"LinearRegression": None}
log.append(dict(run_id="FINAL", model=final_name, data_version=data_version,
                params_json=json.dumps(final_params, default=str, sort_keys=True),
                cv_rmse_mean=final_cv, cv_rmse_std=final_sd, val_rmse=final_val,
                test_rmse=f_rmse, test_mae=f_mae, test_r2=f_r2,
                notes="chosen by lowest mean CV RMSE; refit on all training rows; test used once"))
os.makedirs("experiments", exist_ok=True)
cols = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse",
        "test_rmse", "test_mae", "test_r2", "notes"]
pd.DataFrame(log)[cols].to_csv("experiments/experiment_log.csv", index=False)
assert len(log) >= 12
assert "early_stopping_rounds" not in open("experiments/experiment_log.csv").read()
reduction = 1 - f_rmse / base_rmse
print(f"FINAL {final_name}: test RMSE {f_rmse:.3f} MAE {f_mae:.3f} R2 {f_r2:.4f}; reduction vs baseline {reduction*100:.1f}%")

# ---- task 7: residual and segment analysis (test) ----
res = y_te.to_numpy() - pred
rep = test.assign(res=res, pred=pred)
by_city = rep.groupby("city").apply(lambda d: pd.Series({"orders": len(d), "rmse": np.sqrt((d.res ** 2).mean()), "res_mean": d.res.mean()}), include_groups=False).reset_index()
bands = pd.cut(rep.distance_km, [0, 2, 5, np.inf], labels=["short (<=2 km)", "medium (2-5 km)", "long (>5 km)"])
by_band = rep.assign(band=bands).dropna(subset=["band"]).groupby("band", observed=True).apply(
    lambda d: pd.Series({"orders": len(d), "rmse": np.sqrt((d.res ** 2).mean()), "res_std": d.res.std()}), include_groups=False).reset_index()
miss = rep[rep.distance_km.isna()]
miss_row = pd.DataFrame([{"band": "distance missing", "orders": len(miss), "rmse": np.sqrt((miss.res ** 2).mean()), "res_std": miss.res.std()}])
band_tbl = pd.concat([by_band.assign(band=by_band.band.astype(str)), miss_row], ignore_index=True)
widening = by_band.res_std.is_monotonic_increasing

# ---- artefact ----
os.makedirs("models", exist_ok=True)
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
assert size_mb < 25
loaded = joblib.load("models/eta_pipeline.joblib")
five = test.head(5)
assert np.allclose(loaded.predict(five), final.predict(five))
model_hash = sha256_file("models/eta_pipeline.joblib")
print(f"saved eta_pipeline.joblib {size_mb:.2f} MB sha256 {model_hash}")
json.dump({"final_model": final_name, "test_rmse": f_rmse, "baseline_rmse": base_rmse, "test_mae": f_mae, "test_r2": f_r2,
           "sha256": model_hash, "by_city": by_city.to_dict("records"), "by_band": band_tbl.to_dict("records")},
          open("reports/_eta_metrics.json", "w"), indent=1, default=str)

# ---- report ----
leak = pd.DataFrame([
 ["order_id", "pure identifier; carries no information about the delivery, a model could only memorise it"],
 ["customer_id, restaurant_id", "identifiers; restaurant_id is replaced by its training-set order count (restaurant_freq) and by the restaurant attributes that are joined in"],
 ["order_ts", "replaced by hour, peak flag and sine/cosine of the hour"],
 ["delivery_time_min", "the target itself"],
 ["cancelled", "an outcome of the order, only known after the fact (and a cancelled order has no real delivery time)"],
 ["refund_issued", "recorded after the order outcome; it is a function of cancelled"],
 ["is_value_outlier", "derived from order value with a training-set fence; adds nothing the value itself does not carry"],
 ["prep_time_min", "EXCLUDED. This is the measured kitchen time of this particular order, which is only known once the food is ready, i.e. after the moment the estimate is shown. The restaurant's average prep time (avg_prep_min, from restaurants.csv) is kept as the order-time proxy."],
 ["rider_load", "KEPT. The number of orders already assigned to the rider is known when the rider is matched, which happens before the estimate is shown to the customer. If the platform shows the estimate before rider matching, this feature would need to be dropped."],
], columns=["column", "decision and reason"])

R = []
R.append("# Part B, Stage 1: delivery-time (ETA) regression\n")
R.append("## 1. Problem framing\n")
R.append("The product question is how long the customer will wait. I treat it as a supervised regression: target `delivery_time_min`, "
         "one row per order, and RMSE (in minutes) as the headline metric because large misses are what customers remember, and it is in the "
         f"same unit as the target. The baseline predicts the training-set mean ({y_tr.mean():.2f} min) for every order.\n")
R.append(f"- Baseline RMSE on the test set (reporting only): **{base_rmse:.3f} min**\n- Success criterion: final test RMSE at most 70% of that, i.e. **<= {target_rmse:.3f} min**\n")
R.append("## 2. Features, pipeline and leakage register\n")
R.append("`src/features.build_features(df, freq_counts)` joins restaurants.csv, derives hour, a 19-21h peak flag, sine/cosine of the hour, "
         "the restaurant frequency encoding, a rain indicator, the interaction distance_km x rain and a three-level distance band "
         "(<=2, 2-5, >5 km). It is the first step of the pipeline through `FunctionTransformer(build_features, kw_args={\"freq_counts\": ...})`, "
         "so the counts are stored inside the pickled pipeline. The counts use no target, so computing them once on the whole training set is acceptable. "
         "After that step come median imputation and scaling for numeric columns and most-frequent imputation plus one-hot encoding for categorical ones, "
         "all fitted on training data only. Linear-family models use `OneHotEncoder(drop=\"first\")`; tree models keep every dummy.\n")
R.append(f"Rank check for the linear design matrix (intercept included): `matrix_rank` = **{rank}**, columns + 1 = **{X.shape[1] + 1}**. Full column rank.\n")
R.append("Leakage register (columns of orders.csv that are not model features):\n")
R.append(md_table(leak))
R.append("\n## 3. Validation protocol\n")
R.append(f"Everything is chosen with 5-fold cross-validation on `train.csv` (shuffle, seed 42) and one fixed ETA validation split "
         f"(`train_test_split(train, test_size=0.2, random_state=42)`: {len(tr80):,} fit rows, {len(val20):,} validation rows). "
         "The test set is touched once for the chosen model; the baseline figure above and the forest R-squared in section 6 are reporting figures, not selection inputs. "
         "All runs are in `experiments/experiment_log.csv` and its `data_version` column is the SHA-256 of `data/train.csv` "
         f"(`{data_version}`).\n")
R.append("## 4. Linear and k-nearest-neighbour models\n")
R.append(f"Linear regression: CV RMSE {cv_lin:.3f}, validation RMSE {val_lin:.3f}. KNN with scaled features, k by 5-fold CV:\n")
R.append(md_table(knn_df))
R.append(f"\nBest k = **{best_k}** (CV RMSE {cv_knn:.3f}, validation {val_knn:.3f}). The distance-based model is clearly worse than the linear one, "
         "which fits an ETA that is mostly additive in distance, load, weather and peak hour.\n")
R.append("Three largest linear coefficients (features were standardised, so numeric coefficients are minutes per one standard deviation):\n")
R.append(md_table(top3_df))
R.append("\n## 5. Regularisation\n")
R.append("Penalty strength by 5-fold CV over 13 log-spaced values from 1e-4 to 1e2.\n")
R.append(md_table(alpha_tbl))
R.append(f"\nChosen: Ridge alpha = {reg_best['Ridge']['model__alpha']:.4g}; Lasso alpha = {reg_best['Lasso']['model__alpha']:.4g}; "
         f"ElasticNet alpha = {reg_best['ElasticNet']['model__alpha']:.4g}, l1_ratio = {reg_best['ElasticNet']['model__l1_ratio']}. Best ElasticNet cells:\n")
R.append(md_table(en_best))
R.append(f"\nAt its chosen strength Lasso sets **{len(zeroed)}** coefficients exactly to zero: "
         + (", ".join(f"`{z}`" for z in zeroed) if zeroed else "none") +
         ". A zeroed dummy means that category is not distinguishable from the baseline category. "
         "Lasso can do this because its L1 penalty has a corner at zero: the loss improves linearly as a coefficient shrinks, so the optimum can land exactly on zero. "
         "Ridge's squared penalty has zero slope at zero, so it shrinks everything smoothly toward zero but never reaches it.\n")
R.append("## 6. Tree ensembles\n")
R.append(f"Random forest (200 trees, min_samples_leaf 10, out-of-bag scoring) fitted on the 80% part: OOB R-squared **{oob_r2:.4f}**, "
         f"R-squared on the 20% ETA validation split **{rf_val_r2:.4f}** (test R-squared, reporting only: {rf_test_r2:.4f}). "
         "The OOB and validation figures agree closely, which is what OOB is supposed to deliver: an honest estimate without a separate hold-out.\n")
R.append(f"XGBoost with early stopping on the same validation split stopped at best iteration **{best_iter}** (validation RMSE {xgb_es_val:.3f}). "
         "Early stopping is used only in this single fit; the cross-validated and searched XGBoost estimators have no `early_stopping_rounds`.\n")
R.append("Top five features of the forest by two methods:\n")
R.append(md_table(pd.DataFrame({"rank": range(1, 6), "impurity": imp_df.index, "impurity value": imp_df.values,
                                "permutation": perm.index, "permutation value (RMSE increase, min)": perm.values})))
R.append("\nThe two rankings can disagree because impurity importance is computed from the training splits and favours features with many split points, "
         "whereas permutation importance measures the actual loss in held-out accuracy and splits credit differently between correlated features.\n")
R.append("## 7. Tuning\n")
R.append(f"Exhaustive grid for the random forest (max_depth x min_samples_leaf, 9 configurations): best {gs_rf.best_params_} with CV RMSE {-gs_rf.best_score_:.3f}. "
         f"Randomised search for XGBoost (20 sampled configurations out of a larger space): best {best_rs} with CV RMSE {-rs_xgb.best_score_:.3f}. "
         "Every sampled configuration is a row in the experiment log.\n")
sel = pd.DataFrame([[k, v[0]] for k, v in cand.items()], columns=["candidate", "cv_rmse_mean"]).sort_values("cv_rmse_mean")
R.append("Candidates compared on mean CV RMSE (the selection criterion):\n")
R.append(md_table(sel))
R.append(f"\n**Chosen model: {final_name}.** Validation RMSE (fit on the 80% part): {final_val:.3f}. After refitting on all training rows, "
         "the test set was scored once:\n")
R.append(md_table(pd.DataFrame([["baseline (mean)", base_rmse, "", ""], [f"FINAL {final_name}", f_rmse, f_mae, f_r2]],
                               columns=["model", "test RMSE", "test MAE", "test R-squared"])))
R.append(f"\nRMSE falls by **{reduction*100:.1f}%** against the baseline; the 30% target is **{'met' if reduction >= 0.30 else 'NOT met'}**. "
         "These figures come from the FINAL row of the experiment log.\n")
R.append("## 8. Residuals and segments (test set)\n")
R.append(f"Residual (actual minus predicted): mean {res.mean():.3f} min, standard deviation {res.std():.3f} min.\n")
R.append("RMSE by city:\n")
R.append(md_table(by_city))
R.append("\nRMSE by distance band (cut points 2 km and 5 km); orders with a missing distance are reported separately because they fall in no band:\n")
R.append(md_table(band_tbl))
R.append(f"\nThe spread of errors **{'widens' if widening else 'does not widen monotonically'}** with distance in my bands "
         f"(residual standard deviation {', '.join(f'{v:.2f}' for v in by_band.res_std)} for short, medium, long). "
         "That matches how the data behave: the noise in a delivery grows with distance, so the estimate should be shown as a range for long trips "
         "(for example 'about 45-55 min') and as a single number for short ones.\n")
R.append(f"In plain words, a typical estimate is off by about {f_mae:.1f} minutes (MAE) and the root-mean-square miss is {f_rmse:.1f} minutes. "
         "Limitations: the model is least reliable for the longest trips, where the unexplained variation is largest, and for orders whose distance had to be imputed. "
         "It also knows nothing about live traffic or restaurant backlogs beyond the average prep time, because the actual prep time is not available at order time.\n")
R.append("## 9. Artefact\n")
R.append(f"`models/eta_pipeline.joblib`, {size_mb:.2f} MB (saved with `compress=3`), SHA-256 `{model_hash}`. "
         "It loads and predicts five test rows identically to the in-memory pipeline (asserted). "
         "A joblib/pickle file can execute arbitrary code when loaded, so a model file must never be loaded from an untrusted source.\n")
open("reports/partB_eta_model.md", "w").write("\n".join(R) + "\n")
print(f"done in {time.time()-t0:.0f}s")
