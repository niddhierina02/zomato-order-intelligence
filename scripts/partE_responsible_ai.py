"""Part E: drift tables, fairness, privacy classification, human-oversight bands, model cards, decision records,
and the assembled Part E report. Run after partE_verify.py:  PYTHONPATH=. python scripts/partE_responsible_ai.py"""
import json

import numpy as np
import pandas as pd

from mlops.drift import drift_table, make_shifted
from src.cleaning import read_split
from src.utils import md_table, seed_all

seed_all()
train, test = read_split("data/train.csv"), read_split("data/test.csv")
thr = json.load(open("models/cancel_threshold.json"))["threshold"]
probs = pd.read_csv("experiments/cancel_test_probs.csv")
sweep = pd.read_csv("experiments/cancel_threshold_sweep.csv")
eta_m = json.load(open("reports/_eta_metrics.json"))
can_m = json.load(open("reports/_cancel_metrics.json"))
mlp_m = json.load(open("reports/_mlp_metrics.json"))
ver = json.load(open("reports/_partE_verify.json"))
log = pd.read_csv("experiments/experiment_log.csv")
final = log[log.run_id == "FINAL"].iloc[0]

# ============================ drift ============================
miss_tr, miss_te = int(train.weather.isna().sum()), int(test.weather.isna().sum())
d_test = drift_table(train, test)
shifted, heavy_before, heavy_after = make_shifted(test)
d_shift = drift_table(train, shifted)
assert d_shift.loc[d_shift.feature == "distance_km", "PSI"].iloc[0] > 0.2
assert (d_test.PSI <= 0.2).all()
print(d_test[["feature", "bins used", "PSI", "flag"]].to_string(index=False))
print(d_shift[["feature", "bins used", "PSI", "flag"]].to_string(index=False))

# ============================ fairness ============================
y, p, city = probs.cancelled.to_numpy(), probs.prob.to_numpy(), probs.city.to_numpy()
pred = (p >= thr).astype(int)
rows = []
for c in sorted(set(city)):
    m = city == c
    tp = int(((pred == 1) & (y == 1) & m).sum()); fp = int(((pred == 1) & (y == 0) & m).sum())
    fn = int(((pred == 0) & (y == 1) & m).sum()); tn = int(((pred == 0) & (y == 0) & m).sum())
    rows.append({"city": c, "orders": int(m.sum()), "actual cancellations": int(y[m].sum()), "selection rate": pred[m].mean(),
                 "TPR (recall)": tp / max(1, tp + fn), "FPR": fp / max(1, fp + tn), "precision": tp / max(1, tp + fp)})
fair = pd.DataFrame(rows)
dpd = fair["selection rate"].max() - fair["selection rate"].min()
eod = fair["TPR (recall)"].max() - fair["TPR (recall)"].min()
sel_ratio = fair["selection rate"].min() / fair["selection rate"].max()
fair_flag = "flagged (below 0.80)" if sel_ratio < 0.8 else "not flagged (at or above 0.80)"
print(f"DPD {dpd:.3f} EOD {eod:.3f} selection ratio {sel_ratio:.3f}")
hi_city, lo_city = fair.loc[fair["selection rate"].idxmax(), "city"], fair.loc[fair["selection rate"].idxmin(), "city"]

# ============================ oversight bands ============================
t_mid = thr
ok = sweep[(sweep.threshold > t_mid) & (sweep.precision >= 0.40)]
t_high = float(ok.threshold.min()) if len(ok) else float(sweep.threshold.max())
CALL_COST = 45          # ASSUMPTION (not in the brief): a human support call costs three confirmation messages
MSG_COST, FN_COST = 15, 120
band = np.where(p >= t_high, "high", np.where(p >= t_mid, "medium", "low"))
n = len(p)
brows = []
for name, action in [("low", "no action"), ("medium", "proactive confirmation message"), ("high", "human support call")]:
    m = band == name
    cnt = int(m.sum()); canc = int(y[m].sum())
    act_cost = cnt * {"low": 0, "medium": MSG_COST, "high": CALL_COST}[name] / n * 1000
    miss_cost = canc * FN_COST / n * 1000 if name == "low" else 0.0
    brows.append({"band": name, "score range": {"low": f"< {t_mid:.2f}", "medium": f"{t_mid:.2f} to < {t_high:.2f}", "high": f">= {t_high:.2f}"}[name],
                  "action": action, "orders per 1,000": cnt / n * 1000, "cancellations per 1,000": canc / n * 1000,
                  "share that cancel": canc / max(1, cnt), "action cost INR per 1,000": act_cost, "unflagged cancellation cost INR per 1,000": miss_cost})
over = pd.DataFrame(brows)

# ============================ privacy ============================
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
priv = [
 ("orders.csv", "order_id", D, "Record key of one person's order; links to a customer. Keep in the data store only; never in model features or logs."),
 ("orders.csv", "customer_id", D, "Stable key of a person. Excluded from every model; never logged."),
 ("orders.csv", "restaurant_id", N, "Identifies a business, not a person. Used (as frequency count and joined attributes)."),
 ("orders.csv", "order_ts", Q, "Exact time plus city and distance can single out one order. Reduced to hour features in models; not logged."),
 ("orders.csv", "city", Q, "Coarse location. Kept as a model feature (five large cities), not logged."),
 ("orders.csv", "items, order_value_inr, rider_load, weather, payment_mode, promo_used", N, "Order attributes with no personal link on their own."),
 ("orders.csv", "distance_km", Q, "With the restaurant it narrows a home location. Kept as a model feature; not logged in raw form."),
 ("orders.csv", "prep_time_min, delivery_time_min, cancelled, refund_issued", N, "Operational outcomes; never logged with identifiers."),
 ("train/test(_imputed).csv", "is_value_outlier (and the columns of orders.csv)", N, "Derived flag; same treatment as the source columns."),
 ("restaurants.csv", "restaurant_id", "direct identifier (of a business)", "Not personal data; fine to log."),
 ("restaurants.csv", "cuisine, rating, avg_prep_min, price_tier", N, "Business attributes."),
 ("customers.csv", "customer_id", D, "Same as above."),
 ("customers.csv", "city", Q, "As above."),
 ("customers.csv", "monthly_orders, avg_order_value_inr, promo_share, late_night_share", Q, "A behavioural profile (for example late-night habits) can re-identify or reveal routine in combination. Segment, do not publish per person."),
 ("interactions.csv", "user_id", D, "Pseudonymous panel key; ratings of one person are linkable."),
 ("interactions.csv", "restaurant_id, rating", N, "Taste data become sensitive only together with user_id."),
 ("tickets.csv", "ticket_id", D, "Record key."),
 ("tickets.csv", "text", Q + " (free text, may contain direct identifiers)", "Real tickets can contain names, phones, addresses. Mask with the output-guard patterns before storing or training on them."),
 ("tickets.csv", "category", N, "Label."),
 ("anomaly_truth.csv", "order_id", D, "Key of flagged orders; evaluation use only."),
 ("help_center.json", "doc_id, text", N, "Public policy text."),
 ("golden_set.json", "question, expected_doc_id", N, "Synthetic questions."),
]
ptab = pd.DataFrame(priv, columns=["file", "column / key", "classification", "decision and reason"])

# ============================ numbers for docs ============================
bycity = pd.DataFrame(eta_m["by_city"])
byband = pd.DataFrame(eta_m["by_band"])
tt = pd.DataFrame(can_m["test_table"])
r0 = tt.iloc[0]
cv_tbl = log[log.run_id != "FINAL"].sort_values("cv_rmse_mean").head(4)[["run_id", "model", "cv_rmse_mean", "val_rmse"]]
best_xgb = log[log.model == "XGBRegressor"].sort_values("cv_rmse_mean").iloc[0]

# ============================ docs ============================
card_eta = f"""# Model card: delivery-time (ETA) model

**Model:** `{final.model}` regression pipeline (`models/eta_pipeline.joblib`, SHA-256 `{eta_m['sha256']}`), `build_features` as its first step.

## Intended use
Show the customer an estimated delivery time in minutes when an order is placed. Not for rider performance review, pay or any decision about an individual rider or restaurant.

## Training data
`data/train.csv`: 9,568 synthetic orders (1 Jan to 30 Apr 2026, five cities), cleaned in Part A. Features are order-time only: distance, rider load, weather, hour, restaurant attributes and frequency, basket, payment mode, promo, city. The measured prep time of the order is deliberately excluded because it is not known at order time (see the leakage register in `reports/partB_eta_model.md`). All data are synthetic.

## Metrics (test set, 2,392 orders, scored once)
RMSE **{eta_m['test_rmse']:.2f} min**, MAE {eta_m['test_mae']:.2f} min, R-squared {eta_m['test_r2']:.3f}. Baseline (training mean) RMSE {eta_m['baseline_rmse']:.2f} min, so RMSE is {100*(1-eta_m['test_rmse']/eta_m['baseline_rmse']):.1f}% lower (target: 30%).

By city (RMSE, min):

{md_table(bycity[['city', 'orders', 'rmse']])}

By distance band (cut points 2 and 5 km):

{md_table(byband)}

## Limitations
Errors grow with distance and are largest when the distance is missing and has to be imputed. The model has no live traffic, restaurant backlog or rider-position information, and the data are synthetic, so real-world accuracy is unknown. It assumes the weather feed and rider-load value are available at the moment of prediction.

## Ethical considerations
An optimistic ETA erodes customer trust and an over-cautious one loses orders; showing a range for long distances is recommended. The model uses no personal attributes. Because it feeds customer expectations, its error by city and by distance band should be monitored, not only its overall error.
"""
card_can = f"""# Model card: cancellation-risk model

**Model:** {can_m['best']} pipeline (`models/cancel_pipeline.joblib`, SHA-256 `{can_m['sha256']}`), operating threshold **{thr:.2f}** chosen by business cost (`models/cancel_threshold.json`). A PyTorch MLP challenger exists (`models/cancel_mlp.pt`) but is not served.

## Intended use
Rank orders at order time by cancellation risk so that operations can send a proactive confirmation or, for the riskiest, call the customer. A flag triggers a low-cost action; it must not be used to refuse service, change prices or penalise customers.

## Training data
`data/train.csv`, 9,568 synthetic orders, 6.5% cancelled. Leak-free features only: `refund_issued` and `delivery_time_min` are excluded because they are recorded after the outcome (with them a test ROC-AUC near 1.0 appears, which is the leak).

## Metrics (test set, scored once)
PR-AUC {can_m['test_pr_auc']:.3f} against a no-skill value of {can_m['pos_rate_test']:.3f}; ROC-AUC {can_m['test_roc_auc']:.3f}.

{md_table(tt[['model', 'TN', 'FP', 'FN', 'TP', 'precision', 'recall', 'f1', 'cost_per_1000']].rename(columns={'model': 'threshold'}))}

Cost is INR per 1,000 orders with INR 120 per missed cancellation and INR 15 per unnecessary confirmation. By city (at the chosen threshold):

{md_table(fair)}

## Limitations
Precision is low (about {r0['precision']*100:.0f}% of flagged orders really cancel) because the event is rare and only moderately predictable from order-time data; it is useful for ranking and for cheap actions, not for confident individual decisions. Scores are not calibrated probabilities (the model was trained with a positive-class weight). Per-city positive counts are small, so city-level figures are noisy.

## Ethical considerations
Cash-on-delivery and heavy-rain orders are scored as riskier; the model must not become a reason to refuse cash customers. Fairness across cities is reported in `reports/partE_serving_and_responsible_ai.md` (selection ratio {sel_ratio:.2f}). A human decision remains in the loop for the high-risk band.
"""
dec = f"""# Decision records and risk register

## DR-1: exclude the measured prep time, keep the rider load
**Context.** `prep_time_min` is the kitchen's actual time for this order; `rider_load` is how many orders the rider already has. Both help predict delivery time.
**Decision.** Exclude `prep_time_min` from every model and use the restaurant's average prep time instead; keep `rider_load`.
**Consequence.** ETA error is higher than it would be with the measured prep time (it is not known when the estimate is shown), but there is no leakage. If the platform shows the estimate before a rider is matched, `rider_load` must be dropped too and the models retrained. `prep_time_min` is still monitored for drift as a data input.

## DR-2: choose the ETA model by cross-validated RMSE, which picked a regularised linear model
**Context.** Linear, regularised, KNN, random forest and XGBoost models were compared on the same folds. The best linear-family model reached CV RMSE {final.cv_rmse_mean:.3f}; the best XGBoost run reached {best_xgb.cv_rmse_mean:.3f}.
**Decision.** Serve `{final.model}`, chosen by lowest mean CV RMSE, never by the test set.
**Consequence.** The data-generating process is close to additive, so a simple model is as good as boosted trees, is a few KB, trains in seconds and is trivial to audit. The difference to the linear alternatives is far smaller than the fold-to-fold spread, so the specific linear variant is not a strong claim.

## DR-3: pick the cancellation threshold by cost, not 0.5
**Context.** A missed cancellation costs INR 120 and a needless call INR 15; only about 1 order in 15 cancels.
**Decision.** Choose the threshold ({thr:.2f}) that minimises expected cost on out-of-fold training predictions and fix it before touching the test set.
**Consequence.** On the test set the cost is INR {r0['cost_per_1000']:.0f} per 1,000 orders at {thr:.2f} against INR {tt.iloc[1]['cost_per_1000']:.0f} at 0.5; flagging nothing would cost about INR 7,900. The saving is real but modest because the model's precision is low. The threshold must be re-derived if the two costs change.

## DR-4: serve the tree model, keep the neural network as a benchmark
**Context.** The MLP reached test PR-AUC {mlp_m['mlp']['pr_auc']:.3f} against {mlp_m['stage2']['pr_auc']:.3f} for the tree model, at a higher cost per 1,000 orders.
**Decision.** Serve the XGBoost pipeline.
**Consequence.** Exact, fast SHAP explanations and no PyTorch in the serving image.

## DR-5: local fallbacks for the language model, the embeddings and the cross-encoder
**Context.** The build environment could not download Hugging Face models.
**Decision.** Use the deterministic stub (triage, answers, judge, security level 2), TF-IDF vectors for dense retrieval, and report the re-ranker row as identical to hybrid, as the brief allows.
**Consequence.** All Part D numbers describe these stand-ins. They show the pipeline and the evaluation method working, but they say nothing reliable about how a real LLM or embedding model would score. Swapping in real models means replacing `src/llm.py` and the `Embedder` class and re-running the Part D scripts.

## Risk register
| risk | likelihood | impact | mitigation |
|---|---|---|---|
| Training-serving skew | low | high | `build_features` is the first step of both pickled pipelines; API-versus-offline equality is tested to 1e-9 |
| Data drift (for example distance or weather mix changes) | medium | high | KS and PSI per feature; retraining rule below; shifted-data test shows the check fires |
| Leakage re-introduced by a new column | medium | high | leakage register, data-quality gate, review of every new feature for order-time availability |
| Prompt injection or data extraction through the assistant | medium | medium | two-level input guard, similarity-threshold refusal, output guard; assistant has no tools or secrets |
| Wrong policy answer (retrieval miss) | medium | medium | refuse when similarity is low; log top similarity; periodic review of the failure table |
| Unsafe model file loaded | low | high | load only files built by the pipeline; hashes recorded in the reports |
| Unfair burden on a city or payment type | low-medium | medium | fairness table by city; flag is a low-cost action; human review for the high band |
| Personal data in logs or tickets | low | high | logs contain no request bodies or ids; output guard masks PII |
"""
open("docs/model_card_eta.md", "w").write(card_eta)
open("docs/model_card_cancel_risk.md", "w").write(card_can)
open("docs/decisions.md", "w").write(dec)

# ============================ report ============================
R = ["# Part E: serving, MLOps and responsible AI\n"]
R.append("Verbatim command outputs for the API checks, gates, latency run and Docker attempt are in `docs/verification_log.md`; this report summarises them and adds the analysis.\n")
R.append("## 1. API\n")
R.append("`app/main.py` (FastAPI) exposes `GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk` and `POST /support/ask`. "
         "Bodies are validated with Pydantic (items 1 to 60, distance above 0, weather limited to clear/rain/heavy_rain, promo_used 0 or 1, and so on); an invalid body returns 422. "
         "Both models are loaded once at start-up from `models/`. Both saved pipelines begin with `FunctionTransformer(build_features, kw_args={\"freq_counts\": ...})`, so the training-set restaurant counts travel inside the pickle and the API runs exactly the training code; "
         "`tests/api_checks.py` asserts this and that API output equals the offline pipelines to 1e-9 on five test rows without missing values. "
         "`/support/ask` runs the harm policy, the two-level injection check, retrieval, the similarity-threshold guard and the output guard, and returns the answer, a `refused` flag, sources and every guardrail decision. "
         "All seven checks pass (`ALL API CHECKS PASSED` in the log).\n")
R.append("## 2. Packaging\n")
R.append("`requirements.txt` pins every imported third-party package (with the CPU index for PyTorch); `.gitignore` excludes `__pycache__/`, virtual environments, `chroma_store/` and `logs/`; "
         "`.dockerignore` keeps the build context small. The `Dockerfile` starts from `python:3.12-slim`, sets `/app`, copies and installs `requirements.txt` before the code (cached dependency layer) and starts Uvicorn on `0.0.0.0:8000`.\n")
R.append("**Docker was not run.** " + ("The image was built." if ver["docker_built"] else
         "The machine used to build this repository has the Docker client but no running daemon, so `docker build` and `docker run` failed (the error is pasted in the verification log). "
         "The Dockerfile is therefore graded by reading; the same API was started locally with Uvicorn and answered `/health` with `{\"status\": \"ok\"}`.") + "\n")
R.append("## 3. Release gates\n")
R.append("`mlops/pipeline_gates.py` implements three gates, prints PASS or FAIL with reasons and exits non-zero on any failure. "
         "Data-quality gate on `data/train.csv`: no missing values after the pipeline's imputation, exactly 29 transformed features, a binary target, no constant feature, minority share at least 5%. "
         "Model gate: ETA test RMSE at least 30% below baseline, cancel PR-AUC at least twice the positive rate, no NaN probabilities. Output gate: cancel labels only 0 or 1, ETA predictions all positive.\n")
R.append("Passing run: all three gates PASS, exit status 0. Failing run (a copy of the training data in which `distance_km` is constant):\n")
R.append("```\n" + ver["gate_fail_output"] + "\n```\n")
R.append("The 5% minority-share threshold is a parameter (`MIN_MINORITY_SHARE`, and `min_minority` in the gate function) because a naturally rare event such as a cancellation can legitimately sit near or below 5%, and a fixed value would then block a perfectly good dataset.\n")
R.append("## 4. Structured logging and metrics\n")
R.append("Every prediction writes one JSON line to `logs/predictions.jsonl` (git-ignored) with timestamp, model version, endpoint, prediction, confidence and latency in ms; never the request body, ids or personal data. "
         "Confidence is, for the ETA, the probability that the error is within 10 minutes under the residual spread of the matching distance band from Stage 1; for cancel-risk, the probability of the predicted class; "
         "for the assistant, the top retrieval similarity. `mlops/monitoring.py` keeps a counter (predictions, errors), a gauge (share of the last 100 cancel-risk predictions that were flagged) and the latency distribution (`GET /metrics`).\n")
R.append(f"200 simulated requests through the test client: **P50 {ver['p50']:.2f} ms, P95 {ver['p95']:.2f} ms, P99 {ver['p99']:.2f} ms.** "
         "The P99 matters more than the average because the average hides the slow tail, and the slowest 1% of requests are the ones customers actually notice. "
         "The 20 sample log lines are in the verification log.\n")
R.append("## 5. Drift detection\n")
R.append("Reference: `data/train.csv`. For each of the six inputs the table gives the two-sample KS test and the PSI (10 bins from reference quantiles, 1e-4 added to empty bins; duplicate quantile edges dropped, and the bin count actually used is shown). "
         "`prep_time_min` is monitored as a data input but marked as not a model feature (excluded in the leakage register). Weather PSI uses four categories, clear, rain, heavy_rain and missing "
         f"(missing weather: {miss_tr} of {len(train):,} reference rows and {miss_te} of {len(test):,} test rows). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant.\n")
R.append("### (a) Test set against training set\n")
R.append(md_table(d_test.round({"PSI": 5})))
R.append(f"\n### (b) Shifted test set (distance_km + 4; heavy_rain relabelled from {heavy_before} to {heavy_after} of {len(test):,} rows, i.e. {heavy_after - heavy_before} rows, random with seed 42)\n")
R.append(md_table(d_shift.round({"PSI": 5})))
dd = d_shift.set_index("feature")
R.append(f"\nThe unshifted comparison shows no PSI above 0.2 (the largest is {d_test.PSI.max():.4f}), as it should for a random split of the same data. "
         f"The shifted copy fires: distance_km PSI = {dd.loc['distance_km', 'PSI']:.2f} and weather PSI = {dd.loc['weather (4 categories incl. missing)', 'PSI']:.2f}, both significant. "
         "Note that the KS p-values are not comparable to PSI: with thousands of rows KS flags tiny, harmless shifts, which is why the PSI bands drive the action.\n")
R.append("**Retraining rule.** Retrain and re-run the release gates when any model feature reaches PSI above 0.2 on a weekly batch, or when two consecutive weeks sit in the 0.1 to 0.2 band, or when the live ETA error (once actual delivery times arrive) exceeds the 30%-below-baseline target. "
         "A drift alert alone never replaces the model automatically; a retrained model has to pass the gates and be reviewed first.\n")
R.append("## 6. Responsible AI\n")
R.append(f"### 6.1 Fairness across cities (cancel-risk, threshold {thr:.2f}, test set)\n")
R.append(md_table(fair))
R.append(f"\nDemographic parity difference (largest minus smallest selection rate): **{dpd:.3f}**. Equal-opportunity difference (largest minus smallest recall): **{eod:.3f}**. "
         f"Selection ratio (lowest rate divided by highest): **{sel_ratio:.3f}**, {fair_flag}. The highest selection rate is {hi_city} and the lowest {lo_city}.\n")
R.append(f"Interpretation. Each city has only {int(fair['actual cancellations'].min())} to {int(fair['actual cancellations'].max())} actual cancellations in the test set, so every city-level recall and precision rests on a few dozen events and moves by several points with a handful of orders; "
         "differences of this size may well be noise (I did not run a significance test, and with so few events it would have little power), so I would not call the model fair or unfair from this table by itself; the selection-ratio flag is a reason to keep watching, not a verdict. "
         "Cities differ in selection rate partly because their order mix (payment mode, weather, distance) differs, and the model is meant to follow that risk. "
         "**Mitigation.** If a gap held up on more data, I would set a separate threshold per city so that recall is equalised; the trade-off is a higher total cost (more unnecessary calls in the city whose threshold is lowered) and a rule that treats cities differently, which has to be justified to the business.\n")
R.append("### 6.2 Privacy: classification of every column\n")
R.append(md_table(ptab))
R.append("\n**Pseudonymisation** replaces identifiers with a token (for example a keyed hash) so records can still be linked, and whoever holds the key or mapping can re-identify them. "
         "**Anonymisation** irreversibly removes or generalises the data so that no one can be identified by any reasonably likely means. "
         "**Decision for prediction logs: store no identifiers at all.** The logs only need the endpoint, version, prediction, confidence and latency to monitor the service, so identifiers would add risk and no value (data minimisation), and the code logs none. "
         "If a debugging need ever requires linking requests, use a keyed hash with a rotating key kept outside the log store, which is pseudonymisation and still personal data under privacy law.\n")
R.append("### 6.3 Documentation\n")
R.append("`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (five decision records and a risk register).\n")
R.append("### 6.4 Human oversight\n")
R.append(f"Bands come from the Stage 2 cost sweep: the **medium** band starts at the cost-optimal threshold ({t_mid:.2f}); the **high** band starts at {t_high:.2f}, the first threshold above it at which the out-of-fold precision of flagged training orders reaches 40%. "
         "Volumes are from the test set. Message cost is INR 15 (given); the INR 45 cost of a human call is **my assumption**, because the brief does not give one, and the table should be recomputed with the real figure.\n")
R.append(md_table(over))
mid_hi = over.set_index("band")
R.append(f"\nPer 1,000 orders, about {mid_hi.loc['medium','orders per 1,000']:.0f} orders get a confirmation message and {mid_hi.loc['high','orders per 1,000']:.0f} get a call, at an action cost of "
         f"INR {mid_hi.loc['medium','action cost INR per 1,000'] + mid_hi.loc['high','action cost INR per 1,000']:.0f}. The low band, which gets no action, still contains "
         f"{mid_hi.loc['low','cancellations per 1,000']:.1f} cancellations per 1,000 orders, costing INR {mid_hi.loc['low','unflagged cancellation cost INR per 1,000']:.0f} at INR 120 each; that residual leak is the price of a model whose precision is low.\n")
R.append("## 7. Version control and README\n")
R.append("The README gives the layout, the reproduction commands in order with the line each prints, the free-path choices and how to run the API. "
         "See the README note on commit history: the commit-day requirement could not be honestly met by work done in one sitting.\n")
open("reports/partE_serving_and_responsible_ai.md", "w").write("\n".join(R) + "\n")
print("Part E report and docs written")
