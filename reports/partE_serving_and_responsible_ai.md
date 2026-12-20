# Part E: serving, MLOps and responsible AI

Verbatim command outputs for the API checks, gates, latency run and Docker attempt are in `docs/verification_log.md`; this report summarises them and adds the analysis.

## 1. API

`app/main.py` (FastAPI) exposes `GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk` and `POST /support/ask`. Bodies are validated with Pydantic (items 1 to 60, distance above 0, weather limited to clear/rain/heavy_rain, promo_used 0 or 1, and so on); an invalid body returns 422. Both models are loaded once at start-up from `models/`. Both saved pipelines begin with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so the training-set restaurant counts travel inside the pickle and the API runs exactly the training code; `tests/api_checks.py` asserts this and that API output equals the offline pipelines to 1e-9 on five test rows without missing values. `/support/ask` runs the harm policy, the two-level injection check, retrieval, the similarity-threshold guard and the output guard, and returns the answer, a `refused` flag, sources and every guardrail decision. All seven checks pass (`ALL API CHECKS PASSED` in the log).

## 2. Packaging

`requirements.txt` pins every imported third-party package (with the CPU index for PyTorch); `.gitignore` excludes `__pycache__/`, virtual environments, `chroma_store/` and `logs/`; `.dockerignore` keeps the build context small. The `Dockerfile` starts from `python:3.12-slim`, sets `/app`, copies and installs `requirements.txt` before the code (cached dependency layer) and starts Uvicorn on `0.0.0.0:8000`.

**Docker was not run.** The machine used to build this repository has the Docker client but no running daemon, so `docker build` and `docker run` failed (the error is pasted in the verification log). The Dockerfile is therefore graded by reading; the same API was started locally with Uvicorn and answered `/health` with `{"status": "ok"}`.

## 3. Release gates

`mlops/pipeline_gates.py` implements three gates, prints PASS or FAIL with reasons and exits non-zero on any failure. Data-quality gate on `data/train.csv`: no missing values after the pipeline's imputation, exactly 29 transformed features, a binary target, no constant feature, minority share at least 5%. Model gate: ETA test RMSE at least 30% below baseline, cancel PR-AUC at least twice the positive rate, no NaN probabilities. Output gate: cancel labels only 0 or 1, ETA predictions all positive.

Passing run: all three gates PASS, exit status 0. Failing run (a copy of the training data in which `distance_km` is constant):

```
data-quality gate: FAIL
   - constant feature(s): ['distance_km', 'dist_band']
model gate: PASS
output gate: PASS
overall: FAIL
```

The 5% minority-share threshold is a parameter (`MIN_MINORITY_SHARE`, and `min_minority` in the gate function) because a naturally rare event such as a cancellation can legitimately sit near or below 5%, and a fixed value would then block a perfectly good dataset.

## 4. Structured logging and metrics

Every prediction writes one JSON line to `logs/predictions.jsonl` (git-ignored) with timestamp, model version, endpoint, prediction, confidence and latency in ms; never the request body, ids or personal data. Confidence is, for the ETA, the probability that the error is within 10 minutes under the residual spread of the matching distance band from Stage 1; for cancel-risk, the probability of the predicted class; for the assistant, the top retrieval similarity. `mlops/monitoring.py` keeps a counter (predictions, errors), a gauge (share of the last 100 cancel-risk predictions that were flagged) and the latency distribution (`GET /metrics`).

200 simulated requests through the test client: **P50 9.54 ms, P95 12.51 ms, P99 16.23 ms.** The P99 matters more than the average because the average hides the slow tail, and the slowest 1% of requests are the ones customers actually notice. The 20 sample log lines are in the verification log.

## 5. Drift detection

Reference: `data/train.csv`. For each of the six inputs the table gives the two-sample KS test and the PSI (10 bins from reference quantiles, 1e-4 added to empty bins; duplicate quantile edges dropped, and the bin count actually used is shown). `prep_time_min` is monitored as a data input but marked as not a model feature (excluded in the leakage register). Weather PSI uses four categories, clear, rain, heavy_rain and missing (missing weather: 193 of 9,568 reference rows and 46 of 2,392 test rows). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant.

### (a) Test set against training set

| feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min  (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | 4 |  |  | 0.0007 | no drift |

### (b) Shifted test set (distance_km + 4; heavy_rain relabelled from 184 to 598 of 2,392 rows, i.e. 414 rows, random with seed 42)

| feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min  (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | 4 |  |  | 0.2328 | significant drift |

The unshifted comparison shows no PSI above 0.2 (the largest is 0.0031), as it should for a random split of the same data. The shifted copy fires: distance_km PSI = 4.89 and weather PSI = 0.23, both significant. Note that the KS p-values are not comparable to PSI: with thousands of rows KS flags tiny, harmless shifts, which is why the PSI bands drive the action.

**Retraining rule.** Retrain and re-run the release gates when any model feature reaches PSI above 0.2 on a weekly batch, or when two consecutive weeks sit in the 0.1 to 0.2 band, or when the live ETA error (once actual delivery times arrive) exceeds the 30%-below-baseline target. A drift alert alone never replaces the model automatically; a retrained model has to pass the gates and be reviewed first.

## 6. Responsible AI

### 6.1 Fairness across cities (cancel-risk, threshold 0.57, test set)

| city | orders | actual cancellations | selection rate | TPR (recall) | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1950 | 0.6061 | 0.1670 | 0.1980 |
| Delhi | 450 | 25 | 0.1689 | 0.6000 | 0.1435 | 0.1974 |
| Hyderabad | 426 | 29 | 0.1808 | 0.6552 | 0.1461 | 0.2468 |
| Mumbai | 525 | 29 | 0.2286 | 0.6552 | 0.2036 | 0.1583 |
| Pune | 473 | 41 | 0.1924 | 0.5854 | 0.1551 | 0.2637 |

Demographic parity difference (largest minus smallest selection rate): **0.060**. Equal-opportunity difference (largest minus smallest recall): **0.070**. Selection ratio (lowest rate divided by highest): **0.739**, flagged (below 0.80). The highest selection rate is Mumbai and the lowest Delhi.

Interpretation. Each city has only 25 to 41 actual cancellations in the test set, so every city-level recall and precision rests on a few dozen events and moves by several points with a handful of orders; differences of this size may well be noise (I did not run a significance test, and with so few events it would have little power), so I would not call the model fair or unfair from this table by itself; the selection-ratio flag is a reason to keep watching, not a verdict. Cities differ in selection rate partly because their order mix (payment mode, weather, distance) differs, and the model is meant to follow that risk. **Mitigation.** If a gap held up on more data, I would set a separate threshold per city so that recall is equalised; the trade-off is a higher total cost (more unnecessary calls in the city whose threshold is lowered) and a rule that treats cities differently, which has to be justified to the business.

### 6.2 Privacy: classification of every column

| file | column / key | classification | decision and reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | Record key of one person's order; links to a customer. Keep in the data store only; never in model features or logs. |
| orders.csv | customer_id | direct identifier | Stable key of a person. Excluded from every model; never logged. |
| orders.csv | restaurant_id | non-identifying | Identifies a business, not a person. Used (as frequency count and joined attributes). |
| orders.csv | order_ts | quasi-identifier | Exact time plus city and distance can single out one order. Reduced to hour features in models; not logged. |
| orders.csv | city | quasi-identifier | Coarse location. Kept as a model feature (five large cities), not logged. |
| orders.csv | items, order_value_inr, rider_load, weather, payment_mode, promo_used | non-identifying | Order attributes with no personal link on their own. |
| orders.csv | distance_km | quasi-identifier | With the restaurant it narrows a home location. Kept as a model feature; not logged in raw form. |
| orders.csv | prep_time_min, delivery_time_min, cancelled, refund_issued | non-identifying | Operational outcomes; never logged with identifiers. |
| train/test(_imputed).csv | is_value_outlier (and the columns of orders.csv) | non-identifying | Derived flag; same treatment as the source columns. |
| restaurants.csv | restaurant_id | direct identifier (of a business) | Not personal data; fine to log. |
| restaurants.csv | cuisine, rating, avg_prep_min, price_tier | non-identifying | Business attributes. |
| customers.csv | customer_id | direct identifier | Same as above. |
| customers.csv | city | quasi-identifier | As above. |
| customers.csv | monthly_orders, avg_order_value_inr, promo_share, late_night_share | quasi-identifier | A behavioural profile (for example late-night habits) can re-identify or reveal routine in combination. Segment, do not publish per person. |
| interactions.csv | user_id | direct identifier | Pseudonymous panel key; ratings of one person are linkable. |
| interactions.csv | restaurant_id, rating | non-identifying | Taste data become sensitive only together with user_id. |
| tickets.csv | ticket_id | direct identifier | Record key. |
| tickets.csv | text | quasi-identifier (free text, may contain direct identifiers) | Real tickets can contain names, phones, addresses. Mask with the output-guard patterns before storing or training on them. |
| tickets.csv | category | non-identifying | Label. |
| anomaly_truth.csv | order_id | direct identifier | Key of flagged orders; evaluation use only. |
| help_center.json | doc_id, text | non-identifying | Public policy text. |
| golden_set.json | question, expected_doc_id | non-identifying | Synthetic questions. |

**Pseudonymisation** replaces identifiers with a token (for example a keyed hash) so records can still be linked, and whoever holds the key or mapping can re-identify them. **Anonymisation** irreversibly removes or generalises the data so that no one can be identified by any reasonably likely means. **Decision for prediction logs: store no identifiers at all.** The logs only need the endpoint, version, prediction, confidence and latency to monitor the service, so identifiers would add risk and no value (data minimisation), and the code logs none. If a debugging need ever requires linking requests, use a keyed hash with a rotating key kept outside the log store, which is pseudonymisation and still personal data under privacy law.

### 6.3 Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (five decision records and a risk register).

### 6.4 Human oversight

Bands come from the Stage 2 cost sweep: the **medium** band starts at the cost-optimal threshold (0.57); the **high** band starts at 0.81, the first threshold above it at which the out-of-fold precision of flagged training orders reaches 40%. Volumes are from the test set. Message cost is INR 15 (given); the INR 45 cost of a human call is **my assumption**, because the brief does not give one, and the table should be recomputed with the real figure.

| band | score range | action | orders per 1,000 | cancellations per 1,000 | share that cancel | action cost INR per 1,000 | unflagged cancellation cost INR per 1,000 |
|---|---|---|---|---|---|---|---|
| low | < 0.57 | no action | 805.6020 | 25.0836 | 0.0311 | 0.0000 | 3010.0334 |
| medium | 0.57 to < 0.81 | proactive confirmation message | 150.0836 | 22.9933 | 0.1532 | 2251.2542 | 0.0000 |
| high | >= 0.81 | human support call | 44.3144 | 17.5585 | 0.3962 | 1994.1472 | 0.0000 |

Per 1,000 orders, about 150 orders get a confirmation message and 44 get a call, at an action cost of INR 4245. The low band, which gets no action, still contains 25.1 cancellations per 1,000 orders, costing INR 3010 at INR 120 each; that residual leak is the price of a model whose precision is low.

## 7. Version control and README

The README gives the layout, the reproduction commands in order with the line each prints, the free-path choices and how to run the API. See the README note on commit history: the commit-day requirement could not be honestly met by work done in one sitting.

