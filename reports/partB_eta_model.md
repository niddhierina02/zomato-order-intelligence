# Part B, Stage 1: delivery-time (ETA) regression

## 1. Problem framing

The product question is how long the customer will wait. I treat it as a supervised regression: target `delivery_time_min`, one row per order, and RMSE (in minutes) as the headline metric because large misses are what customers remember, and it is in the same unit as the target. The baseline predicts the training-set mean (53.92 min) for every order.

- Baseline RMSE on the test set (reporting only): **14.750 min**
- Success criterion: final test RMSE at most 70% of that, i.e. **<= 10.325 min**

## 2. Features, pipeline and leakage register

`src/features.build_features(df, freq_counts)` joins restaurants.csv, derives hour, a 19-21h peak flag, sine/cosine of the hour, the restaurant frequency encoding, a rain indicator, the interaction distance_km x rain and a three-level distance band (<=2, 2-5, >5 km). It is the first step of the pipeline through `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so the counts are stored inside the pickled pipeline. The counts use no target, so computing them once on the whole training set is acceptable. After that step come median imputation and scaling for numeric columns and most-frequent imputation plus one-hot encoding for categorical ones, all fitted on training data only. Linear-family models use `OneHotEncoder(drop="first")`; tree models keep every dummy.

Rank check for the linear design matrix (intercept included): `matrix_rank` = **30**, columns + 1 = **30**. Full column rank.

Leakage register (columns of orders.csv that are not model features):

| column | decision and reason |
|---|---|
| order_id | pure identifier; carries no information about the delivery, a model could only memorise it |
| customer_id, restaurant_id | identifiers; restaurant_id is replaced by its training-set order count (restaurant_freq) and by the restaurant attributes that are joined in |
| order_ts | replaced by hour, peak flag and sine/cosine of the hour |
| delivery_time_min | the target itself |
| cancelled | an outcome of the order, only known after the fact (and a cancelled order has no real delivery time) |
| refund_issued | recorded after the order outcome; it is a function of cancelled |
| is_value_outlier | derived from order value with a training-set fence; adds nothing the value itself does not carry |
| prep_time_min | EXCLUDED. This is the measured kitchen time of this particular order, which is only known once the food is ready, i.e. after the moment the estimate is shown. The restaurant's average prep time (avg_prep_min, from restaurants.csv) is kept as the order-time proxy. |
| rider_load | KEPT. The number of orders already assigned to the rider is known when the rider is matched, which happens before the estimate is shown to the customer. If the platform shows the estimate before rider matching, this feature would need to be dropped. |

## 3. Validation protocol

Everything is chosen with 5-fold cross-validation on `train.csv` (shuffle, seed 42) and one fixed ETA validation split (`train_test_split(train, test_size=0.2, random_state=42)`: 7,654 fit rows, 1,914 validation rows). The test set is touched once for the chosen model; the baseline figure above and the forest R-squared in section 6 are reporting figures, not selection inputs. All runs are in `experiments/experiment_log.csv` and its `data_version` column is the SHA-256 of `data/train.csv` (`243f86b5baad4ccab41afab96bfb682413cedcd3d7280077672829f4a610c0c6`).

## 4. Linear and k-nearest-neighbour models

Linear regression: CV RMSE 5.417, validation RMSE 5.415. KNN with scaled features, k by 5-fold CV:

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.1619 | 0.2609 |
| 5 | 7.7382 | 0.2101 |
| 7 | 7.5381 | 0.2359 |
| 9 | 7.4663 | 0.2577 |
| 11 | 7.4222 | 0.2564 |
| 13 | 7.4188 | 0.2522 |
| 15 | 7.4231 | 0.2401 |
| 17 | 7.4337 | 0.2366 |
| 19 | 7.4502 | 0.2375 |
| 21 | 7.4652 | 0.2332 |
| 23 | 7.4735 | 0.2366 |
| 25 | 7.4899 | 0.2424 |
| 27 | 7.5076 | 0.2385 |
| 29 | 7.5303 | 0.2388 |
| 31 | 7.5412 | 0.2337 |

Best k = **13** (CV RMSE 7.419, validation 7.288). The distance-based model is clearly worse than the linear one, which fits an ETA that is mostly additive in distance, load, weather and peak hour.

Three largest linear coefficients (features were standardised, so numeric coefficients are minutes per one standard deviation):

| feature | coefficient | meaning |
|---|---|---|
| weather_heavy_rain | 14.0295 | +14.03 min versus the baseline category (weather = clear) |
| distance_km | 11.2642 | +1 SD (2.71 original units) changes the estimate by +11.26 min (+4.154 min per unit) |
| weather_rain | 5.9628 | +5.96 min versus the baseline category (weather = clear) |

## 5. Regularisation

Penalty strength by 5-fold CV over 13 log-spaced values from 1e-4 to 1e2.

| alpha | Ridge cv_rmse | Lasso cv_rmse |
|---|---|---|
| 0.0001 | 5.4174 | 5.4173 |
| 0.0003 | 5.4174 | 5.4172 |
| 0.0010 | 5.4174 | 5.4167 |
| 0.0032 | 5.4174 | 5.4156 |
| 0.0100 | 5.4174 | 5.4142 |
| 0.0316 | 5.4174 | 5.4175 |
| 0.1000 | 5.4174 | 5.4606 |
| 0.3162 | 5.4174 | 5.7786 |
| 1.0000 | 5.4174 | 6.4877 |
| 3.1623 | 5.4175 | 8.6740 |
| 10.0000 | 5.4185 | 13.5031 |
| 31.6228 | 5.4273 | 14.5551 |
| 100.0000 | 5.4812 | 14.5551 |

Chosen: Ridge alpha = 0.3162; Lasso alpha = 0.01; ElasticNet alpha = 0.003162, l1_ratio = 0.8. Best ElasticNet cells:

| alpha | l1_ratio | cv_rmse |
|---|---|---|
| 0.0032 | 0.8000 | 5.4164 |
| 0.0010 | 0.8000 | 5.4169 |
| 0.0003 | 0.8000 | 5.4172 |
| 0.0010 | 0.5000 | 5.4172 |
| 0.0003 | 0.5000 | 5.4173 |

At its chosen strength Lasso sets **10** coefficients exactly to zero: `items`, `hour_sin`, `restaurant_freq`, `rating`, `payment_mode_cod`, `payment_mode_wallet`, `city_Delhi`, `city_Mumbai`, `city_Pune`, `cuisine_Pizza`. A zeroed dummy means that category is not distinguishable from the baseline category. Lasso can do this because its L1 penalty has a corner at zero: the loss improves linearly as a coefficient shrinks, so the optimum can land exactly on zero. Ridge's squared penalty has zero slope at zero, so it shrinks everything smoothly toward zero but never reaches it.

## 6. Tree ensembles

Random forest (200 trees, min_samples_leaf 10, out-of-bag scoring) fitted on the 80% part: OOB R-squared **0.8361**, R-squared on the 20% ETA validation split **0.8340** (test R-squared, reporting only: 0.8299). The OOB and validation figures agree closely, which is what OOB is supposed to deliver: an honest estimate without a separate hold-out.

XGBoost with early stopping on the same validation split stopped at best iteration **158** (validation RMSE 5.508). Early stopping is used only in this single fit; the cross-validated and searched XGBoost estimators have no `early_stopping_rounds`.

Top five features of the forest by two methods:

| rank | impurity | impurity value | permutation | permutation value (RMSE increase, min) |
|---|---|---|---|---|
| 1 | distance_km | 0.6965 | distance_km | 1.0372 |
| 2 | avg_prep_min | 0.1294 | avg_prep_min | 0.2018 |
| 3 | dist_x_rain | 0.0578 | dist_x_rain | 0.0895 |
| 4 | rider_load | 0.0276 | peak_hour | 0.0425 |
| 5 | peak_hour | 0.0245 | rider_load | 0.0406 |

The two rankings can disagree because impurity importance is computed from the training splits and favours features with many split points, whereas permutation importance measures the actual loss in held-out accuracy and splits credit differently between correlated features.

## 7. Tuning

Exhaustive grid for the random forest (max_depth x min_samples_leaf, 9 configurations): best {'model__max_depth': 10, 'model__min_samples_leaf': 5} with CV RMSE 5.840. Randomised search for XGBoost (20 sampled configurations out of a larger space): best {'subsample': 0.7, 'n_estimators': 600, 'min_child_weight': 5, 'max_depth': 2, 'learning_rate': 0.05, 'colsample_bytree': 1.0} with CV RMSE 5.504. Every sampled configuration is a row in the experiment log.

Candidates compared on mean CV RMSE (the selection criterion):

| candidate | cv_rmse_mean |
|---|---|
| Lasso | 5.4142 |
| ElasticNet | 5.4164 |
| Ridge | 5.4174 |
| LinearRegression | 5.4174 |
| XGBoost (random search best) | 5.5037 |
| RandomForest (grid best) | 5.8398 |
| KNN (k=13) | 7.4188 |

**Chosen model: Lasso.** Validation RMSE (fit on the 80% part): 5.409. After refitting on all training rows, the test set was scored once:

| model | test RMSE | test MAE | test R-squared |
|---|---|---|---|
| baseline (mean) | 14.7496 |  |  |
| FINAL Lasso | 5.5800 | 4.1488 | 0.8569 |

RMSE falls by **62.2%** against the baseline; the 30% target is **met**. These figures come from the FINAL row of the experiment log.

## 8. Residuals and segments (test set)

Residual (actual minus predicted): mean 0.008 min, standard deviation 5.580 min.

RMSE by city:

| city | orders | rmse | res_mean |
|---|---|---|---|
| Bengaluru | 518 | 5.2795 | 0.0157 |
| Delhi | 450 | 5.4791 | 0.1655 |
| Hyderabad | 426 | 5.4333 | -0.0635 |
| Mumbai | 525 | 5.4211 | 0.1933 |
| Pune | 473 | 6.2583 | -0.2906 |

RMSE by distance band (cut points 2 km and 5 km); orders with a missing distance are reported separately because they fall in no band:

| band | orders | rmse | res_std |
|---|---|---|---|
| short (<=2 km) | 540 | 4.1866 | 4.1882 |
| medium (2-5 km) | 1075 | 4.7828 | 4.7843 |
| long (>5 km) | 686 | 5.6836 | 5.6857 |
| distance missing | 91 | 14.1662 | 14.1618 |

The spread of errors **widens** with distance in my bands (residual standard deviation 4.19, 4.78, 5.69 for short, medium, long). That matches how the data behave: the noise in a delivery grows with distance, so the estimate should be shown as a range for long trips (for example 'about 45-55 min') and as a single number for short ones.

In plain words, a typical estimate is off by about 4.1 minutes (MAE) and the root-mean-square miss is 5.6 minutes. Limitations: the model is least reliable for the longest trips, where the unexplained variation is largest, and for orders whose distance had to be imputed. It also knows nothing about live traffic or restaurant backlogs beyond the average prep time, because the actual prep time is not available at order time.

## 9. Artefact

`models/eta_pipeline.joblib`, 0.00 MB (saved with `compress=3`), SHA-256 `4a169faf1378c162ff08fe9aa4d7839a3fb8073fea1064134e3fca14be44e83c`. It loads and predicts five test rows identically to the in-memory pipeline (asserted). A joblib/pickle file can execute arbitrary code when loaded, so a model file must never be loaded from an untrusted source.

