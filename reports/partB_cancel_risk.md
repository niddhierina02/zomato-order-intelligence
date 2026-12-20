# Part B, Stage 2: cancellation-risk classifier

## 1. Framing and imbalance

Only about 6.5% of orders are cancelled, so a model that always says "not cancelled" is right 93.4% of the time but catches no cancellations. Accuracy alone is therefore misleading. A missed cancellation costs INR 120 and a false alarm costs INR 15, so I picked the cut-off by cost. The best cut-off is 0.57, which costs INR 5,318 per 1,000 orders, compared with INR 5,500 at 0.5.

class = `cancelled == 1`. Training: 626 positives out of 9,568 (0.0654). Test: 157 out of 2,392 (0.0656).

- A dummy that always says 'not cancelled' has **accuracy 0.9344** on the test set.
- A no-skill classifier has a precision-recall AUC equal to the positive rate, **0.0656**.

Accuracy rewards the model for ignoring the minority class, and ROC-AUC is dominated by the huge pool of true negatives, so both look good even when few cancellations are caught. Precision-recall AUC only looks at the positives and at how clean the flagged set is, which is the thing operations will pay for.

## 2. Leakage audit

Two columns, refund_issued and delivery_time_min, are only filled in after the order is finished. A model that sees them scores 0.998, which looks perfect, because they give away the answer. Without them the honest score is 0.807. I removed both columns, so the model only uses information available when the order is placed. This is called avoiding data leakage.

| column | decision and reason |
|---|---|
| refund_issued | recorded after the order outcome; it equals 1 for every cancelled order, so it spells out the label |
| delivery_time_min | the realised delivery time exists only after the order was delivered (or abandoned); it is a Stage 1 target, not an order-time input |
| cancelled | the target |
| prep_time_min | same decision as Stage 1: the measured kitchen time of this order is not known at order time (restaurant avg_prep_min is used instead) |
| rider_load | kept, as in Stage 1: known once the rider is matched, which happens at order time; revisit if matching happens later |
| order_id, customer_id, restaurant_id, order_ts, is_value_outlier | identifiers or replaced by engineered features, as in the Stage 1 register |

## 3. Logistic regression at the default threshold

| model | TN | FP | FN | TP | precision | recall | f1 |
|---|---|---|---|---|---|---|---|
| LR default | 2228 | 7 | 144 | 13 | 0.6500 | 0.0828 | 0.1469 |
| LR class_weight=balanced | 1652 | 583 | 41 | 116 | 0.1660 | 0.7389 | 0.2710 |

Class predictions versus probabilities for five test orders (the three riskiest, one in the middle, one at the bottom):

| test row | actual | class prediction | predicted probability |
|---|---|---|---|
| 373 | 1 | 1 | 0.8411 |
| 911 | 1 | 1 | 0.8097 |
| 2138 | 1 | 1 | 0.7602 |
| 240 | 0 | 0 | 0.0362 |
| 892 | 0 | 0 | 0.0001 |

The probabilities are well below 0.5 for almost every order, which is why the default-threshold model flags so few. Precision, recall and F1 from the confusion-matrix cells by hand (0.6500, 0.0828, 0.1469) equal the library values; the assertions pass. Class weights push many more orders over 0.5: recall rises and precision falls.

## 4. Five approaches in stratified 5-fold CV

Same folds for every approach (`StratifiedKFold(5, shuffle=True, random_state=42)`). SMOTE sits inside an `imblearn.pipeline.Pipeline` after the preprocessing, so it is applied to each training fold only and never to the validation fold or the test set. (SMOTE interpolates the one-hot columns too, so synthetic rows can have fractional dummies; I kept plain SMOTE for simplicity.)

| approach | precision | recall | f1 | pr_auc | pr_auc_fold_sd | roc_auc |
|---|---|---|---|---|---|---|
| (a) LR default | 0.5270 | 0.0575 | 0.1032 | 0.2596 | 0.0329 | 0.7788 |
| (b) LR class weights | 0.1529 | 0.6854 | 0.2499 | 0.2513 | 0.0320 | 0.7769 |
| (c) LR + SMOTE (inside folds) | 0.1507 | 0.6790 | 0.2466 | 0.2510 | 0.0318 | 0.7741 |
| (d) Random forest, class weights | 0.3884 | 0.1742 | 0.2398 | 0.2521 | 0.0298 | 0.7711 |
| (e) XGBoost, scale_pos_weight | 0.1711 | 0.6486 | 0.2707 | 0.2712 | 0.0300 | 0.7803 |

Best by mean CV precision-recall AUC: **(e) XGBoost, scale_pos_weight** (0.2712). The gap to the runner-up ((a) LR default, 0.2596) is 0.0117, smaller than one fold standard deviation (0.0300), so this is a near-tie; I still follow the stated criterion.

## 5. Decision tree and pruning

| tree | train PR-AUC | test PR-AUC | gap |
|---|---|---|---|
| unpruned (depth 21, 749 leaves) | 1.0000 | 0.0857 | 0.9143 |
| pruned (max_depth=5, min_samples_leaf=50; CV PR-AUC 0.1839) | 0.2317 | 0.2151 | 0.0166 |

Pruning shrinks the train-test gap from 0.914 to 0.017. Root Gini by hand = 1 - (p^2 + (1-p)^2) = 0.1222916096; the library gives 0.1222916096; the assertion (tolerance 1e-9) passes.

Rules of the pruned tree:

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- dist_x_rain <= 1.33
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- dist_x_rain >  1.33
|   |   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- distance_km <= 1.02
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- distance_km >  1.02
|   |   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- promo_used <= 0.44
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- promo_used >  0.44
|   |   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- distance_km <= 0.05
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- distance_km >  0.05
|   |   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- rider_load <= -0.35
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- rider_load >  -0.35
|   |   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- rider_load <= 0.36
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- rider_load >  0.36
|   |   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- class: 0
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- price_tier <= -0.56
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- price_tier >  -0.56
|   |   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- hour_sin <= -0.47
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- hour_sin >  -0.47
|   |   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- hour_cos >  -1.08
|   |   |   |   |--- items <= 0.22
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- items >  0.22
|   |   |   |   |   |--- class: 0
```

## 6. Threshold chosen by business cost

A missed cancellation costs INR 120 and an unnecessary confirmation call INR 15. Using the out-of-fold probabilities of (e) XGBoost, scale_pos_weight on the training set, I swept thresholds from 0.05 to 0.95 in steps of 0.01 (full table in `experiments/cancel_threshold_sweep.csv`).

| threshold | cost_per_1000 | flagged_per_1000 | recall | precision |
|---|---|---|---|---|
| 0.0500 | 13592.1823 | 969.6906 | 0.9968 | 0.0673 |
| 0.1500 | 11075.9824 | 769.0217 | 0.9409 | 0.0800 |
| 0.2500 | 8656.9816 | 568.2483 | 0.8738 | 0.1006 |
| 0.3500 | 7020.2759 | 413.9841 | 0.7971 | 0.1260 |
| 0.4500 | 6239.5485 | 298.9130 | 0.6901 | 0.1510 |
| 0.5500 | 5766.0953 | 201.5050 | 0.5783 | 0.1878 |
| 0.6500 | 5820.9657 | 124.2684 | 0.4409 | 0.2321 |
| 0.7500 | 6093.7500 | 61.5594 | 0.3035 | 0.3226 |
| 0.8500 | 6979.5151 | 17.1405 | 0.1278 | 0.4878 |
| 0.9500 | 7815.1129 | 0.4181 | 0.0048 | 0.7500 |

Cheapest threshold: **0.57** (out-of-fold cost INR 5697 per 1,000 orders), saved to `models/cancel_threshold.json`. Applied once to the test set (cost in INR per 1,000 orders; flagging nothing would cost INR 7876):

| model | TN | FP | FN | TP | precision | recall | f1 | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|
| chosen threshold 0.57 | 1867 | 368 | 60 | 97 | 0.2086 | 0.6178 | 0.3119 | 5317.7258 |
| default 0.5 | 1750 | 485 | 49 | 108 | 0.1821 | 0.6879 | 0.2880 | 5499.5819 |

Test PR-AUC of the final model: 0.3216 (no-skill 0.0656); ROC-AUC 0.7938.

## 7. SHAP explanations (XGBoost)

Global importance, mean absolute SHAP value over the test set:

| rank | feature | mean |SHAP| (log-odds) |
|---|---|---|
| 1 | rider_load | 0.4740 |
| 2 | distance_km | 0.4414 |
| 3 | payment_mode_cod | 0.4198 |
| 4 | order_value_inr | 0.4076 |
| 5 | promo_used | 0.2276 |

Base value 0.0836 (log-odds). Local explanations; for each order base value + sum of SHAP values equals the raw margin to within 1e-4 (asserted):

| order | test row | base value | top-3 contributions | base + sum(SHAP) | model margin | probability |
|---|---|---|---|---|---|---|
| highest predicted risk | 2315 | 0.0836 | distance_km (+0.900); weather_heavy_rain (+0.717); payment_mode_cod (+0.550) | 3.0686 | 3.0686 | 0.956 |
| near the median | 329 | 0.0836 | promo_used (-0.477); payment_mode_cod (-0.406); distance_km (-0.393) | -0.8948 | -0.8948 | 0.290 |
| lowest predicted risk | 1431 | 0.0836 | rider_load (-1.108); avg_prep_min (-0.952); promo_used (-0.623) | -4.3103 | -4.3103 | 0.013 |

Order highest predicted risk: model risk 95.6% (raw boosted score, not calibrated). Pushing the risk up: a long delivery distance, heavy rain, cash on delivery.

Order near the median: model risk 29.0% (raw boosted score, not calibrated). Pulling it down: a promo code, cash on delivery, a long delivery distance.

Order lowest predicted risk: model risk 1.3% (raw boosted score, not calibrated). Pulling it down: a busy rider, avg_prep_min, a promo code.

## 8. Artefacts

`models/cancel_pipeline.joblib` (0.05 MB, SHA-256 `f05e3d1a2b46f2e9456d147d5c9afbb829183925ed207d312a940abd5de58b48`, `build_features` is its first step) and `models/cancel_threshold.json`.

