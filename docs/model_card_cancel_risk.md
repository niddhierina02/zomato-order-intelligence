# Model card: cancellation-risk model

**Model:** (e) XGBoost, scale_pos_weight pipeline (`models/cancel_pipeline.joblib`, SHA-256 `f05e3d1a2b46f2e9456d147d5c9afbb829183925ed207d312a940abd5de58b48`), operating threshold **0.57** chosen by business cost (`models/cancel_threshold.json`). A PyTorch MLP challenger exists (`models/cancel_mlp.pt`) but is not served.

## Intended use
Rank orders at order time by cancellation risk so that operations can send a proactive confirmation or, for the riskiest, call the customer. A flag triggers a low-cost action; it must not be used to refuse service, change prices or penalise customers.

## Training data
`data/train.csv`, 9,568 synthetic orders, 6.5% cancelled. Leak-free features only: `refund_issued` and `delivery_time_min` are excluded because they are recorded after the outcome (with them a test ROC-AUC near 1.0 appears, which is the leak).

## Metrics (test set, scored once)
PR-AUC 0.322 against a no-skill value of 0.066; ROC-AUC 0.794.

| threshold | TN | FP | FN | TP | precision | recall | f1 | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|
| chosen threshold 0.57 | 1867 | 368 | 60 | 97 | 0.2086 | 0.6178 | 0.3119 | 5317.7258 |
| default 0.5 | 1750 | 485 | 49 | 108 | 0.1821 | 0.6879 | 0.2880 | 5499.5819 |

Cost is INR per 1,000 orders with INR 120 per missed cancellation and INR 15 per unnecessary confirmation. By city (at the chosen threshold):

| city | orders | actual cancellations | selection rate | TPR (recall) | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1950 | 0.6061 | 0.1670 | 0.1980 |
| Delhi | 450 | 25 | 0.1689 | 0.6000 | 0.1435 | 0.1974 |
| Hyderabad | 426 | 29 | 0.1808 | 0.6552 | 0.1461 | 0.2468 |
| Mumbai | 525 | 29 | 0.2286 | 0.6552 | 0.2036 | 0.1583 |
| Pune | 473 | 41 | 0.1924 | 0.5854 | 0.1551 | 0.2637 |

## Limitations
Precision is low (about 21% of flagged orders really cancel) because the event is rare and only moderately predictable from order-time data; it is useful for ranking and for cheap actions, not for confident individual decisions. Scores are not calibrated probabilities (the model was trained with a positive-class weight). Per-city positive counts are small, so city-level figures are noisy.

## Ethical considerations
Cash-on-delivery and heavy-rain orders are scored as riskier; the model must not become a reason to refuse cash customers. Fairness across cities is reported in `reports/partE_serving_and_responsible_ai.md` (selection ratio 0.74). A human decision remains in the loop for the high-risk band.
