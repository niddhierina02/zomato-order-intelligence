# Model card: delivery-time (ETA) model

**Model:** `Lasso` regression pipeline (`models/eta_pipeline.joblib`, SHA-256 `4a169faf1378c162ff08fe9aa4d7839a3fb8073fea1064134e3fca14be44e83c`), `build_features` as its first step.

## Intended use
Show the customer an estimated delivery time in minutes when an order is placed. Not for rider performance review, pay or any decision about an individual rider or restaurant.

## Training data
`data/train.csv`: 9,568 synthetic orders (1 Jan to 30 Apr 2026, five cities), cleaned in Part A. Features are order-time only: distance, rider load, weather, hour, restaurant attributes and frequency, basket, payment mode, promo, city. The measured prep time of the order is deliberately excluded because it is not known at order time (see the leakage register in `reports/partB_eta_model.md`). All data are synthetic.

## Metrics (test set, 2,392 orders, scored once)
RMSE **5.58 min**, MAE 4.15 min, R-squared 0.857. Baseline (training mean) RMSE 14.75 min, so RMSE is 62.2% lower (target: 30%).

By city (RMSE, min):

| city | orders | rmse |
|---|---|---|
| Bengaluru | 518 | 5.2795 |
| Delhi | 450 | 5.4791 |
| Hyderabad | 426 | 5.4333 |
| Mumbai | 525 | 5.4211 |
| Pune | 473 | 6.2583 |

By distance band (cut points 2 and 5 km):

| band | orders | rmse | res_std |
|---|---|---|---|
| short (<=2 km) | 540 | 4.1866 | 4.1882 |
| medium (2-5 km) | 1075 | 4.7828 | 4.7843 |
| long (>5 km) | 686 | 5.6836 | 5.6857 |
| distance missing | 91 | 14.1662 | 14.1618 |

## Limitations
Errors grow with distance and are largest when the distance is missing and has to be imputed. The model has no live traffic, restaurant backlog or rider-position information, and the data are synthetic, so real-world accuracy is unknown. It assumes the weather feed and rider-load value are available at the moment of prediction.

## Ethical considerations
An optimistic ETA erodes customer trust and an over-cautious one loses orders; showing a range for long distances is recommended. The model uses no personal attributes. Because it feeds customer expectations, its error by city and by distance band should be monitored, not only its overall error.
