# Part C: customer segmentation, anomaly detection and recommendation

## 1. K-Means on the four behavioural columns

The four columns of `customers.csv` were standardised (zero mean, unit variance), then K-Means was run with 10 initialisations and seed 42 for K = 2 to 7. WSS is the within-cluster sum of squares (`inertia_`). The Dunn index is the smallest distance between two points that sit in different clusters divided by the largest distance between two points of the same cluster, computed from the full 1,800 x 1,800 distance matrix.

| K | WSS | Dunn | WSS drop vs K-1 |
|---|---|---|---|
| 2.0000 | 3587.0425 | 0.1740 |  |
| 3.0000 | 900.6426 | 0.3342 | 2686.3999 |
| 4.0000 | 811.7905 | 0.0108 | 88.8521 |
| 5.0000 | 741.7513 | 0.0138 | 70.0392 |
| 6.0000 | 702.1487 | 0.0282 | 39.6027 |
| 7.0000 | 667.2131 | 0.0282 | 34.9356 |

Reading the elbow: WSS falls by 2686 from K = 2 to 3 but only by 89 from K = 3 to 4, and the later steps are smaller still, so the bend is at **K = 3**. The Dunn index agrees: it peaks at K = 3 (0.334) and collapses at K = 4 (0.011), which means that beyond three clusters some pair of clusters touches. Both columns point to K = 3, and three segments are also few enough for the business to act on.

## 2. Segment profiles and PCA

Unscaled means per segment:

| segment name | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended action |
|---|---|---|---|---|---|---|
| Late-night big spenders | 338 | 5.0800 | 647.2700 | 0.1500 | 0.4000 | Keep late-night riders and kitchens staffed and pre-position riders after 11 pm; offer premium-restaurant bundles rather than discounts. |
| Occasional low spenders | 842 | 3.0600 | 280.6200 | 0.1000 | 0.0500 | Run a low-cost reactivation nudge (first-order-of-the-week offer on small baskets); do not spend heavy promo budget here. |
| Promo-driven regulars | 620 | 9.0100 | 421.3100 | 0.4500 | 0.1000 | Move them from blanket coupons to a loyalty or subscription plan with free delivery, so the discount budget buys frequency, not just a cheaper basket. |

PCA on the four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The ratios sum to 1.000000. 3 components are needed to keep 95% of the variance. Centroids in the first two components:

| segment name | PC1 | PC2 |
|---|---|---|
| Late-night big spenders | 1.4340 | 2.2305 |
| Occasional low spenders | -1.5106 | 0.0398 |
| Promo-driven regulars | 1.2697 | -1.2700 |

PCA is linear and variance-driven, so each component is a blend of the four columns with no business meaning of its own, and with only four inputs there is little to compress. The 2D view keeps 93.9% of the variance, just short of the 95% mark that needs 3 components, so a two-axis picture hides part of the structure.

## 3. Abnormal baskets

Data: the cleaned training and test orders together (11,960 rows), missing numeric values replaced by the median. `anomaly_truth.csv` lists 120 injected orders; 120 of them are still present after cleaning (none was removed by the impossible-value step), so recall is measured against those 120.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| z-score |z| > 3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR fences | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

Isolation forest sensitivity (same five features, seed 42):

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Which method to deploy.** 
I would deploy the z-score |z| > 3 rule: it has the best F1 (1.00) in my table, with precision 1.00 and recall 1.00. A z-score rule fails when the data are strongly skewed or when many extreme values inflate the mean and standard deviation and so hide each other (masking). Order value is clearly skewed here (skewness 10.58 on the training set), but the injected baskets are a small share and sit far out, so masking is mild: the z rule still catches 120 of 120, and the IQR rule, which does not depend on the mean, catches 120. The isolation forest should be re-checked whenever the real anomaly rate drifts from its contamination setting.

## 4. Item-based collaborative filtering

`interactions.csv`: 19,694 ratings from 2,996 users on 80 restaurants; the full matrix has 240,000 cells, so sparsity is **0.9179**. 20% of the ratings (3,939) were held out at random (seed 42). Similarities and user means are fitted on the remaining 15,755 ratings only.

Method: each user's ratings are centred on that user's own training mean; item-item cosine similarity is computed between the centred restaurant columns, with an unrated entry counted as 0. For user u and restaurant i the neighbours are the restaurants u rated in training that have positive similarity to i; the 10 most similar are kept (ties go to the smaller restaurant_id). The prediction is u's mean plus sum(similarity x u's centred rating) divided by sum(|similarity|). With no positive-similarity neighbour the prediction is u's mean; a user with no training rating gets the global training mean.

| model | test RMSE |
|---|---|
| global-mean predictor | 1.1759 |
| item-based CF | 0.9958 |

Item-based CF is lower (0.996 against 1.176). With 92% of the matrix empty, the global mean ignores who the user is; centring on the user's own mean and borrowing from similar restaurants the user did rate recovers part of the taste signal even from very few ratings per user (about 6.6 on average). It is not dramatically lower because many users have too few ratings for the neighbourhood to help.

Top-5 lists after refitting on all ratings (restaurants the user already rated anywhere in interactions.csv are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):

| user | rank | restaurant_id | cuisine | predicted rating |
|---|---|---|---|---|
| 1 | 1 | 71 | Chinese | 2.469076 |
| 1 | 2 | 58 | Chinese | 2.343936 |
| 1 | 3 | 56 | Biryani | 2.288605 |
| 1 | 4 | 46 | Biryani | 2.282392 |
| 1 | 5 | 6 | Chinese | 2.278685 |
| 2 | 1 | 42 | Biryani | 4.781524 |
| 2 | 2 | 68 | Biryani | 4.723649 |
| 2 | 3 | 10 | Chinese | 4.698831 |
| 2 | 4 | 8 | Chinese | 4.680101 |
| 2 | 5 | 59 | Biryani | 4.644614 |
| 3 | 1 | 1 | Desserts | 4.000000 |
| 3 | 2 | 11 | Pizza | 4.000000 |
| 3 | 3 | 12 | Pizza | 4.000000 |
| 3 | 4 | 13 | Pizza | 4.000000 |
| 3 | 5 | 14 | Desserts | 4.000000 |

User 3 has only 3 ratings, so most predictions equal the user's mean and the tie-break rule decides the list.

