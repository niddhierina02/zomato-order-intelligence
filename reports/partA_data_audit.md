# Part A: data foundation and statistical audit

All the numbers come from the code  `scripts/partA_clean_and_audit.py`. We split the data into training and test first, and we only use the training part to work out the statistics. The test data is kept aside. I only use it at the end to check the results.
## 1. Cleaning log

Missing cells means the total of missing values across distance_km, prep_time_min, rider_load and weather. Steps 5 and 6 are the outlier flag and the imputation from task 4; the row count for step 6 is train plus test.

| step | rows | missing cells |
|---|---|---|
| 0 raw file | 12400 | 1245 |
| 1 drop exact duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 fix types | 12000 | 1440 |
| 4 drop impossible rows | 11960 | 1437 |
| 5 flag IQR outliers (rows kept) | 11960 | 1437 |
| 6 impute (train medians / mode) | 11960 | 0 |

The 400 duplicates leave at step 1, the missing count jumps by 240 at step 2 because the text NA becomes a real missing value, and step 4 removes 40 impossible rows. The cleaned table has **11,960 rows**. All assertions in `check_cleaned` pass.

## 2. Split, outlier flag and imputation

I split the 11,960 clean orders into two groups. 9,568 orders are for training, and the model learns from them. 2,392 orders are for testing, and I keep them aside to check the model at the end. In both groups about 6.5% of the orders were cancelled, so the two groups are fair. Some orders had a very high value. I used the IQR rule, which put the upper limit at 2,059. Orders above it were flagged: 124 in training and 30 in testing. I kept them because Part C needs the big orders.

Imputation values (training only): medians distance_km 3.56, prep_time_min 18.2, rider_load 2; weather mode `clear`. Zero missing values remain in `train_imputed.csv` and `test_imputed.csv`, which is asserted in code. `train.csv` and `test.csv` keep their gaps so that the Part B pipelines can impute inside cross-validation.

## 3. Merge check and group tables

I joined the orders with the restaurant and customer tables, and every order found its match, so no row was lost. In Bengaluru, a delivery takes about 51.7 minutes in clear weather and 65.6 minutes in heavy rain. The cancel rate also goes up, from 5.9% to 16.4%. Delhi shows the same pattern. So bad weather is one reason for late and cancelled orders.
Mean delivery time, order count and cancellation rate by city and weather:

| city | weather | mean delivery (min) | orders | cancel rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

Share of orders above 60 minutes, by city:

| city | pct_above_60 |
|---|---|
| Bengaluru | 30.285 |
| Mumbai | 30.109 |
| Delhi | 30.720 |
| Hyderabad | 29.198 |
| Pune | 30.020 |

## 4. The same two tables with NumPy

Boolean masks over arrays, no row loops. The per-city percentages and the 5 by 3 city-by-weather matrix of means match pandas. Maximum absolute difference: 0.00e+00 (percentages) and 1.42e-14 (matrix), both well under 1e-6.

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.683 | 57.988 | 65.616 |
| Mumbai | 51.495 | 58.150 | 64.611 |
| Delhi | 51.388 | 57.213 | 64.714 |
| Hyderabad | 51.418 | 56.650 | 65.839 |
| Pune | 51.621 | 57.215 | 67.694 |

## 5. Exploratory analysis (training set)

Distance is the factor most linked to delivery time, with a correlation of 0.78. Prep time (0.37) and rider load (0.19) are weaker. Order value was very skewed because of a few large orders. A log transform brought the skew down from 10.58 to 0.67.:

| variable | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

The three features most correlated with delivery time:

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

Data-quality audit:

| dimension | defect found | rows affected | fixed by |
|---|---|---|---|
| accuracy | 25 orders with items = 0 and 15 with distance_km = -1 | 40 | step 4 |
| completeness | 1245 blank numeric cells plus 246 weather values stored as the text NA | 1491 | step 2 (NA to missing); the rest handled by train-only imputation |
| consistency | 2484 timestamps in day-first format, 1481 city strings with wrong case, spaces or Bangalore, 1254 order values stored as text | 5219 | steps 2 and 3 |
| timeliness | timestamps outside 1 Jan to 30 Apr 2026 or in the future: none found | 0 | no fix needed |

## 6. Hypothesis tests (training set, alpha = 0.05)

### Test 1: clear versus rain weather

I tested whether rain changes delivery time. On average a delivery takes 51.5 minutes in clear weather and 57.5 minutes in rain. The p-value is almost zero, much smaller than 0.05, so the difference is real. Rain slows deliveries, so weather must be in the model.
- H0: delivery times in clear and rain weather have the same distribution (location).
- H1: they differ.
- Test: Mann-Whitney U; statistic = 5.217e+06; p-value = 3.27e-65; alpha = 0.05.
- Mean delivery time: clear 51.5 min, rain 57.5 min.
- Decision: reject H0; rain orders really do take longer, so the estimate must include weather.

Type I error for this test: concluding rain slows deliveries when it does not (we would add a weather surcharge to the ETA for nothing). Type II error: missing a real rain effect, so customers get estimates that are too optimistic on rainy days.

### Test 2: delivery time across the five cities

Because the normality check in test 1 did raise a concern, Kruskal-Wallis is the primary test (the other one is shown for reference).

- H0: mean (or distribution of) delivery time is the same in all five cities.
- H1: at least one city differs.
- Kruskal-Wallis: statistic = 2.994; p-value = 0.559; alpha = 0.05.
- Reference: ANOVA F = 0.6622 (p = 0.618); Kruskal-Wallis H = 2.994 (p = 0.559).
- Decision: fail to reject H0; no city effect that the data can show, so a single national ETA model is defensible and no city-level tuning is needed.

### Test 3: payment mode and cancellation (chi-square)

I tested whether payment mode is linked to cancellation. Cash on delivery has the highest cancel rate, 13.6%, and UPI has the lowest, about 5.0%. The p-value is far below 0.05, so the link is real. This does not prove that cash causes cancellations, because cash customers may differ in other ways, like distance. But payment mode is a useful feature for predicting cancellations.
Observed counts:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected counts under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.2700 | 126.7300 |
| cod | 1701.8600 | 119.1400 |
| upi | 4577.5400 | 320.4600 |
| wallet | 852.3300 | 59.6700 |

- H0: payment_mode and cancelled are independent.
- H1: they are associated.
- chi-square = 182.225, degrees of freedom = 3, p-value = 2.92e-39; alpha = 0.05.
- Decision: reject H0; cancellation rates differ by payment mode, which is why payment is a candidate risk feature.

A significant association is not causation: cash-on-delivery customers may also order from farther away or at different hours, and any of those could be what drives cancellations.

### Test 4: confidence interval for mean delivery time

n = 9,568, mean = 53.917, s = 14.557. 95% CI = mean +/- 1.96 s / sqrt(n) = **[53.625, 54.208]** minutes.

Correct reading: if we repeated the sampling many times and built an interval each time, about 95% of those intervals would contain the true mean; it does not say there is a 95% chance this particular interval does.

