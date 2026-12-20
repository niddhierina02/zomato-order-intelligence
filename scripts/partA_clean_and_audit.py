"""Part A: clean, split, impute, audit, and test the first business questions.
Run: PYTHONPATH=. python scripts/partA_clean_and_audit.py"""
import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import (CITIES, check_cleaned, clean_orders, flag_outliers,
                          impute_train_test, load_raw, split_orders)
from src.utils import md_table, seed_all

seed_all()
raw = load_raw()
log = []
clean = clean_orders(raw, log)
check_cleaned(clean)
print("assertions passed; cleaned rows:", len(clean))

train, test = split_orders(clean)
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
train, test, fences = flag_outliers(train, test)
n_out_tr, n_out_te = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
out_fmt = "%Y-%m-%d %H:%M"
for name, d in (("train", train), ("test", test)):
    d.assign(order_ts=d["order_ts"].dt.strftime(out_fmt)).to_csv(f"data/{name}.csv", index=False)
tr_i, te_i, imp = impute_train_test(train, test)
for name, d in (("train_imputed", tr_i), ("test_imputed", te_i)):
    d.assign(order_ts=d["order_ts"].dt.strftime(out_fmt)).to_csv(f"data/{name}.csv", index=False)
print(f"train {len(train)} rows, test {len(test)} rows; outliers flagged train={n_out_tr} test={n_out_te}")

# imputation row for the log (appended to the same table)
log.append({"step": "5 flag IQR outliers (rows kept)", "rows": len(clean), "missing": int(clean[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())})
log.append({"step": "6 impute (train medians / mode)", "rows": len(tr_i) + len(te_i), "missing": 0})
logdf = pd.DataFrame(log)

# ---- task 5: merge, pandas tables ----
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])
m = tr_i.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] != "left_only").all() and (m["_merge_customer"] != "left_only").all()
t_city_w = (m.groupby(["city", "weather"]).agg(mean_eta=("delivery_time_min", "mean"),
            orders=("order_id", "count"), cancel_rate=("cancelled", "mean")).reset_index())
t_late = (m.assign(late=m.delivery_time_min > 60).groupby("city")["late"].mean() * 100)

# ---- task 6: numpy ----
eta = tr_i["delivery_time_min"].to_numpy()
cty = tr_i["city"].to_numpy()
wea = tr_i["weather"].to_numpy()
weathers = ["clear", "rain", "heavy_rain"]
np_late = np.array([(eta[cty == c] > 60).mean() * 100 for c in CITIES])
np_mat = np.array([[eta[(cty == c) & (wea == w)].mean() for w in weathers] for c in CITIES])
pd_late = t_late.reindex(CITIES).to_numpy()
pd_mat = t_city_w.pivot(index="city", columns="weather", values="mean_eta").reindex(index=CITIES, columns=weathers).to_numpy()
d1, d2 = np.abs(np_late - pd_late).max(), np.abs(np_mat - pd_mat).max()
assert d1 < 1e-6 and d2 < 1e-6
print(f"numpy vs pandas max abs diff: per-city pct {d1:.2e}, 5x3 matrix {d2:.2e}")

# ---- task 7: EDA (training set only) ----
sk = pd.DataFrame({
    "variable": ["delivery_time_min", "order_value_inr"],
    "skew_raw": [stats.skew(tr_i.delivery_time_min), stats.skew(tr_i.order_value_inr)],
    "skew_log1p": [stats.skew(np.log1p(tr_i.delivery_time_min)), stats.skew(np.log1p(tr_i.order_value_inr))]})
numc = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
corr = tr_i[numc + ["delivery_time_min"]].corr()["delivery_time_min"].drop("delivery_time_min")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
top3df = pd.DataFrame({"feature": top3.index, "pearson_r": top3.values})

nraw = len(raw)
dup = int(raw.duplicated().sum())
city_raw = raw["city"].astype(str)
n_city = int((city_raw != city_raw.str.strip().str.title().replace({"Bangalore": "Bengaluru"})).sum())
n_txt = int(raw["order_value_inr"].astype(str).str.startswith("INR").sum())
n_fmt = int(raw["order_ts"].astype(str).str.contains("/").sum())
n_na = int((raw["weather"] == "NA").sum())
n_miss = int(raw[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
n_zero = int((raw["items"] == 0).sum())
n_neg = int((raw["distance_km"] < 0).sum())
n_outside = int(((clean.order_ts < "2026-01-01") | (clean.order_ts > "2026-04-30 23:59") | (clean.order_ts > pd.Timestamp("2026-12-20"))).sum())
dq = pd.DataFrame([
    ["accuracy", f"{n_zero} orders with items = 0 and {n_neg} with distance_km = -1", n_zero + n_neg, "step 4"],
    ["completeness", f"{n_miss} blank numeric cells plus {n_na} weather values stored as the text NA", n_miss + n_na, "step 2 (NA to missing); the rest handled by train-only imputation"],
    ["consistency", f"{n_fmt} timestamps in day-first format, {n_city} city strings with wrong case, spaces or Bangalore, {n_txt} order values stored as text", n_fmt + n_city + n_txt, "steps 2 and 3"],
    ["timeliness", "timestamps outside 1 Jan to 30 Apr 2026 or in the future: none found", n_outside, "no fix needed"],
], columns=["dimension", "defect found", "rows affected", "fixed by"])

# ---- task 8: hypothesis tests ----
rs = np.random.RandomState(42)
clear = tr_i.loc[tr_i.weather == "clear", "delivery_time_min"].sample(500, random_state=42).to_numpy()
rain = tr_i.loc[tr_i.weather == "rain", "delivery_time_min"].sample(500, random_state=42).to_numpy()
sh_c, sh_r = stats.shapiro(clear), stats.shapiro(rain)
normal = sh_c.pvalue > 0.05 and sh_r.pvalue > 0.05
if normal:
    t1_name = "independent two-sample t-test (Welch)"
    t1 = stats.ttest_ind(tr_i.loc[tr_i.weather == "clear", "delivery_time_min"],
                         tr_i.loc[tr_i.weather == "rain", "delivery_time_min"], equal_var=False)
else:
    t1_name = "Mann-Whitney U"
    t1 = stats.mannwhitneyu(tr_i.loc[tr_i.weather == "clear", "delivery_time_min"],
                            tr_i.loc[tr_i.weather == "rain", "delivery_time_min"], alternative="two-sided")
groups = [tr_i.loc[tr_i.city == c, "delivery_time_min"].to_numpy() for c in CITIES]
anova = stats.f_oneway(*groups)
kw = stats.kruskal(*groups)
use_kw = not normal
t2_name, t2 = ("Kruskal-Wallis", kw) if use_kw else ("one-way ANOVA", anova)
ct = pd.crosstab(tr_i.payment_mode, tr_i.cancelled)
chi2, p_chi, dof, expc = stats.chi2_contingency(ct)
expd = pd.DataFrame(expc, index=ct.index, columns=ct.columns)
x = tr_i.delivery_time_min.to_numpy()
mean, s, n = x.mean(), x.std(ddof=1), len(x)
ci = (mean - 1.96 * s / np.sqrt(n), mean + 1.96 * s / np.sqrt(n))

def dec(p): return "reject H0" if p < 0.05 else "fail to reject H0"
means_cw = tr_i.groupby("weather").delivery_time_min.mean()

# ---- report ----
R = []
R.append("# Part A: data foundation and statistical audit\n")
R.append("All numbers below are printed by `scripts/partA_clean_and_audit.py`. The split is made first; every "
         "fence, median, mode, skewness, correlation and test statistic after that point is computed from the "
         "training set only. The test files are transformed with training values and are not looked at otherwise.\n")
R.append("## 1. Cleaning log\n")
R.append("Missing cells means the total of missing values across distance_km, prep_time_min, rider_load and weather. "
         "Steps 5 and 6 are the outlier flag and the imputation from task 4; the row count for step 6 is train plus test.\n")
R.append(md_table(logdf.rename(columns={"missing": "missing cells"})))
R.append(f"\nThe 400 duplicates leave at step 1, the missing count jumps by {log[2]['missing']-log[1]['missing']} at step 2 "
         f"because the text NA becomes a real missing value, and step 4 removes {log[3]['rows']-log[4]['rows']} impossible rows. "
         f"The cleaned table has **{len(clean):,} rows**. All assertions in `check_cleaned` pass.\n")
R.append("## 2. Split, outlier flag and imputation\n")
R.append(f"Stratified 80/20 split on `cancelled` with seed 42 gives {len(train):,} training and {len(test):,} test orders "
         f"(cancellation rate {train.cancelled.mean():.4f} and {test.cancelled.mean():.4f}). "
         f"IQR fences on order_value_inr from the training set: Q1 = {fences['q1']:.0f}, Q3 = {fences['q3']:.0f}, "
         f"fences = [{fences['lo']:.0f}, {fences['hi']:.0f}]. Flagged: **{n_out_tr}** training rows and **{n_out_te}** test rows. "
         "They are kept, because Part C needs the extreme baskets.\n")
R.append(f"Imputation values (training only): medians distance_km {imp['medians']['distance_km']:.2f}, prep_time_min "
         f"{imp['medians']['prep_time_min']:.1f}, rider_load {imp['medians']['rider_load']:.0f}; weather mode `{imp['weather_mode']}`. "
         "Zero missing values remain in `train_imputed.csv` and `test_imputed.csv`, which is asserted in code. "
         "`train.csv` and `test.csv` keep their gaps so that the Part B pipelines can impute inside cross-validation.\n")
R.append("## 3. Merge check and group tables\n")
R.append("The imputed training set was left-joined to restaurants (indicator `_merge_restaurant`) and to customers with "
         "`city` dropped from the customer side (indicator `_merge_customer`). No row was `left_only` in either.\n")
R.append("Mean delivery time, order count and cancellation rate by city and weather:\n")
R.append(md_table(t_city_w.rename(columns={"mean_eta": "mean delivery (min)", "cancel_rate": "cancel rate"})))
R.append("\nShare of orders above 60 minutes, by city:\n")
R.append(md_table(pd.DataFrame({"city": CITIES, "pct_above_60": pd_late}), "{:.3f}"))
R.append("\n## 4. The same two tables with NumPy\n")
R.append("Boolean masks over arrays, no row loops. The per-city percentages and the 5 by 3 city-by-weather matrix of means "
         f"match pandas. Maximum absolute difference: {d1:.2e} (percentages) and {d2:.2e} (matrix), both well under 1e-6.\n")
R.append(md_table(pd.DataFrame(np_mat, index=CITIES, columns=weathers).round(3), "{:.3f}", index=True).replace("| index |", "| city |"))
R.append("\n## 5. Exploratory analysis (training set)\n")
R.append("Skewness before and after a log1p transform:\n")
R.append(md_table(sk))
R.append("\nThe three features most correlated with delivery time:\n")
R.append(md_table(top3df))
R.append("\nData-quality audit:\n")
R.append(md_table(dq))
R.append("\n## 6. Hypothesis tests (training set, alpha = 0.05)\n")
R.append("### Test 1: clear versus rain weather\n")
R.append(f"Normality first. Shapiro-Wilk on 500 random orders per group: clear W = {sh_c.statistic:.4f}, p = {sh_c.pvalue:.3g}; "
         f"rain W = {sh_r.statistic:.4f}, p = {sh_r.pvalue:.3g}. "
         + ("Both samples look normal, so a two-sample t-test (Welch) is used." if normal else
            "At least one sample departs from normality, so the rank-based Mann-Whitney U test is used instead of a t-test; with this sample size it is the safer choice and it does not rely on a bell-shaped distribution.") + "\n")
R.append(f"- H0: delivery times in clear and rain weather have the same distribution (location).\n- H1: they differ.\n"
         f"- Test: {t1_name}; statistic = {t1.statistic:.4g}; p-value = {t1.pvalue:.3g}; alpha = 0.05.\n"
         f"- Mean delivery time: clear {means_cw['clear']:.1f} min, rain {means_cw['rain']:.1f} min.\n"
         f"- Decision: {dec(t1.pvalue)}; "
         + ("rain orders really do take longer, so the estimate must include weather." if t1.pvalue < 0.05 else "no evidence that rain changes delivery time.") + "\n")
R.append("Type I error for this test: concluding rain slows deliveries when it does not (we would add a weather surcharge to the ETA for nothing). "
         "Type II error: missing a real rain effect, so customers get estimates that are too optimistic on rainy days.\n")
R.append("### Test 2: delivery time across the five cities\n")
R.append(f"Because the normality check in test 1 {'did not' if normal else 'did'} raise a concern, "
         f"{t2_name} is the primary test (the other one is shown for reference).\n")
R.append(f"- H0: mean (or distribution of) delivery time is the same in all five cities.\n- H1: at least one city differs.\n"
         f"- {t2_name}: statistic = {t2.statistic:.4g}; p-value = {t2.pvalue:.3g}; alpha = 0.05.\n"
         f"- Reference: ANOVA F = {anova.statistic:.4g} (p = {anova.pvalue:.3g}); Kruskal-Wallis H = {kw.statistic:.4g} (p = {kw.pvalue:.3g}).\n"
         f"- Decision: {dec(t2.pvalue)}; "
         + ("cities differ, so city-specific ETA behaviour should be checked." if t2.pvalue < 0.05 else "no city effect that the data can show, so a single national ETA model is defensible and no city-level tuning is needed.") + "\n")
R.append("### Test 3: payment mode and cancellation (chi-square)\n")
R.append("Observed counts:\n")
R.append(md_table(ct.reset_index()))
R.append("\nExpected counts under independence:\n")
R.append(md_table(expd.round(2).reset_index()))
R.append(f"\n- H0: payment_mode and cancelled are independent.\n- H1: they are associated.\n"
         f"- chi-square = {chi2:.3f}, degrees of freedom = {dof}, p-value = {p_chi:.3g}; alpha = 0.05.\n"
         f"- Decision: {dec(p_chi)}; "
         + ("cancellation rates differ by payment mode, which is why payment is a candidate risk feature." if p_chi < 0.05 else "no association is visible.") + "\n")
R.append("A significant association is not causation: cash-on-delivery customers may also order from farther away or at different hours, "
         "and any of those could be what drives cancellations.\n")
R.append("### Test 4: confidence interval for mean delivery time\n")
R.append(f"n = {n:,}, mean = {mean:.3f}, s = {s:.3f}. 95% CI = mean +/- 1.96 s / sqrt(n) = **[{ci[0]:.3f}, {ci[1]:.3f}]** minutes.\n")
R.append("Correct reading: if we repeated the sampling many times and built an interval each time, about 95% of those intervals would contain the true mean; it does not say there is a 95% chance this particular interval does.\n")
open("reports/partA_data_audit.md", "w").write("\n".join(R) + "\n")
print("wrote reports/partA_data_audit.md")
print(logdf.to_string(index=False))
print("test1", t1_name, t1.pvalue, "| test2", t2_name, t2.pvalue, "| chi2 p", p_chi)
