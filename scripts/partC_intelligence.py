"""Part C: customer segmentation, anomaly detection, item-based recommender.
Run: PYTHONPATH=. python scripts/partC_intelligence.py"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.cleaning import read_split
from src.utils import md_table, seed_all

seed_all()
R = ["# Part C: customer segmentation, anomaly detection and recommendation\n"]

# =====================  1. segmentation  =====================
cust = pd.read_csv("data/customers.csv")
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Z = StandardScaler().fit_transform(cust[FEATS])
D = cdist(Z, Z)

def dunn(labels):
    ks = np.unique(labels)
    inter = min(D[np.ix_(labels == a, labels == b)].min() for i, a in enumerate(ks) for b in ks[i + 1:])
    intra = max(D[np.ix_(labels == a, labels == a)].max() for a in ks)
    return inter / intra

rows, fits = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    fits[k] = km
    rows.append({"K": k, "WSS": km.inertia_, "Dunn": dunn(km.labels_)})
ktab = pd.DataFrame(rows)
ktab["WSS drop vs K-1"] = ktab.WSS.shift(1) - ktab.WSS
print(ktab.to_string(index=False))
K = 3
km = fits[K]
cust["segment"] = km.labels_
prof = cust.groupby("segment").agg(size=("customer_id", "count"), **{f: (f, "mean") for f in FEATS}).reset_index()
# name by what the segment does, not by the arbitrary label number
names = {}
names[int(prof.loc[prof.late_night_share.idxmax(), "segment"])] = "Late-night big spenders"
rest_ = prof[~prof.segment.isin(names)]
names[int(rest_.loc[rest_.promo_share.idxmax(), "segment"])] = "Promo-driven regulars"
names[int(prof.segment[~prof.segment.isin(names)].iloc[0])] = "Occasional low spenders"
actions = {
    "Late-night big spenders": "Keep late-night riders and kitchens staffed and pre-position riders after 11 pm; offer premium-restaurant bundles rather than discounts.",
    "Promo-driven regulars": "Move them from blanket coupons to a loyalty or subscription plan with free delivery, so the discount budget buys frequency, not just a cheaper basket.",
    "Occasional low spenders": "Run a low-cost reactivation nudge (first-order-of-the-week offer on small baskets); do not spend heavy promo budget here.",
}
prof.insert(1, "segment name", prof.segment.map(names))
prof["recommended action"] = prof["segment name"].map(actions)
prof_out = prof.drop(columns="segment").round(2)

pca = PCA(random_state=42).fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
cent = pca.transform(km.cluster_centers_)[:, :2]
cent_tbl = pd.DataFrame({"segment name": [names[i] for i in range(K)], "PC1": cent[:, 0], "PC2": cent[:, 1]})
evr_tbl = pd.DataFrame({"component": [f"PC{i+1}" for i in range(4)], "explained variance ratio": evr, "cumulative": np.cumsum(evr)})

R.append("## 1. K-Means on the four behavioural columns\n")
R.append("The four columns of `customers.csv` were standardised (zero mean, unit variance), then K-Means was run with 10 initialisations and seed 42 for K = 2 to 7. "
         "WSS is the within-cluster sum of squares (`inertia_`). The Dunn index is the smallest distance between two points that sit in different clusters divided by the "
         "largest distance between two points of the same cluster, computed from the full 1,800 x 1,800 distance matrix.\n")
R.append(md_table(ktab))
w2, w3, w4 = ktab.WSS[0], ktab.WSS[1], ktab.WSS[2]
R.append(f"\nReading the elbow: WSS falls by {w2-w3:.0f} from K = 2 to 3 but only by {w3-w4:.0f} from K = 3 to 4, and the later steps are smaller still, so the bend is at **K = 3**. "
         f"The Dunn index agrees: it peaks at K = 3 ({ktab.Dunn[1]:.3f}) and collapses at K = 4 ({ktab.Dunn[2]:.3f}), which means that beyond three clusters some pair of clusters touches. "
         "Both columns point to K = 3, and three segments are also few enough for the business to act on.\n")
R.append("## 2. Segment profiles and PCA\n")
R.append("Unscaled means per segment:\n")
R.append(md_table(prof_out))
R.append("\nPCA on the four standardised features:\n")
R.append(md_table(evr_tbl))
R.append(f"\nThe ratios sum to {evr.sum():.6f}. {n95} components are needed to keep 95% of the variance. Centroids in the first two components:\n")
R.append(md_table(cent_tbl))
R.append(f"\nPCA is linear and variance-driven, so each component is a blend of the four columns with no business meaning of its own, and with only four inputs there is little to compress. "
         f"The 2D view keeps {np.cumsum(evr)[1]*100:.1f}% of the variance, just short of the 95% mark that needs {n95} components, so a two-axis picture hides part of the structure.\n")

# =====================  2. anomaly detection  =====================
tr, te = read_split("data/train.csv"), read_split("data/test.csv")
orders = pd.concat([tr, te], ignore_index=True)
for c in ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]:
    orders[c] = orders[c].fillna(orders[c].median())
truth_all = set(pd.read_csv("data/anomaly_truth.csv").order_id)
truth = truth_all & set(orders.order_id)
v = orders.order_value_inr
z = (v - v.mean()) / v.std(ddof=0)
q1, q3 = v.quantile([0.25, 0.75]); iqr = q3 - q1
flag = {"z-score |z| > 3": (z.abs() > 3).to_numpy(),
        "IQR fences": ((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).to_numpy()}
IF_COLS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
def iforest(c):
    m = IsolationForest(contamination=c, random_state=42).fit(orders[IF_COLS])
    return m.predict(orders[IF_COLS]) == -1
flag["Isolation forest (0.01)"] = iforest(0.01)
is_truth = orders.order_id.isin(truth).to_numpy()
def score(name, f):
    tp = int((f & is_truth).sum()); fl = int(f.sum())
    p = tp / fl if fl else 0.0; r = tp / len(truth)
    return {"method": name, "flagged": fl, "true positives": tp, "precision": p, "recall": r, "F1": 2 * p * r / (p + r) if p + r else 0.0}
atab = pd.DataFrame([score(k, f) for k, f in flag.items()])
sens = pd.DataFrame([score(f"contamination {c}", iforest(c)) for c in (0.005, 0.01, 0.02)])
skew_v = stats.skew(tr.order_value_inr)
print(atab.to_string(index=False)); print(sens.to_string(index=False)); print("skew", skew_v)
R.append("## 3. Abnormal baskets\n")
R.append(f"Data: the cleaned training and test orders together ({len(orders):,} rows), missing numeric values replaced by the median. "
         f"`anomaly_truth.csv` lists 120 injected orders; {len(truth)} of them are still present after cleaning"
         + (" (none was removed by the impossible-value step)" if len(truth) == 120 else f" (the other {120-len(truth)} were removed in Part A step 4)")
         + f", so recall is measured against those {len(truth)}.\n")
R.append(md_table(atab))
R.append("\nIsolation forest sensitivity (same five features, seed 42):\n")
R.append(md_table(sens))
best = atab.sort_values("F1", ascending=False).iloc[0]
R.append("\n**Which method to deploy.** ")
dep = (f"I would deploy the {best['method']} rule: it has the best F1 ({best['F1']:.2f}) in my table, with precision {best['precision']:.2f} and recall {best['recall']:.2f}. "
       f"A z-score rule fails when the data are strongly skewed or when many extreme values inflate the mean and standard deviation and so hide each other (masking). "
       f"Order value is clearly skewed here (skewness {skew_v:.2f} on the training set), but the injected baskets are a small share and sit far out, "
       f"so masking is mild: the z rule still catches {int(atab.iloc[0]['true positives'])} of {len(truth)}, and the IQR rule, which does not depend on the mean, catches {int(atab.iloc[1]['true positives'])}. "
       "The isolation forest should be re-checked whenever the real anomaly rate drifts from its contamination setting.")
R.append(dep + "\n")
print("deployment words:", len(dep.split()))
assert len(dep.split()) <= 120, len(dep.split())

# =====================  3. item-based collaborative filtering  =====================
inter = pd.read_csv("data/interactions.csv")
rest = pd.read_csv("data/restaurants.csv")
U, I = 3000, 80
sparsity = 1 - len(inter) / (U * I)
rng = np.random.default_rng(42)
perm = rng.permutation(len(inter))
n_test = int(round(0.2 * len(inter)))
test_i, train_i = inter.iloc[perm[:n_test]].reset_index(drop=True), inter.iloc[perm[n_test:]].reset_index(drop=True)

def fit_cf(df):
    M = np.full((U, I), np.nan)
    M[df.user_id.to_numpy() - 1, df.restaurant_id.to_numpy() - 1] = df.rating.to_numpy()
    cnt = (~np.isnan(M)).sum(1)
    umean = np.where(cnt > 0, np.nansum(M, 1) / np.maximum(cnt, 1), np.nan)
    C = np.where(np.isnan(M), 0.0, M - umean[:, None])
    norm = np.sqrt((C ** 2).sum(0))
    S = (C.T @ C) / np.outer(norm, norm).clip(1e-12)
    S[np.outer(norm, norm) == 0] = 0.0
    np.fill_diagonal(S, 0.0)
    return M, umean, C, S, df.rating.mean()

def predict(u, i, M, umean, C, S, gmean):
    if np.isnan(umean[u]):
        return gmean
    rated = np.where(~np.isnan(M[u]))[0]
    sims = S[i, rated]
    ok = sims > 0
    rated, sims = rated[ok], sims[ok]
    if len(rated) == 0:
        return umean[u]
    order = np.lexsort((rated, -sims))[:10]       # highest similarity, ties -> smaller restaurant_id
    rated, sims = rated[order], sims[order]
    return umean[u] + (sims * C[u, rated]).sum() / np.abs(sims).sum()

M, umean, C, S, gmean = fit_cf(train_i)
uu, ii = test_i.user_id.to_numpy() - 1, test_i.restaurant_id.to_numpy() - 1
pred_item = np.array([predict(u, i, M, umean, C, S, gmean) for u, i in zip(uu, ii)])
rmse_item = float(np.sqrt(((pred_item - test_i.rating.to_numpy()) ** 2).mean()))
rmse_glob = float(np.sqrt(((gmean - test_i.rating.to_numpy()) ** 2).mean()))
print(f"RMSE global {rmse_glob:.4f}, item-based {rmse_item:.4f}")
assert rmse_item < rmse_glob and 0.85 <= rmse_item <= 1.05

Mf, umf, Cf, Sf, gmf = fit_cf(inter)
lists = []
for u in (1, 2, 3):
    rated = ~np.isnan(Mf[u - 1])
    cands = [(round(predict(u - 1, i, Mf, umf, Cf, Sf, gmf), 6), i + 1) for i in range(I) if not rated[i]]
    cands.sort(key=lambda t: (-t[0], t[1]))
    for rank, (p, rid) in enumerate(cands[:5], 1):
        lists.append({"user": u, "rank": rank, "restaurant_id": rid, "cuisine": rest.set_index("restaurant_id").loc[rid, "cuisine"], "predicted rating": p})
ltab = pd.DataFrame(lists)
print(ltab.groupby("user").restaurant_id.apply(list).to_string())
n_rated_u3 = int((~np.isnan(Mf[2])).sum())
R.append("## 4. Item-based collaborative filtering\n")
R.append(f"`interactions.csv`: {len(inter):,} ratings from {inter.user_id.nunique():,} users on {I} restaurants; the full matrix has {U*I:,} cells, so sparsity is **{sparsity:.4f}**. "
         f"20% of the ratings ({n_test:,}) were held out at random (seed 42). Similarities and user means are fitted on the remaining {len(train_i):,} ratings only.\n")
R.append("Method: each user's ratings are centred on that user's own training mean; item-item cosine similarity is computed between the centred restaurant columns, with an unrated entry counted as 0. "
         "For user u and restaurant i the neighbours are the restaurants u rated in training that have positive similarity to i; the 10 most similar are kept (ties go to the smaller restaurant_id). "
         "The prediction is u's mean plus sum(similarity x u's centred rating) divided by sum(|similarity|). With no positive-similarity neighbour the prediction is u's mean; "
         "a user with no training rating gets the global training mean.\n")
R.append(md_table(pd.DataFrame([["global-mean predictor", rmse_glob], ["item-based CF", rmse_item]], columns=["model", "test RMSE"])))
R.append(f"\nItem-based CF is lower ({rmse_item:.3f} against {rmse_glob:.3f}). With 92% of the matrix empty, the global mean ignores who the user is; "
         "centring on the user's own mean and borrowing from similar restaurants the user did rate recovers part of the taste signal even from very few ratings per user "
         f"(about {len(inter)/U:.1f} on average). It is not dramatically lower because many users have too few ratings for the neighbourhood to help.\n")
R.append("Top-5 lists after refitting on all ratings (restaurants the user already rated anywhere in interactions.csv are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):\n")
R.append(md_table(ltab, "{:.6f}"))
R.append(f"\nUser 3 has only {n_rated_u3} ratings, so most predictions equal the user's mean and the tie-break rule decides the list.\n")
open("reports/partC_customer_intelligence.md", "w").write("\n".join(R) + "\n")
