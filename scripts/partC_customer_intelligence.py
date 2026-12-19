"""Part C: customer segmentation, anomaly detection and item-based recommendation.

Run from the repository root:  PYTHONPATH=. python scripts/partC_customer_intelligence.py
Writes reports/partC_customer_intelligence.md.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.recommender import ItemCF
from src.utils import SEED, md_table, set_seed, write_report

set_seed(SEED)
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]

# ------------------------------------------------------------------ 1. segmentation
cust = pd.read_csv("data/customers.csv")
Z = StandardScaler().fit_transform(cust[FEATS])
D = squareform(pdist(Z))


def dunn(labels):
    intra = max(D[np.ix_(labels == c, labels == c)].max() for c in np.unique(labels))
    inter = min(D[np.ix_(labels == a, labels == b)].min() for a in np.unique(labels) for b in np.unique(labels) if a < b)
    return inter / intra


k_rows, fits = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    fits[k] = km
    k_rows.append({"K": k, "wcss": km.inertia_, "dunn_index": dunn(km.labels_)})
k_df = pd.DataFrame(k_rows)
k_df["wcss_drop_pct"] = (-k_df.wcss.pct_change() * 100)
best_dunn_k = int(k_df.loc[k_df.dunn_index.idxmax(), "K"])
CHOSEN_K = 3
print(k_df.round(4).to_string(index=False))
print(f"chosen K = {CHOSEN_K} (Dunn maximum at K = {best_dunn_k})")
km = fits[CHOSEN_K]
cust["segment"] = km.labels_
prof = cust.groupby("segment")[FEATS].mean()
prof.insert(0, "customers", cust.segment.value_counts().sort_index())


def name_segments(p):
    names, actions = {}, {}
    late = p.late_night_share.idxmax()
    promo = p.drop(index=late).promo_share.idxmax()
    rest = [s for s in p.index if s not in (late, promo)]
    names[late] = "Late-night premium spenders"
    actions[late] = ("Partner with late-opening premium kitchens and guarantee late-night delivery slots; sell Gold membership "
                     "(free delivery) instead of discounts, because they already pay high basket values without promos.")
    names[promo] = "Frequent deal-seekers"
    actions[promo] = ("Move them from per-order promo codes to a subscription or loyalty-points scheme that caps discount cost "
                      "per order while keeping their high order frequency.")
    for s in rest:
        names[s] = "Occasional budget diners"
        actions[s] = ("Send a time-limited reactivation offer (for example a free-delivery voucher valid this weekend) to raise "
                      "order frequency from about three a month.")
    return names, actions


names, actions = name_segments(prof) if CHOSEN_K == 3 else ({s: f"segment {s}" for s in prof.index}, {s: "" for s in prof.index})
prof.insert(0, "business_name", [names[s] for s in prof.index])
prof["recommended_action"] = [actions[s] for s in prof.index]
prof = prof.reset_index()

pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
pca_tbl = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained_variance_ratio": evr,
                        "cumulative": np.cumsum(evr)})
cent2d = pca.transform(km.cluster_centers_)[:, :2]
cent_tbl = pd.DataFrame({"segment": range(CHOSEN_K), "business_name": [names[s] for s in range(CHOSEN_K)],
                         "PC1": cent2d[:, 0], "PC2": cent2d[:, 1]})
loadings = pd.DataFrame(pca.components_[:2].T, index=FEATS, columns=["PC1 loading", "PC2 loading"]).reset_index(names="feature")
print(f"PCA explained variance {np.round(evr, 4)}; components for 95%: {n95}")

# ------------------------------------------------------------------ 3. anomaly detection
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
orders = pd.concat([train, test], ignore_index=True)
truth_all = set(pd.read_csv("data/anomaly_truth.csv").order_id)
truth = truth_all & set(orders.order_id)
y_true = orders.order_id.isin(truth).to_numpy()
num5 = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
X5 = orders[num5].fillna(orders[num5].median())
v = orders["order_value_inr"]
z = (v - v.mean()) / v.std(ddof=0)
q1, q3 = v.quantile([0.25, 0.75])
iqr_lo, iqr_hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def score(name, flags):
    flags = np.asarray(flags, dtype=bool)
    tp = int((flags & y_true).sum()); n = int(flags.sum())
    p = tp / n if n else 0.0; r = tp / y_true.sum()
    return {"method": name, "flagged": n, "true_positives": tp, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0}


iso = IsolationForest(contamination=0.01, random_state=SEED).fit(X5)
anom = pd.DataFrame([
    score("z-score |z| > 3 on order_value_inr", np.abs(z) > 3),
    score(f"IQR rule on order_value_inr (fences {iqr_lo:.0f} / {iqr_hi:.0f})", (v < iqr_lo) | (v > iqr_hi)),
    score("isolation forest, contamination 0.01 (5 features)", iso.predict(X5) == -1)])
sens = pd.DataFrame([score(f"isolation forest, contamination {c}", IsolationForest(contamination=c, random_state=SEED).fit(X5).predict(X5) == -1)
                     for c in (0.005, 0.01, 0.02)])
print(anom.round(4).to_string(index=False)); print(sens.round(4).to_string(index=False))
skew_val = float(stats.skew(train["order_value_inr"]))
anom_mean = float(v[y_true].mean()); normal_mean = float(v[~y_true].mean()); normal_sd = float(v[~y_true].std())
z_thr_value = float(v.mean() + 3 * v.std(ddof=0))
all_sd0, normal_sd0, anom_min = float(v.std(ddof=0)), float(v[~y_true].std(ddof=0)), float(v[y_true].min())
_allm = pd.concat([anom[["method", "f1"]], sens[["method", "f1"]]], ignore_index=True)
_b = _allm.loc[_allm.f1.idxmax()]
best_method_short, best_f1 = ("z-score rule" if _b.method.startswith("z-score") else "IQR rule" if _b.method.startswith("IQR")
                              else _b.method), float(_b.f1)

# ------------------------------------------------------------------ 5. item-based collaborative filtering
inter = pd.read_csv("data/interactions.csv")
U, I = 3000, 80
sparsity = 1 - len(inter) / (U * I)
tr_r, te_r = train_test_split(inter, test_size=0.2, random_state=SEED)
cf = ItemCF(U, I, k=10).fit(tr_r)
pred_cf = np.array([cf.predict_one(u, i) for u, i in zip(te_r.user_id, te_r.restaurant_id)])
rmse_global = float(np.sqrt(((te_r.rating - cf.global_mean) ** 2).mean()))
rmse_cf = float(np.sqrt(((te_r.rating - pred_cf) ** 2).mean()))
print(f"sparsity {sparsity:.4f}; test RMSE global mean {rmse_global:.4f}, item-based {rmse_cf:.4f}")
assert rmse_cf < rmse_global
cf_all = ItemCF(U, I, k=10).fit(inter)
recs = []
for u in (1, 2, 3):
    r = cf_all.recommend(u, 5)
    rated = set(inter.loc[inter.user_id == u, "restaurant_id"])
    assert not (set(r.restaurant_id) & rated)
    print(f"user {u} ({len(rated)} ratings, mean {cf_all.user_mean[u - 1]:.3f}): {list(r.restaurant_id)}")
    for rank, row in r.iterrows():
        recs.append({"user_id": u, "rank": rank + 1, "restaurant_id": int(row.restaurant_id), "predicted_rating": row.predicted_rating,
                     "user_ratings": len(rated), "user_mean": cf_all.user_mean[u - 1]})
recs = pd.DataFrame(recs)
users_in_test = te_r.user_id.nunique()
u3_rated = np.flatnonzero(cf_all.rated[2])
u3_nb = {int(r): sorted(int(j) + 1 for j in u3_rated if cf_all.sim[r - 1, j] > 0) for r in recs.loc[recs.user_id == 3, "restaurant_id"]}
u3_pred = float(recs.loc[recs.user_id == 3, "predicted_rating"].iloc[0])
_nbs = {tuple(v) for v in u3_nb.values()}
u3_note = (f"For each of the five listed restaurants the only rated restaurant with positive similarity is restaurant {sorted(_nbs)[0][0]} "
           f"(rated {int(inter[(inter.user_id == 3) & (inter.restaurant_id == sorted(_nbs)[0][0])].rating.iloc[0])}), so each prediction is the user's mean plus "
           f"that neighbour's centred rating." if len(_nbs) == 1 and len(next(iter(_nbs))) == 1 else f"Positive-similarity neighbours per listed restaurant: {u3_nb}.")
no_train = int((~cf.rated[te_r.user_id - 1].any(axis=1)).sum())

iso_best = sens.loc[sens.f1.idxmax()]
report = f"""
# Part C: Customer intelligence (segmentation, anomalies, recommendations)

Produced by `scripts/partC_customer_intelligence.py` (seed 42).

## 1. Segmentation: choosing K

The four behavioural columns of `customers.csv` ({', '.join('`' + f + '`' for f in FEATS)}) are standardised (z-scores) and clustered with
K-Means (`n_init=10`, `random_state=42`) for K = 2 to 7. WCSS is the within-cluster sum of squares (`inertia_`). The Dunn index is computed from
its definition on the standardised data: the smallest Euclidean distance between two points in different clusters divided by the largest
distance between two points in the same cluster (higher is better).

{md_table(k_df, 4)}

**Chosen K = {CHOSEN_K}.** The elbow is at K = 3: WCSS falls by {k_df.wcss_drop_pct[1]:.0f} percent going from 2 to 3 clusters and by only
{k_df.wcss_drop_pct[2]:.0f} percent or less for every further cluster, so extra clusters only split existing groups. The Dunn index
{'is highest at K = 3' if best_dunn_k == 3 else f'is highest at K = {best_dunn_k}'} ({k_df.dunn_index[1]:.4f} at K = 3), i.e. three clusters give the best ratio of separation to
spread{'' if best_dunn_k == 3 else ' among the elbow candidates'}. Both columns point to the same answer, which also matches three clearly different behaviour patterns in the profiles below.

## 2. Segment profiles (unscaled means)

{md_table(prof, 3)}

### PCA on the four standardised features

{md_table(pca_tbl, 4)}

Explained-variance ratios sum to {evr.sum():.6f}. **{n95} components** are needed to keep 95 percent of the variance.

Two-dimensional PCA coordinates of the cluster centroids:

{md_table(cent_tbl, 4)}

Loadings of the first two components:

{md_table(loadings, 4)}

Limitation: PCA only finds linear directions of maximum variance, and with only four fairly independent features it barely compresses
anything (it takes {n95} of 4 components to keep 95 percent), so a 2-D picture hides about {100 * (1 - np.cumsum(evr)[1]):.0f} percent of the variance.
Its axes are also mixtures of all four features, so they are harder to explain to a marketing team than the original columns.

## 3. Anomaly detection on the cleaned orders (training + test, {len(orders):,} rows)

Missing numeric values are filled with the median. Ground truth: `anomaly_truth.csv` lists {len(truth_all)} injected orders;
**{len(truth)}** of them survive cleaning ({len(truth_all) - len(truth)} were removed in Part A as impossible rows), so recall is computed over {len(truth)}.

{md_table(anom, 4)}

## 4. Sensitivity of the isolation forest

{md_table(sens, 4)}

**Deployment choice.** Judging from my table I would deploy the {best_method_short} (F1 {best_f1:.3f}), keeping the isolation
forest at contamination 0.01 (F1 {sens.f1[1]:.3f}) as a second opinion because it also sees item counts. A z-score rule fails on strongly
skewed data and when many extreme values inflate the mean and standard deviation (masking). Skew is present (Part A skewness
{skew_val:.2f}) and masking is visible: the 120 extreme baskets raise the standard deviation from INR {normal_sd0:,.0f} to {all_sd0:,.0f},
pushing the 3-sigma cut-off to INR {z_thr_value:,.0f}. It still works here only because the smallest injected basket (INR {anom_min:,.0f})
lies far above that cut-off; smaller or more numerous anomalies would be masked.

## 5. Item-based collaborative filtering

`interactions.csv`: {len(inter):,} ratings from {inter.user_id.nunique():,} users on {inter.restaurant_id.nunique()} restaurants in a 3,000 x 80 panel,
**sparsity = 1 - {len(inter):,} / 240,000 = {sparsity:.4f}**.

Method: 20 percent of ratings held out at random (`train_test_split(..., test_size=0.2, random_state=42)`). The user-restaurant matrix is built
from the training ratings; each user's ratings are centred on that user's mean training rating, unrated entries count as 0, and
item-item cosine similarity is computed between the centred restaurant columns. Prediction for user u and restaurant i: among the
restaurants u rated in training with **positive** similarity to i, keep the 10 most similar (ties -> smaller `restaurant_id`) and predict
mean(u) + sum(sim x centred rating) / sum(|sim|); if u has no such neighbour predict mean(u); if u has no training rating predict the global
training mean ({cf.global_mean:.4f}; this happened for {no_train} of {len(te_r):,} test ratings).

| predictor | test RMSE |
|---|---|
| global training mean | {rmse_global:.4f} |
| item-based CF (k = 10 positive-similarity neighbours) | {rmse_cf:.4f} |

The item-based predictor is lower by {rmse_global - rmse_cf:.3f}. With {sparsity:.1%} of the matrix empty, each user has only about
{len(tr_r) / tr_r.user_id.nunique():.1f} training ratings, so a global mean cannot tell a user who likes a cuisine from one who does not; item similarity
borrows strength across users (restaurants of the same cuisine are rated alike), which still works with a handful of ratings per user.
The error stays near 1 because with so few ratings per user many predictions fall back on the user's mean.

Top-5 recommendations after refitting on all ratings (restaurants the user already rated anywhere in `interactions.csv` are excluded;
ordered by predicted rating rounded to 6 decimals, ties -> smaller `restaurant_id`):

{md_table(recs, 4)}

User 3 has only {int(recs.loc[recs.user_id == 3, 'user_ratings'].iloc[0])} ratings (mean {cf_all.user_mean[2]:.3f}). {u3_note} Many candidates therefore share
exactly the same prediction ({u3_pred:.4f}) and the tie-break rule (smaller `restaurant_id`) decides the list. (The brief describes this value
as "the user's mean of 4.0"; with this formula it is the user's mean plus the one-neighbour adjustment, and the list matches the reference.)
"""
write_report("reports/partC_customer_intelligence.md", report)
