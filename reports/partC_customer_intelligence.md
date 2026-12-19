# Part C: Customer intelligence (segmentation, anomalies, recommendations)

Produced by `scripts/partC_customer_intelligence.py` (seed 42).

## 1. Segmentation: choosing K

The four behavioural columns of `customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) are standardised (z-scores) and clustered with
K-Means (`n_init=10`, `random_state=42`) for K = 2 to 7. WCSS is the within-cluster sum of squares (`inertia_`). The Dunn index is computed from
its definition on the standardised data: the smallest Euclidean distance between two points in different clusters divided by the largest
distance between two points in the same cluster (higher is better).

| K | wcss | dunn_index | wcss_drop_pct |
|---|---|---|---|
| 2 | 3,587.0425 | 0.1740 |  |
| 3 | 900.6426 | 0.3342 | 74.8918 |
| 4 | 811.7905 | 0.0108 | 9.8654 |
| 5 | 741.7513 | 0.0138 | 8.6277 |
| 6 | 702.1487 | 0.0282 | 5.3391 |
| 7 | 667.2131 | 0.0282 | 4.9755 |

**Chosen K = 3.** The elbow is at K = 3: WCSS falls by 75 percent going from 2 to 3 clusters and by only
10 percent or less for every further cluster, so extra clusters only split existing groups. The Dunn index
is highest at K = 3 (0.3342 at K = 3), i.e. three clusters give the best ratio of separation to
spread. Both columns point to the same answer, which also matches three clearly different behaviour patterns in the profiles below.

## 2. Segment profiles (unscaled means)

| segment | business_name | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended_action |
|---|---|---|---|---|---|---|---|
| 0 | Late-night premium spenders | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Partner with late-opening premium kitchens and guarantee late-night delivery slots; sell Gold membership (free delivery) instead of discounts, because they already pay high basket values without promos. |
| 1 | Occasional budget diners | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Send a time-limited reactivation offer (for example a free-delivery voucher valid this weekend) to raise order frequency from about three a month. |
| 2 | Frequent deal-seekers | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Move them from per-order promo codes to a subscription or loyalty-points scheme that caps discount cost per order while keeping their high order frequency. |

### PCA on the four standardised features

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Explained-variance ratios sum to 1.000000. **3 components** are needed to keep 95 percent of the variance.

Two-dimensional PCA coordinates of the cluster centroids:

| segment | business_name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night premium spenders | 1.4340 | 2.2305 |
| 1 | Occasional budget diners | -1.5106 | 0.0398 |
| 2 | Frequent deal-seekers | 1.2697 | -1.2700 |

Loadings of the first two components:

| feature | PC1 loading | PC2 loading |
|---|---|---|
| monthly_orders | 0.5505 | -0.4175 |
| avg_order_value_inr | 0.5507 | 0.4267 |
| promo_share | 0.4816 | -0.5205 |
| late_night_share | 0.4021 | 0.6105 |

Limitation: PCA only finds linear directions of maximum variance, and with only four fairly independent features it barely compresses
anything (it takes 3 of 4 components to keep 95 percent), so a 2-D picture hides about 6 percent of the variance.
Its axes are also mixtures of all four features, so they are harder to explain to a marketing team than the original columns.

## 3. Anomaly detection on the cleaned orders (training + test, 11,960 rows)

Missing numeric values are filled with the median. Ground truth: `anomaly_truth.csv` lists 120 injected orders;
**120** of them survive cleaning (0 were removed in Part A as impossible rows), so recall is computed over 120.

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score \|z\| > 3 on order_value_inr | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule on order_value_inr (fences -584 / 2052) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest, contamination 0.01 (5 features) | 120 | 118 | 0.9833 | 0.9833 | 0.9833 |

## 4. Sensitivity of the isolation forest

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| isolation forest, contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| isolation forest, contamination 0.01 | 120 | 118 | 0.9833 | 0.9833 | 0.9833 |
| isolation forest, contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment choice.** Judging from my table I would deploy the z-score rule (F1 1.000), keeping the isolation
forest at contamination 0.01 (F1 0.983) as a second opinion because it also sees item counts. A z-score rule fails on strongly
skewed data and when many extreme values inflate the mean and standard deviation (masking). Skew is present (Part A skewness
10.58) and masking is visible: the 120 extreme baskets raise the standard deviation from INR 432 to 2,721,
pushing the 3-sigma cut-off to INR 9,183. It still works here only because the smallest injected basket (INR 14,264)
lies far above that cut-off; smaller or more numerous anomalies would be masked.

## 5. Item-based collaborative filtering

`interactions.csv`: 19,694 ratings from 2,996 users on 80 restaurants in a 3,000 x 80 panel,
**sparsity = 1 - 19,694 / 240,000 = 0.9179**.

Method: 20 percent of ratings held out at random (`train_test_split(..., test_size=0.2, random_state=42)`). The user-restaurant matrix is built
from the training ratings; each user's ratings are centred on that user's mean training rating, unrated entries count as 0, and
item-item cosine similarity is computed between the centred restaurant columns. Prediction for user u and restaurant i: among the
restaurants u rated in training with **positive** similarity to i, keep the 10 most similar (ties -> smaller `restaurant_id`) and predict
mean(u) + sum(sim x centred rating) / sum(|sim|); if u has no such neighbour predict mean(u); if u has no training rating predict the global
training mean (2.9384; this happened for 10 of 3,939 test ratings).

| predictor | test RMSE |
|---|---|
| global training mean | 1.1751 |
| item-based CF (k = 10 positive-similarity neighbours) | 1.0055 |

The item-based predictor is lower by 0.170. With 91.8% of the matrix empty, each user has only about
5.3 training ratings, so a global mean cannot tell a user who likes a cuisine from one who does not; item similarity
borrows strength across users (restaurants of the same cuisine are rated alike), which still works with a handful of ratings per user.
The error stays near 1 because with so few ratings per user many predictions fall back on the user's mean.

Top-5 recommendations after refitting on all ratings (restaurants the user already rated anywhere in `interactions.csv` are excluded;
ordered by predicted rating rounded to 6 decimals, ties -> smaller `restaurant_id`):

| user_id | rank | restaurant_id | predicted_rating | user_ratings | user_mean |
|---|---|---|---|---|---|
| 1 | 1 | 71 | 2.4691 | 7 | 2.1429 |
| 1 | 2 | 58 | 2.3439 | 7 | 2.1429 |
| 1 | 3 | 56 | 2.2886 | 7 | 2.1429 |
| 1 | 4 | 46 | 2.2824 | 7 | 2.1429 |
| 1 | 5 | 6 | 2.2787 | 7 | 2.1429 |
| 2 | 1 | 42 | 4.7815 | 6 | 3.0000 |
| 2 | 2 | 68 | 4.7236 | 6 | 3.0000 |
| 2 | 3 | 10 | 4.6988 | 6 | 3.0000 |
| 2 | 4 | 8 | 4.6801 | 6 | 3.0000 |
| 2 | 5 | 59 | 4.6446 | 6 | 3.0000 |
| 3 | 1 | 1 | 4.0000 | 3 | 2.6667 |
| 3 | 2 | 11 | 4.0000 | 3 | 2.6667 |
| 3 | 3 | 12 | 4.0000 | 3 | 2.6667 |
| 3 | 4 | 13 | 4.0000 | 3 | 2.6667 |
| 3 | 5 | 14 | 4.0000 | 3 | 2.6667 |

User 3 has only 3 ratings (mean 2.667). For each of the five listed restaurants the only rated restaurant with positive similarity is restaurant 28 (rated 4), so each prediction is the user's mean plus that neighbour's centred rating. Many candidates therefore share
exactly the same prediction (4.0000) and the tie-break rule (smaller `restaurant_id`) decides the list. (The brief describes this value
as "the user's mean of 4.0"; with this formula it is the user's mean plus the one-neighbour adjustment, and the list matches the reference.)
