# Part A: Data foundation and statistical audit

All figures below are printed by `scripts/partA_clean_and_audit.py` (seed 42, run from the repository root).
The raw file is loaded with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])` so that the text `NA`
in `weather` survives until cleaning step 2. Library versions used: NumPy 2.5.5, pandas 3.1.2.

## 1. Cleaning-step log

Missing cells = total missing cells across `distance_km`, `prep_time_min`, `rider_load` and `weather`.
The last four rows are the split, outlier and imputation steps (task 4) appended to the same table.

| step | rows | missing cells |
|---|---|---|
| raw | 12,400 | 1,245 |
| step 1: remove exact duplicates | 12,000 | 1,200 |
| step 2: standardise strings (city, weather 'NA') | 12,000 | 1,440 |
| step 3: correct types (order_value_inr, order_ts) | 12,000 | 1,440 |
| step 4: remove impossible values | 11,960 | 1,437 |
| split: training set (80%) | 9,568 | 1,148 |
| split: test set (20%) | 2,392 | 289 |
| outlier flag (train fences -589.0 to 2059.0): train flagged 124, test flagged 30; rows kept | 11,960 | 1,437 |
| imputation (train medians / mode, applied to both) | 11,960 | 0 |

What the log shows: cleaning step 1 removes 400 exact duplicates (12,400 to 12,000 rows) and with them
45 missing cells that only existed in the duplicate copies. Step 2 does not
remove rows but raises the missing count by 240 because the text `NA` in
`weather` becomes a real missing value. Step 3 only changes types, so neither count moves. Step 4 removes
40 impossible rows (25 with zero items and 15 with a negative distance); three of those
rows also had a missing cell, which is why the missing count falls by 3.
**Cleaned row count: 11,960.** All post-cleaning assertions in `src/cleaning.assert_clean` pass (no duplicates, exactly
five cities, `items` at least 1, positive `distance_km` wherever present, every `order_ts` parsed and inside
2026-01-01 00:00 to 2026-04-30 23:59, numeric `order_value_inr`).

Why two explicit date formats: a format-free `pd.to_datetime` call fails on the mixed column, and `format="mixed"` silently
swaps day and month for day-first strings whose day is 12 or less. Each format is therefore matched with a regular
expression and parsed with its own format string (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`).

## 2. Split, outlier flag and imputation (training set only)

The cleaned orders are split 80/20 with `train_test_split(..., random_state=42, stratify=cancelled)` **before** any statistic is
computed: 9,568 training rows (cancel rate 0.0654) and 2,392 test rows (cancel rate 0.0656).

* Outlier fences on `order_value_inr` from the training set only: Q1 - 1.5 IQR = -589.00, Q3 + 1.5 IQR = 2059.00.
  Flagged rows: **124 in training, 30 in test**. They are kept (not removed or capped) in a column `is_value_outlier`,
  because the extreme baskets are exactly what Part C's anomaly detectors must find.
* Imputation values learned on the training set only and applied to both sets: `distance_km` = 3.56, `prep_time_min` = 18.2, `rider_load` = 2.0, `weather` = clear.
  Missing cells after imputation: 0 (train) and 0 (test); the script asserts zero.
* `data/train.csv` and `data/test.csv` keep their missing values (the Part B pipelines impute inside cross-validation);
  `data/train_imputed.csv` and `data/test_imputed.csv` are the imputed copies. The test files are never used for any fence,
  median, mode, skewness, correlation or test statistic in this report.

## 3. Merge and group tables (imputed training set)

`train_imputed` is left-joined to `restaurants.csv` (`indicator="_merge_restaurant"`) and then to `customers.csv`
with its `city` column dropped first (`indicator="_merge_customer"`). Both indicators contain 0 `left_only` rows and the row
count is unchanged (9,568).

### Mean delivery time, order count and cancel rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1,332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1,304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1,249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.650 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1,502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.150 | 431 | 0.074 |
| Pune | clear | 51.621 | 1,372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.160 |
| Pune | rain | 57.215 | 428 | 0.056 |

### Share of orders with delivery_time_min above 60, by city

| city | pct_over_60_pandas | pct_over_60_numpy |
|---|---|---|
| Bengaluru | 30.2854 | 30.2854 |
| Delhi | 30.7197 | 30.7197 |
| Hyderabad | 29.1979 | 29.1979 |
| Mumbai | 30.1085 | 30.1085 |
| Pune | 30.0204 | 30.0204 |

## 4. NumPy exercise

`delivery_time_min`, `city` and `weather` are converted to arrays; Boolean masks of shape (5, n) and (3, n) are combined
by broadcasting into a (5, 3, n) mask, and means come from axis sums (no Python loop over rows).

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

Maximum absolute difference from the pandas results: **0.00e+00** for the per-city percentage and **1.42e-14** for the
5 by 3 matrix (both asserted below 1e-6).

## 5. Exploratory analysis (training set)

### Skewness before and after a log transform

| column | skew_raw | skew_log |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0892 |
| order_value_inr | 10.5761 | 0.6671 |

`delivery_time_min` is only mildly right-skewed and the log over-corrects it to a left skew, so a log target is not needed
for the ETA model. `order_value_inr` is strongly right-skewed (10.58) because of the injected very large
baskets; the log reduces the skew a lot but cannot remove the separate cluster of extreme orders, which is a hint for Part C
that rules relying on a mean and standard deviation will be distorted.

### Three features most correlated with delivery_time_min (Pearson, merged training table)

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

Distance dominates, followed by the actual preparation time and the restaurant's average preparation time (the two are
strongly related). Weather is not in the top three by linear correlation because it is categorical and most orders are in clear weather,
but test 1 below shows it still matters. Part B excludes the actual `prep_time_min` (not known when the estimate is shown) and keeps
`avg_prep_min` as its stand-in.

### Data-quality table

| dimension | concrete defect in this dataset | rows affected (after de-duplication) | fixed by |
|---|---|---|---|
| accuracy | items equal to 0 (25); distance_km equal to -1.0 (15) | 40 | step 4 (rows removed) |
| completeness | empty distance_km / prep_time_min / rider_load (1200 cells); weather stored as the text NA (240) | 1,440 | step 2 turns NA into a true missing value; imputation on train medians / mode after the split |
| consistency | day-first dates (2400); city case, spaces or 'Bangalore' (1438); order_value_inr stored as text 'INR 1,240' (1200); exact duplicate rows (400) | 5,438 | step 1 (duplicates), step 2 (city), step 3 (types and dates) |
| timeliness | timestamps outside 2026-01-01 to 2026-04-30 (0) or after the audit date 2026-12-19 (0) | 0 | none found, 0 rows; enforced by the step-3 parse and the window assertion |

## 6. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1: delivery time in clear versus rain weather

* Normality (Shapiro-Wilk, random sample of 500 per group, seed 42): clear W = 0.9592, p = 1.52e-10;
  rain W = 0.9738, p = 8.42e-08. At least one sample departs from normality (p below 0.05), so the rank-based Mann-Whitney U test is used instead of the t-test.
* H0: delivery times in clear and rain weather come from the same distribution (equal central tendency).
  H1: they differ (two-sided).
* Test: Mann-Whitney U test; statistic = 90,453.0; p-value = 3.88e-14; significance level 0.05.
* Decision: reject H0. Sample medians are 48.7 min (clear) and 55.3 min (rain).
  In business terms, rain really does slow deliveries, so the ETA shown to customers must add time when it rains.

### Test 2: delivery time across the five cities

Group summary:

| city | mean | median | count |
|---|---|---|---|
| Bengaluru | 54.114 | 52.400 | 1,892 |
| Delhi | 53.734 | 52.000 | 1,862 |
| Hyderabad | 53.510 | 51.500 | 1,733 |
| Mumbai | 54.000 | 51.900 | 2,119 |
| Pune | 54.169 | 52.500 | 1,962 |

* H0: the five cities have the same delivery-time distribution (same mean/median). H1: at least one city differs.
* Test: Kruskal-Wallis (H) (chosen because the step-1 normality check argues against ANOVA); statistic = 2.994; p-value = 0.559; significance level 0.05.
* Decision: do not reject H0. There is no evidence that any city is faster or slower than the others, so a single national ETA model without a city adjustment is defensible; city differences in the raw data are within what random variation produces.

### Test 3: payment mode and cancellation

Observed frequencies:

| payment_mode | completed (0) | cancelled (1) |
|---|---|---|
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | completed (0) | cancelled (1) |
|---|---|---|
| card | 1,810.27 | 126.73 |
| cod | 1,701.86 | 119.14 |
| upi | 4,577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

* H0: payment mode and cancellation are independent. H1: they are associated.
* Test: chi-square test of independence; chi-square = 182.22 with 3 degrees of freedom; p-value = 2.92e-39; significance level 0.05.
* Decision: reject H0. Cancellation rates differ by payment mode; cash on delivery is cancelled far more often than expected (247 observed against 119.1 expected).
* Association is not causation: cash-on-delivery customers may differ in other ways (order value, distance, time of day,
  first-time users), so the test shows the two move together but cannot show that switching a customer's payment mode would
  change their chance of cancelling.

### Test 4: 95 percent confidence interval of mean delivery time

x-bar = 53.917 min, s = 14.557, n = 9,568; 95% CI = x-bar +/- 1.96 s / sqrt(n) = **[53.625, 54.208] minutes**.

* Interpretation: if we repeated this sampling many times, about 95 percent of intervals built this way would contain the true
  mean delivery time; it is not a 95 percent probability statement about this particular interval, and not a range for single orders.
* Type I error for test 1: concluding that rain changes delivery time when in reality it does not (we would pad ETAs on rainy days for no reason).
* Type II error for test 1: concluding that rain makes no difference when it really does slow deliveries (we would show
  over-optimistic ETAs on rainy days).
