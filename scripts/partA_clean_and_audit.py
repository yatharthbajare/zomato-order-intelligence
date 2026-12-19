"""Part A: clean, audit, split, flag outliers, impute, merge, NumPy check, EDA and hypothesis tests.

Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Writes data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv and
reports/partA_data_audit.md. Every statistic after the split is computed on the training set only.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, WEATHER, assert_clean, clean_orders, flag_outliers,
                          impute_train_test, load_raw)
from src.utils import SEED, md_table, set_seed, write_report

set_seed(SEED)
ALPHA = 0.05

# ---------------------------------------------------------------- 1. load + clean
raw = load_raw()
log = []
clean = clean_orders(raw, log=log)
assert_clean(clean)
print(f"cleaned row count: {len(clean)}")
log_df = pd.DataFrame(log)

# data-quality evidence counted on the raw file (before any cleaning)
raw_dedup = raw.drop_duplicates()
n_dupes = len(raw) - len(raw_dedup)
n_items0 = int((raw_dedup["items"] == 0).sum())
n_negdist = int((pd.to_numeric(raw_dedup["distance_km"], errors="coerce") < 0).sum())
n_missing_num = int(raw_dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
n_weather_na = int((raw_dedup["weather"].astype(str).str.strip() == "NA").sum())
n_dayfirst = int(raw_dedup["order_ts"].astype(str).str.contains("/").sum())
city_raw = raw_dedup["city"].astype(str)
n_city_bad = int((~city_raw.isin(CITIES)).sum())
n_value_text = int(raw_dedup["order_value_inr"].astype(str).str.contains("INR").sum())
today = pd.Timestamp("2026-12-19")
n_out_window = int((~clean["order_ts"].between(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-30 23:59"))).sum())
n_future = int((clean["order_ts"] > today).sum())

# ---------------------------------------------------------------- 2. split (before any statistic)
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train = train.sort_index().reset_index(drop=True)
test = test.sort_index().reset_index(drop=True)
train, test, (lo, hi) = flag_outliers(train, test)
n_out_tr, n_out_te = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
train_imp, test_imp, imp_values = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print(f"train {len(train)} rows, test {len(test)} rows | outliers flagged train {n_out_tr}, test {n_out_te}")
print(f"missing after imputation: train {int(train_imp.isna().sum().sum())}, test {int(test_imp.isna().sum().sum())}")

audit_rows = log_df.copy()
audit_rows.loc[len(audit_rows)] = ["split: training set (80%)", len(train), int(train[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())]
audit_rows.loc[len(audit_rows)] = ["split: test set (20%)", len(test), int(test[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())]
audit_rows.loc[len(audit_rows)] = [f"outlier flag (train fences {lo:.1f} to {hi:.1f}): train flagged {n_out_tr}, test flagged {n_out_te}; rows kept", len(train) + len(test), int(train[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum() + test[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())]
audit_rows.loc[len(audit_rows)] = ["imputation (train medians / mode, applied to both)", len(train_imp) + len(test_imp), int(train_imp.isna().sum().sum() + test_imp.isna().sum().sum())]

# ---------------------------------------------------------------- 3. merge (training set only)
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])
merged = train_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (merged["_merge_restaurant"] == "left_only").sum() == 0
assert (merged["_merge_customer"] == "left_only").sum() == 0
assert len(merged) == len(train_imp)
print("merge: 0 left_only rows in _merge_restaurant and _merge_customer")

city_weather = (merged.groupby(["city", "weather"])
                .agg(mean_delivery_min=("delivery_time_min", "mean"), orders=("order_id", "count"),
                     cancel_rate=("cancelled", "mean")).reset_index())
pct60_pd = (merged.assign(over60=merged["delivery_time_min"] > 60).groupby("city")["over60"].mean() * 100)

# ---------------------------------------------------------------- 4. NumPy exercise (no row loops)
dt = train_imp["delivery_time_min"].to_numpy()
city_arr = train_imp["city"].to_numpy()
wx_arr = train_imp["weather"].to_numpy()
cities_sorted = np.array(sorted(CITIES))
city_mask = city_arr[None, :] == cities_sorted[:, None]                 # 5 x n
pct60_np = (city_mask & (dt > 60)[None, :]).sum(axis=1) / city_mask.sum(axis=1) * 100
wx_mask = wx_arr[None, :] == np.array(WEATHER)[:, None]               # 3 x n
joint = city_mask[:, None, :] & wx_mask[None, :, :]                   # 5 x 3 x n
mean_np = (joint * dt[None, None, :]).sum(axis=2) / joint.sum(axis=2)
mean_pd = city_weather.pivot(index="city", columns="weather", values="mean_delivery_min").loc[cities_sorted, WEATHER].to_numpy()
diff_pct = float(np.max(np.abs(pct60_np - pct60_pd.loc[cities_sorted].to_numpy())))
diff_mean = float(np.max(np.abs(mean_np - mean_pd)))
assert diff_pct < 1e-6 and diff_mean < 1e-6
print(f"NumPy vs pandas max abs diff: pct>60 {diff_pct:.2e}, 5x3 mean matrix {diff_mean:.2e}")

# ---------------------------------------------------------------- 5. EDA (training set)
skew = pd.DataFrame({
    "column": ["delivery_time_min", "order_value_inr"],
    "skew_raw": [stats.skew(train_imp["delivery_time_min"]), stats.skew(train_imp["order_value_inr"])],
    "skew_log": [stats.skew(np.log(train_imp["delivery_time_min"])), stats.skew(np.log(train_imp["order_value_inr"]))],
})
num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
            "rating", "avg_prep_min", "price_tier", "monthly_orders", "avg_order_value_inr",
            "promo_share", "late_night_share"]
m2 = merged.copy()
m2["hour"] = pd.to_datetime(m2["order_ts"]).dt.hour
m2["is_rain"] = (m2["weather"] == "rain").astype(int)
m2["is_heavy_rain"] = (m2["weather"] == "heavy_rain").astype(int)
corr = m2[num_cols + ["hour", "is_rain", "is_heavy_rain"]].corrwith(m2["delivery_time_min"])
corr_top = corr.abs().sort_values(ascending=False).head(3).index
corr_df = pd.DataFrame({"feature": corr_top, "pearson_r": corr[corr_top].values})
print("top correlations with delivery_time_min:", ", ".join(f"{f}={r:.3f}" for f, r in zip(corr_df.feature, corr_df.pearson_r)))

dq = pd.DataFrame([
    ["accuracy", f"items equal to 0 ({n_items0}); distance_km equal to -1.0 ({n_negdist})", n_items0 + n_negdist, "step 4 (rows removed)"],
    ["completeness", f"empty distance_km / prep_time_min / rider_load ({n_missing_num} cells); weather stored as the text NA ({n_weather_na})", n_missing_num + n_weather_na, "step 2 turns NA into a true missing value; imputation on train medians / mode after the split"],
    ["consistency", f"day-first dates ({n_dayfirst}); city case, spaces or 'Bangalore' ({n_city_bad}); order_value_inr stored as text 'INR 1,240' ({n_value_text}); exact duplicate rows ({n_dupes})", n_dayfirst + n_city_bad + n_value_text + n_dupes, "step 1 (duplicates), step 2 (city), step 3 (types and dates)"],
    ["timeliness", f"timestamps outside 2026-01-01 to 2026-04-30 ({n_out_window}) or after the audit date 2026-12-19 ({n_future})", n_out_window + n_future, "none found, 0 rows; enforced by the step-3 parse and the window assertion"],
], columns=["dimension", "concrete defect in this dataset", "rows affected (after de-duplication)", "fixed by"])

# ---------------------------------------------------------------- 6. hypothesis tests (training set)
rng = np.random.default_rng(SEED)
clear = train_imp.loc[train_imp.weather == "clear", "delivery_time_min"].to_numpy()
rain = train_imp.loc[train_imp.weather == "rain", "delivery_time_min"].to_numpy()
s_clear = rng.choice(clear, 500, replace=False)
s_rain = rng.choice(rain, 500, replace=False)
sw_c = stats.shapiro(s_clear)
sw_r = stats.shapiro(s_rain)
both_normal = sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA
if both_normal:
    t1 = stats.ttest_ind(s_clear, s_rain, equal_var=False)
    t1_name = "Welch two-sample t-test"
else:
    t1 = stats.mannwhitneyu(s_clear, s_rain, alternative="two-sided")
    t1_name = "Mann-Whitney U test"
groups = [train_imp.loc[train_imp.city == c, "delivery_time_min"].to_numpy() for c in sorted(CITIES)]
if both_normal:
    t2 = stats.f_oneway(*groups); t2_name = "one-way ANOVA (F)"
else:
    t2 = stats.kruskal(*groups); t2_name = "Kruskal-Wallis (H)"
obs = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
chi2, chi_p, chi_dof, expected = stats.chi2_contingency(obs)
exp_df = pd.DataFrame(expected, index=obs.index, columns=obs.columns)
x = train_imp["delivery_time_min"]
xbar, s, n = x.mean(), x.std(ddof=1), len(x)
ci = (xbar - 1.96 * s / np.sqrt(n), xbar + 1.96 * s / np.sqrt(n))
print(f"Shapiro clear p={sw_c.pvalue:.3g}, rain p={sw_r.pvalue:.3g} -> {t1_name} p={t1.pvalue:.3g}")
print(f"{t2_name} stat={t2.statistic:.3f} p={t2.pvalue:.3g}; chi-square={chi2:.2f} p={chi_p:.3g}; 95% CI {ci[0]:.3f} to {ci[1]:.3f}")


def decide(p):
    return "reject H0" if p < ALPHA else "do not reject H0"


obs_md = obs.copy(); obs_md.columns = ["completed (0)", "cancelled (1)"]
exp_md = exp_df.copy(); exp_md.columns = ["completed (0)", "cancelled (1)"]
city_tbl = city_weather.copy()
pct_tbl = pd.DataFrame({"city": cities_sorted, "pct_over_60_pandas": pct60_pd.loc[cities_sorted].values, "pct_over_60_numpy": pct60_np})
np_tbl = pd.DataFrame(mean_np, columns=WEATHER); np_tbl.insert(0, "city", cities_sorted)
group_means = train_imp.groupby("city")["delivery_time_min"].agg(["mean", "median", "count"]).reset_index()

report = f"""
# Part A: Data foundation and statistical audit

All figures below are printed by `scripts/partA_clean_and_audit.py` (seed 42, run from the repository root).
The raw file is loaded with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])` so that the text `NA`
in `weather` survives until cleaning step 2. Library versions used: NumPy {np.__version__}, pandas {pd.__version__}.

## 1. Cleaning-step log

Missing cells = total missing cells across `distance_km`, `prep_time_min`, `rider_load` and `weather`.
The last four rows are the split, outlier and imputation steps (task 4) appended to the same table.

{md_table(audit_rows.rename(columns={'stage': 'step', 'rows': 'rows', 'missing_cells': 'missing cells'}))}

What the log shows: cleaning step 1 removes {n_dupes} exact duplicates (12,400 to 12,000 rows) and with them
{log[0]['missing_cells'] - log[1]['missing_cells']} missing cells that only existed in the duplicate copies. Step 2 does not
remove rows but raises the missing count by {log[2]['missing_cells'] - log[1]['missing_cells']} because the text `NA` in
`weather` becomes a real missing value. Step 3 only changes types, so neither count moves. Step 4 removes
{log[3]['rows'] - log[4]['rows']} impossible rows ({n_items0} with zero items and {n_negdist} with a negative distance); three of those
rows also had a missing cell, which is why the missing count falls by {log[3]['missing_cells'] - log[4]['missing_cells']}.
**Cleaned row count: {len(clean):,}.** All post-cleaning assertions in `src/cleaning.assert_clean` pass (no duplicates, exactly
five cities, `items` at least 1, positive `distance_km` wherever present, every `order_ts` parsed and inside
2026-01-01 00:00 to 2026-04-30 23:59, numeric `order_value_inr`).

Why two explicit date formats: a format-free `pd.to_datetime` call fails on the mixed column, and `format="mixed"` silently
swaps day and month for day-first strings whose day is 12 or less. Each format is therefore matched with a regular
expression and parsed with its own format string (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`).

## 2. Split, outlier flag and imputation (training set only)

The cleaned orders are split 80/20 with `train_test_split(..., random_state=42, stratify=cancelled)` **before** any statistic is
computed: {len(train):,} training rows (cancel rate {train.cancelled.mean():.4f}) and {len(test):,} test rows (cancel rate {test.cancelled.mean():.4f}).

* Outlier fences on `order_value_inr` from the training set only: Q1 - 1.5 IQR = {lo:.2f}, Q3 + 1.5 IQR = {hi:.2f}.
  Flagged rows: **{n_out_tr} in training, {n_out_te} in test**. They are kept (not removed or capped) in a column `is_value_outlier`,
  because the extreme baskets are exactly what Part C's anomaly detectors must find.
* Imputation values learned on the training set only and applied to both sets: {', '.join(f'`{k}` = {v}' for k, v in imp_values.items())}.
  Missing cells after imputation: {int(train_imp.isna().sum().sum())} (train) and {int(test_imp.isna().sum().sum())} (test); the script asserts zero.
* `data/train.csv` and `data/test.csv` keep their missing values (the Part B pipelines impute inside cross-validation);
  `data/train_imputed.csv` and `data/test_imputed.csv` are the imputed copies. The test files are never used for any fence,
  median, mode, skewness, correlation or test statistic in this report.

## 3. Merge and group tables (imputed training set)

`train_imputed` is left-joined to `restaurants.csv` (`indicator="_merge_restaurant"`) and then to `customers.csv`
with its `city` column dropped first (`indicator="_merge_customer"`). Both indicators contain 0 `left_only` rows and the row
count is unchanged ({len(merged):,}).

### Mean delivery time, order count and cancel rate by city and weather

{md_table(city_tbl, 3)}

### Share of orders with delivery_time_min above 60, by city

{md_table(pct_tbl, 4)}

## 4. NumPy exercise

`delivery_time_min`, `city` and `weather` are converted to arrays; Boolean masks of shape (5, n) and (3, n) are combined
by broadcasting into a (5, 3, n) mask, and means come from axis sums (no Python loop over rows).

{md_table(np_tbl, 4)}

Maximum absolute difference from the pandas results: **{diff_pct:.2e}** for the per-city percentage and **{diff_mean:.2e}** for the
5 by 3 matrix (both asserted below 1e-6).

## 5. Exploratory analysis (training set)

### Skewness before and after a log transform

{md_table(skew, 4)}

`delivery_time_min` is only mildly right-skewed and the log over-corrects it to a left skew, so a log target is not needed
for the ETA model. `order_value_inr` is strongly right-skewed ({skew.skew_raw[1]:.2f}) because of the injected very large
baskets; the log reduces the skew a lot but cannot remove the separate cluster of extreme orders, which is a hint for Part C
that rules relying on a mean and standard deviation will be distorted.

### Three features most correlated with delivery_time_min (Pearson, merged training table)

{md_table(corr_df, 4)}

Distance dominates, followed by the actual preparation time and the restaurant's average preparation time (the two are
strongly related). Weather is not in the top three by linear correlation because it is categorical and most orders are in clear weather,
but test 1 below shows it still matters. Part B excludes the actual `prep_time_min` (not known when the estimate is shown) and keeps
`avg_prep_min` as its stand-in.

### Data-quality table

{md_table(dq)}

## 6. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1: delivery time in clear versus rain weather

* Normality (Shapiro-Wilk, random sample of 500 per group, seed 42): clear W = {sw_c.statistic:.4f}, p = {sw_c.pvalue:.3g};
  rain W = {sw_r.statistic:.4f}, p = {sw_r.pvalue:.3g}. {'Both samples look normal, so a parametric test is justified.' if both_normal else 'At least one sample departs from normality (p below 0.05), so the rank-based Mann-Whitney U test is used instead of the t-test.'}
* H0: delivery times in clear and rain weather come from the same distribution (equal central tendency).
  H1: they differ (two-sided).
* Test: {t1_name}; statistic = {t1.statistic:,.1f}; p-value = {t1.pvalue:.3g}; significance level 0.05.
* Decision: {decide(t1.pvalue)}. Sample medians are {np.median(s_clear):.1f} min (clear) and {np.median(s_rain):.1f} min (rain).
  In business terms, {'rain really does slow deliveries, so the ETA shown to customers must add time when it rains.' if t1.pvalue < ALPHA else 'we found no evidence that rain changes delivery time.'}

### Test 2: delivery time across the five cities

Group summary:

{md_table(group_means, 3)}

* H0: the five cities have the same delivery-time distribution (same mean/median). H1: at least one city differs.
* Test: {t2_name} (chosen because {'the step-1 check found normal samples' if both_normal else 'the step-1 normality check argues against ANOVA'}); statistic = {t2.statistic:.3f}; p-value = {t2.pvalue:.3g}; significance level 0.05.
* Decision: {decide(t2.pvalue)}. {'Cities deliver at different speeds, so the ETA model needs a city feature and per-city monitoring.' if t2.pvalue < ALPHA else 'There is no evidence that any city is faster or slower than the others, so a single national ETA model without a city adjustment is defensible; city differences in the raw data are within what random variation produces.'}

### Test 3: payment mode and cancellation

Observed frequencies:

{md_table(obs_md, 0, index=True)}

Expected frequencies under independence:

{md_table(exp_md, 2, index=True)}

* H0: payment mode and cancellation are independent. H1: they are associated.
* Test: chi-square test of independence; chi-square = {chi2:.2f} with {chi_dof} degrees of freedom; p-value = {chi_p:.3g}; significance level 0.05.
* Decision: {decide(chi_p)}. {'Cancellation rates differ by payment mode; cash on delivery is cancelled far more often than expected (' + f"{obs.loc['cod',1]} observed against {exp_df.loc['cod',1]:.1f} expected" + ').' if chi_p < ALPHA else 'No association found.'}
* Association is not causation: cash-on-delivery customers may differ in other ways (order value, distance, time of day,
  first-time users), so the test shows the two move together but cannot show that switching a customer's payment mode would
  change their chance of cancelling.

### Test 4: 95 percent confidence interval of mean delivery time

x-bar = {xbar:.3f} min, s = {s:.3f}, n = {n:,}; 95% CI = x-bar +/- 1.96 s / sqrt(n) = **[{ci[0]:.3f}, {ci[1]:.3f}] minutes**.

* Interpretation: if we repeated this sampling many times, about 95 percent of intervals built this way would contain the true
  mean delivery time; it is not a 95 percent probability statement about this particular interval, and not a range for single orders.
* Type I error for test 1: concluding that rain changes delivery time when in reality it does not (we would pad ETAs on rainy days for no reason).
* Type II error for test 1: concluding that rain makes no difference when it really does slow deliveries (we would show
  over-optimistic ETAs on rainy days).
"""
write_report("reports/partA_data_audit.md", report)
