# Model card: delivery-time (ETA) regression

* **Model:** Lasso ({"alpha": 0.01519911082952933}) inside a scikit-learn pipeline `build_features -> ColumnTransformer -> model`.
  Version `eta-bb61a79e`; file `models/eta_pipeline.joblib`, SHA-256 `bb61a79e07ffeb5ea03f4ca5f887986c4a291a89d18ae39d6175f90ef84c3dc0`.
* **Intended use:** the delivery-time estimate shown to a customer when an order is placed, in the five launch cities. Not intended for rider
  pay, rider performance assessment or any decision about an individual rider or customer.
* **Training data:** `data/train.csv`, 9,568 synthetic orders (January to April 2026) from the Part A split; target `delivery_time_min`.
  Inputs: restaurant_id, order_ts, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used plus restaurant attributes; `prep_time_min` excluded because it is not known at order time.

## Metrics (test set, 2,392 orders)

| metric | value |
|---|---|
| RMSE (min) | 5.569 |
| MAE (min) | 4.151 |
| R-squared | 0.8574 |
| baseline RMSE (training mean) | 14.750 |

By city:

| city | rmse |
|---|---|
| Bengaluru | 5.319 |
| Delhi | 5.419 |
| Hyderabad | 5.420 |
| Mumbai | 5.413 |
| Pune | 6.240 |

By distance band:

| band | rmse |
|---|---|
| distance missing | 14.072 |
| long (>=7 km) | 6.294 |
| medium (3-7 km) | 4.955 |
| short (<3 km) | 4.349 |

## Limitations

Errors grow with distance and are largest when `distance_km` is missing; the model has no live traffic, no actual kitchen time and no data
outside January to April, so festival peaks and new cities are out of scope. Data are synthetic.

## Ethical considerations

An optimistic ETA shifts frustration onto riders, who may feel pressure to drive unsafely; the estimate should be shown as a range for long
trips and must never be used to penalise riders. No personal data are inputs; city is used only as an operational context feature.
