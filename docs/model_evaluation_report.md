# Phase 7 — Model Evaluation and Error Analysis Report

## 1. Objective and Methodology
This report evaluates the selected Phase 6 model (`linear_regression` with `StandardScaler`) on the **validation set only** (`2,606` hourly observations, `2017-05-28 18:00:00` to `2017-09-14 07:00:00`) without retraining, tuning, or touching the test set. Residuals are defined as $\text{residual} = \text{actual} - \text{predicted}$.

## 2. Validation Metrics & Baseline Comparison
| Model / Baseline | Validation MAE (kWh) | Validation RMSE (kWh) | Validation R² |
|---|---:|---:|---:|
| **Linear Regression (Selected)** | **81.5714** | **125.8048** | **0.9395** |
| Persistence (`consumption_at_origin`) | 95.2636 | 142.2059 | 0.9228 |
| Seasonal-Naive (`24h`) | 317.1705 | 423.7182 | 0.3142 |

- **Mean Validation Residual:** `+3.2933 kWh` (slight overall underprediction on average).
- *(Note: Previously reported Phase 6 test-set metrics for `linear_regression` were `MAE = 26.2888 kWh`, `RMSE = 51.4057 kWh`, `R² = 0.9803`.)*

## 3. Time-Based Error Analysis (Validation Set)
- **By Hour of Day:** Highest errors occur during morning ramp-up (`09:00`: `MAE 135.17 kWh`, `RMSE 205.04 kWh`, `mean_residual +95.42 kWh`; `08:00`: `MAE 110.01 kWh`, `mean_residual +73.50 kWh`; `13:00`: `MAE 107.45 kWh`).
- **Weekday vs. Weekend:**
  - **Weekday (`1,881` hrs):** `MAE 84.91 kWh`, `RMSE 129.67 kWh`, `mean_residual +5.09 kWh`
  - **Weekend (`725` hrs):** `MAE 72.92 kWh`, `RMSE 115.18 kWh`, `mean_residual -1.38 kWh`
- **By Month:**
  - May (`n=77`): `MAE 42.06 kWh` | June (`n=720`): `81.25 kWh` | July (`n=744`): `97.05 kWh` | August (`n=744`): `77.27 kWh` | September (`n=321`): `65.85 kWh`.

## 4. Saved Visualizations (`reports/figures/`)
- `eval_actual_vs_predicted.png`
- `eval_residual_distribution.png`
- `eval_residuals_over_time.png`
- `eval_abs_error_by_hour.png`
- `eval_mae_by_day_of_week.png`
- `eval_mae_by_month.png`

## 5. Strengths, Limitations & Recommendations
- **Strengths:** Outperforms both baselines on validation MAE and RMSE; captures overall load level (`R² = 0.9395`).
- **Limitations:** Underpredicts sharp morning occupancy/HVAC ramp-ups (`08:00–09:00`) and exhibits higher error during peak summer (`July`).
- **Recommendations:** Incorporate cleaned site-level weather features (temperature) and interaction/non-linear terms in future iterations.
