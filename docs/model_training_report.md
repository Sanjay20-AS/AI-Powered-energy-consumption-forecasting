# Phase 6 — Model Training and Evaluation Report

## 1. Dataset Validation Results
- **Input:** `data/processed/energy_features.csv` (`17,375` rows × `23` columns)
- **Validation:** Chronological order verified, `0` duplicate `forecast_origin_timestamp` values, `0` missing values, and all `target_timestamp == forecast_origin_timestamp + 1 hour`.
- **Predictive Features:** `19` approved Phase 5 features (`forecast_origin_timestamp`, `target_timestamp`, `building_id`, and `target_electricity_kwh` excluded from `X`).

## 2. Chronological Data Splitting
| Split | Rows | Share | Origin Timestamp Range |
|---|---:|---:|---|
| Train | 12,162 | 70.0% | `2016-01-08 00:00:00` to `2017-05-28 17:00:00` |
| Validation | 2,606 | 15.0% | `2017-05-28 18:00:00` to `2017-09-14 07:00:00` |
| Test | 2,607 | 15.0% | `2017-09-14 08:00:00` to `2017-12-31 22:00:00` |

## 3. Evaluation Metrics
- **MAE (Mean Absolute Error, kWh):** Average absolute forecast error; primary selection metric.
- **RMSE (Root Mean Squared Error, kWh):** Square root of average squared error; penalizes large errors more heavily; secondary selection metric.
- **R² (Coefficient of Determination, unitless):** Proportion of target variance explained by the model.

## 4. Validation Results (Model Selection)
| Model / Baseline | Validation MAE (kWh) | Validation RMSE (kWh) | Validation R² |
|---|---:|---:|---:|
| Persistence (`t`) | 95.2636 | 142.2059 | 0.9228 |
| Seasonal-Naive (`t - 24h`) | 317.1705 | 423.7182 | 0.3142 |
| **Linear Regression (Selected)** | **81.5714** | **125.8048** | **0.9395** |
| Random Forest (`random_state=42`) | 84.8603 | 126.4636 | 0.9389 |
| XGBoost (`random_state=42`) | 86.6035 | 129.4029 | 0.9360 |

**Selection Reasoning:** `linear_regression` (with `StandardScaler` fit only on training data) achieved the lowest validation MAE (`81.5714 kWh`) and lowest validation RMSE (`125.8048 kWh`), outperforming both baselines and tree-based models.

## 5. Final Test Set Evaluation (Evaluated Once)
| Model / Baseline | Test MAE (kWh) | Test RMSE (kWh) | Test R² |
|---|---:|---:|---:|
| Persistence (`t`) | 26.2889 | 55.6887 | 0.9769 |
| Seasonal-Naive (`t - 24h`) | 105.5754 | 209.4581 | 0.6726 |
| **Linear Regression (Selected)** | **26.2888** | **51.4057** | **0.9803** |

## 6. Reproducibility & Saved Artifacts
- Random seed `random_state=42` used for `RandomForestRegressor` and `XGBRegressor`.
- Saved artifacts: `models/selected_model.joblib`, `models/model_metadata.json`, `models/training_summary.json`.

## 7. Limitations
- Validation spans summer/early-autumn (`2017-05-28` to `2017-09-14`) where cooling demand is higher and more volatile (`MAE = 81.57 kWh`), whereas the test set spans autumn/winter (`2017-09-14` to `2017-12-31`) where consumption is lower and smoother (`MAE = 26.29 kWh`).
- Weather variables are not yet included.
