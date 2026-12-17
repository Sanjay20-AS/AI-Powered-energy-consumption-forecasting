# Phase 8 — Virtual Simulation Report

## 1. Simulation Objective
Simulate future hourly electricity consumption for `Hog_office_Betsy` over **24-hour**, **48-hour**, and **168-hour (7-day)** horizons using the saved Phase 6 Linear Regression model (`models/selected_model.joblib`) without retraining.

> **Important Notice:** Simulated forecasts are model-generated projections, **not** actual future measurements.

## 2. Historical Dataset & Recursive Procedure
- **Historical Data:** `data/processed/selected_building_electricity.csv` (`17,544` hourly observations ending `2017-12-31 23:00:00`).
- **First Forecast Timestamp:** `2018-01-01 00:00:00`
- **Recursive Loop:** At each step `t -> t + 1h`, the simulator constructs all 19 Phase 5 features from historical/previously predicted values up to `t`, predicts `t + 1h`, validates finiteness, applies a non-negative clipping policy (`max(0.0, pred)`), and appends the prediction to the history series.

## 3. Horizon Summary Statistics
| Horizon | Start Timestamp | End Timestamp | Total (kWh) | Mean (kWh) | Min (kWh) | Max (kWh) |
|---|---|---|---:|---:|---:|---:|
| **24h** | `2018-01-01 00:00:00` | `2018-01-01 23:00:00` | 7,305.67 | 304.40 | 165.42 | 453.87 |
| **48h** | `2018-01-01 00:00:00` | `2018-01-02 23:00:00` | 14,111.06 | 293.98 | 150.81 | 453.87 |
| **168h (7-Day)** | `2018-01-01 00:00:00` | `2018-01-07 23:00:00` | 34,371.80 | 204.59 | 0.00 | 453.87 |

## 4. Saved Visualizations (`reports/figures/`)
- `simulation_24h_forecast.png`
- `simulation_48h_forecast.png`
- `simulation_7day_forecast.png`
- `simulation_forecast_comparison.png`

## 5. Limitations & Recursive Error Propagation
- **Recursive Error Propagation:** Because each predicted hour feeds into subsequent lags (`1h`, `24h`) and rolling windows (`24h`, `168h`), small errors accumulate over longer horizons (e.g., 168h), causing the forecast to drift downward and trigger non-negative clipping (`0.00 kWh` minimum).
- **No Weather Inputs:** Weather forecasts are not included.
