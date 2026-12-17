# Phase 4 — Exploratory Data Analysis (EDA) Report

## 1. Project and Dataset Overview

- **Project:** AI-Powered Energy Consumption Forecasting System (Option A: Single Building Forecasting)
- **Selected Building:** `Hog_office_Betsy` (`site_id`: `Hog`, `primaryspaceusage`: `Office`, `sqm`: `23,175.3`, `timezone`: `US/Central`)
- **Dataset:** `data/processed/selected_building_electricity.csv` (`17,544` hourly observations, `2016-01-01 00:00:00` to `2017-12-31 23:00:00`).

## 2. Analysis Methodology

Exploratory analysis was conducted in [`notebooks/03_exploratory_data_analysis.ipynb`](../notebooks/03_exploratory_data_analysis.ipynb) using `pandas`, `numpy`, `matplotlib`, and `seaborn`. All original raw and processed files were left untouched; analysis-specific DataFrames were created in memory.

## 3. Initial Data Validation Results

- **Shape:** `(17544, 3)` (`timestamp`, `building_id`, `electricity_kwh`)
- **Invalid timestamps:** `0`
- **Duplicate timestamps:** `0`
- **Missing `electricity_kwh`:** `0` (`100.0%` completeness)
- **Chronological order:** `True` (`is_monotonic_increasing == True`)

## 4. Overall Consumption Statistics

- **Total cumulative consumption (2016–2017):** `11,475,365.26 kWh`
- **Mean hourly consumption:** `654.09 kWh`
- **Median hourly consumption:** `439.71 kWh`
- **Standard deviation:** `482.47 kWh`
- **Minimum:** `86.46 kWh`
- **25th percentile (Q1):** `330.35 kWh`
- **75th percentile (Q3):** `860.30 kWh`
- **Maximum:** `2,522.58 kWh`
- **Range:** `2,436.12 kWh`

Saved visualizations:
- `reports/figures/consumption_distribution.png`
- `reports/figures/consumption_boxplot.png`
- `reports/figures/hourly_time_series.png`

## 5. Hourly Consumption Findings

- **Peak average hour:** `16:00` (`817.58 kWh`)
- **Lowest average hour:** `05:00` (`480.03 kWh`)
- Consumption rises during morning hours, peaks in the afternoon, and declines overnight.

Saved visualizations:
- `reports/figures/hourly_consumption_pattern.png`
- `reports/figures/daily_consumption_trend.png`

## 6. Daily, Weekly, and Weekday vs. Weekend Findings

- **Convention:** Weekday = Monday–Friday (`dayofweek < 5`); Weekend = Saturday–Sunday (`dayofweek >= 5`).
- **Average hourly consumption by day of week:**
  - Monday: `686.54 kWh`
  - Tuesday: `710.19 kWh`
  - Wednesday: `708.19 kWh`
  - Thursday: `654.10 kWh`
  - Friday: `658.42 kWh`
  - Saturday: `601.36 kWh`
  - Sunday: `561.18 kWh`
- **Weekday (`12,504` hours):** Mean `683.44 kWh`, Median `448.79 kWh`, Std `507.13 kWh`.
- **Weekend (`5,040` hours):** Mean `581.27 kWh`, Median `420.74 kWh`, Std `405.98 kWh`.
- **Weekday – Weekend mean difference:** `102.17 kWh` higher on weekdays, approximately `17.58%` higher relative to the weekend mean.

Saved visualization:
- `reports/figures/weekday_weekend_comparison.png`

## 7. Monthly and Seasonal Findings

- **Seasonal Convention:** Winter (Dec–Feb), Spring (Mar–May), Summer (Jun–Aug), Autumn (Sep–Nov).
- **Seasonal hourly averages:**
  - **Summer (`4,416` hrs):** Mean `1,195.96 kWh`, Median `1,165.00 kWh`, Std `492.07 kWh`
  - **Autumn (`4,368` hrs):** Mean `574.51 kWh`, Median `433.93 kWh`, Std `408.04 kWh`
  - **Spring (`4,416` hrs):** Mean `526.33 kWh`, Median `432.31 kWh`, Std `284.50 kWh`
  - **Winter (`4,344` hrs):** Mean `313.14 kWh`, Median `305.77 kWh`, Std `81.33 kWh`
- **Seasonal count verification:** The four seasonal groups account for all `17,544` observations, with no observations omitted or counted more than once.
- **Weighted seasonal mean:** `654.0906 kWh`, matching the overall hourly mean.
- **Limitation:** The dataset covers only two annual cycles (2016–2017), so these figures describe the observed period rather than long-term climatological norms.

Saved visualizations:
- `reports/figures/monthly_consumption_trend.png`
- `reports/figures/seasonal_consumption_comparison.png`

## 8. Outlier Investigation

- **Threshold (`Q3 + 3 × IQR`):** `2,450.1502 kWh` (`Q1 = 330.3512`, `Q3 = 860.3010`, `IQR = 529.9497`).
- **Flagged readings:** `23` observations between `2016-07-11 13:00:00` and `2017-09-22 20:00:00`.
- **Top readings:** `2,522.584 kWh` (`2016-07-11 16:00:00`), `2,522.210 kWh` (`2017-09-22 16:00:00`), `2,520.742 kWh` (`2017-09-22 17:00:00`).
- **Handling:** All observations were retained without deletion. These readings occur during summer/early-autumn afternoon peaks. They may be consistent with high cooling demand, but this interpretation is not confirmed by the available analysis; they should not automatically be treated as sensor errors.

Saved visualization:
- `reports/figures/consumption_outliers.png`

## 9. Weather Alignment and Analysis

- `Hog_office_Betsy` maps to `site_id = Hog` (`US/Central`).
- **Weather rows for site `Hog`:** `17,542`.
- **Unique weather timestamps:** `17,540`.
- **Duplicate weather timestamp rows:** `2`.
- **Missing hourly timestamps:** `4`.
- **Matched unique electricity timestamps:** `17,540 / 17,544` (`99.98%`).

**Clarification of the original join count:** The earlier inner-join result of `17,542 / 17,544` (`99.99%`) counted two duplicate weather timestamp rows as additional matches. It therefore did not represent the number of distinct electricity timestamps matched. The verified unique-timestamp match is `17,540 / 17,544` (`99.98%`).

**Reason for skipping weather correlation:** Although the timestamp coverage is high, duplicate weather timestamps and missing hourly timestamps prevent a strict one-to-one hourly alignment. Weather correlation plots were therefore **skipped** in Phase 4 rather than relying on a potentially duplicated or misleading merge.

The duplicate and missing weather timestamps should be investigated and handled explicitly before weather variables are considered for feature engineering in Phase 5.

## 10. Key Findings & Implications for Forecasting

- Strong diurnal (`05:00` trough vs. `16:00` peak), weekly (weekday mean approximately `102.17 kWh` higher than weekend), and seasonal (Summer mean `1,195.96 kWh` vs. Winter `313.14 kWh`) patterns are present.
- Calendar features (hour of day, day of week, month/season, weekend indicator) and lag/rolling features are promising candidates for Phase 5 feature engineering.
- Weather variables should not be incorporated until timestamp alignment has been validated and duplicate/missing records have been addressed.

