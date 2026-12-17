# Phase 5 — Feature Engineering Report

## 1. Forecasting Problem Definition
- **Task:** Next-hour (`t + 1 hour`) electricity consumption forecasting for `Hog_office_Betsy`.
- **Forecast Origin (`t`):** `forecast_origin_timestamp`
- **Target Timestamp (`t + 1h`):** `target_timestamp`
- **Target Value:** `target_electricity_kwh` (electricity consumption at `target_timestamp`).

## 2. Engineered Features (19 Total)

### Calendar Features (computed on `target_timestamp`)
| Feature | Description |
|---|---|
| `target_hour` | Hour of day (`0`–`23`) |
| `target_day_of_week` | Day of week (`0` = Monday … `6` = Sunday) |
| `target_day_of_month` | Day of month (`1`–`31`) |
| `target_month` | Month of year (`1`–`12`) |
| `target_is_weekend` | Binary indicator (`1` if Saturday/Sunday, else `0`) |
| `target_hour_sin`, `target_hour_cos` | $\sin(2\pi \cdot \text{hour} / 24)$, $\cos(2\pi \cdot \text{hour} / 24)$ |
| `target_day_sin`, `target_day_cos` | $\sin(2\pi \cdot \text{day\_of\_week} / 7)$, $\cos(2\pi \cdot \text{day\_of\_week} / 7)$ |
| `target_month_sin`, `target_month_cos` | $\sin(2\pi \cdot (\text{month} - 1) / 12)$, $\cos(2\pi \cdot (\text{month} - 1) / 12)$ |

### Historical Consumption (Lag) Features
- `consumption_at_origin`: Reading at `t`
- `consumption_1h_before_origin`: Reading at `t - 1 hour`
- `consumption_24h_before_origin`: Reading at `t - 24 hours`
- `consumption_168h_before_origin`: Reading at `t - 168 hours` (1 week prior)

### Rolling Statistical Features (up to and including `t`, `min_periods = window`)
- `rolling_mean_24h`, `rolling_std_24h`: 24-hour rolling mean and sample standard deviation (`ddof=1`) ending at `t`
- `rolling_mean_168h`, `rolling_std_168h`: 168-hour rolling mean and sample standard deviation (`ddof=1`) ending at `t`

## 3. Leakage Prevention & Continuity
- `build_features()` in `src/features/feature_engineering.py` reindexes the input onto a complete 1-hour `pd.date_range` grid **without** imputing missing values.
- All lag, rolling, and target lookups use explicit timestamp mapping (`(origin_ts - Timedelta).map(hourly_series)` and `target_ts.map(hourly_series)`), ensuring missing hours never cause positional shifts.
- Future values (`> t`) are never included in any input feature.

## 4. Dataset Dimensions & Rows Removed
- **Input (`data/processed/selected_building_electricity.csv`):** `17,544` rows
- **Output (`data/processed/energy_features.csv`):** `17,375` rows × `23` columns (`forecast_origin_timestamp`, `target_timestamp`, `building_id`, `19` features, `target_electricity_kwh`)
- **Rows Removed:** `169` (`168` initial hours lacking full 168h history + `1` final hour `2017-12-31 23:00:00` lacking a next-hour target).
- **Missing Grid Hours:** `0`

## 5. Automated Test Results
- Ran `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`: **10/10 tests passed** (`6` in `tests/test_features.py` + `4` in `tests/test_preprocess.py`) in `0.994s`.

## 6. Limitations
- Weather variables were excluded because Phase 4 identified `2` duplicate and `4` missing weather timestamps for `site_id = Hog`.
