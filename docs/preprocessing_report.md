# Phase 3 — Data Preprocessing Report

## 1. Dataset Files Used
- **Raw Electricity Data:** `data/raw/bdg2/electricity.csv` (~174.2 MB, `17,544` rows × `1,579` columns: `timestamp` + `1,578` building meter columns).
- **Raw Files Preserved:** All raw files under `data/raw/bdg2/` were read-only inputs and remain unmodified.

## 2. Inspection Approach
- To avoid unnecessary memory pressure on the ~174 MB wide CSV, `inspect_electricity_quality()` in `src/data/preprocess.py` reads `electricity.csv` in chunks of `2,000` rows.
- Per-building completeness, negative-value counts, zero-value counts, and basic distribution statistics (`min`, `max`, `mean`, `std`) are accumulated across chunks without converting all 1,578 columns to long format.
- Once a single building is selected, `load_and_validate_building()` loads only `["timestamp", building_id]` for detailed timestamp and reading validation.

## 3. Selected Building & Justification
- **Selected Building ID:** `Hog_office_Betsy`
- **Why Selected:**
  - **100.0% completeness:** `17,544` valid readings out of `17,544` rows (`0` missing values).
  - **Zero anomalies:** `0` negative readings, `0` zero readings, `0` invalid or duplicate timestamps, and `0` missing hourly intervals.
  - **Meaningful variation:** Standard deviation of `482.45 kWh` (range `86.46` to `2,522.58 kWh`, mean `654.09 kWh`), indicating active, realistic office building consumption suitable for forecasting.

### Top 5 Candidate Buildings Comparison
| Building ID | Valid Readings | Missing % | Negative Count | Zero Count | Mean (kWh) | Std (kWh) |
|---|---:|---:|---:|---:|---:|---:|
| `Hog_office_Betsy` | 17,544 | 0.0% | 0 | 0 | 654.09 | 482.45 |
| `Hog_office_Lavon` | 17,544 | 0.0% | 0 | 0 | 268.53 | 435.63 |
| `Hog_education_Casandra` | 17,544 | 0.0% | 0 | 0 | 1,079.30 | 401.17 |
| `Hog_public_Kevin` | 17,544 | 0.0% | 0 | 0 | 548.65 | 364.99 |
| `Hog_office_Gustavo` | 17,544 | 0.0% | 0 | 0 | 531.27 | 357.84 |

## 4. Timestamp & Reading Validation (`Hog_office_Betsy`)
- **Timestamp Range:** `2016-01-01 00:00:00` to `2017-12-31 23:00:00`
- **Number of Observations:** `17,544`
- **Invalid Timestamps:** `0`
- **Duplicate Timestamps:** `0`
- **Missing Hourly Intervals:** `0` (continuous 1-hour frequency across 2016–2017)
- **Missing Readings:** `0` (`0.0%`)
- **Non-Numeric Coerced Readings:** `0`
- **Negative Readings:** `0`
- **Zero Readings:** `0`
- **Unusually High Readings:** Assessed using `Q3 + 3 * IQR` (`2,450.1502 kWh`). `23` readings exceeded this threshold (max `2,522.584 kWh`). These were **not** removed, as peak office demand can legitimately exceed 3×IQR.
- **Excluded Records:** `0` records excluded.
- **Naming Convention:** BDG2 documents electricity meter readings in `kWh_sum`; the output column is named `electricity_kwh` for clarity.

## 5. Processed Output
- **Output CSV:** `data/processed/selected_building_electricity.csv` (`17,544` rows × `3` columns: `timestamp`, `building_id`, `electricity_kwh`, no index column).
- **Machine-Readable Summary:** `data/processed/preprocessing_summary.json`

## 6. Checks Performed vs. Not Yet Performed
- **Performed in Phase 3:**
  - Chunked building-level completeness and quality screening across all 1,578 buildings.
  - Timestamp parsing, chronological sorting, duplicate detection, and hourly interval gap detection.
  - Validation of missing, non-numeric, negative, zero, and high-outlier readings.
- **Not Yet Performed (Out of Scope for Phase 3):**
  - Exploratory data analysis (seasonal decomposition, autocorrelation, weekday/weekend profiles).
  - Weather data merging (`weather.csv`) or metadata enrichment (`metadata.csv`).
  - Feature engineering, imputation, or model training.

## 7. Known Limitations
- Timezone metadata from `metadata.csv` was not applied; timestamps are preserved as recorded in `electricity.csv`.
- The `23` high readings above `2,450.15 kWh` are flagged for awareness in Phase 4 (EDA) but retained as-is.
