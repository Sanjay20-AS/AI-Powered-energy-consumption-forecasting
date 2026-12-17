# BDG2 Dataset Data Dictionary

## 1. Dataset Overview

The Building Data Genome Project 2 (BDG2) contains energy meter readings, building metadata, and weather observations for non-residential buildings.

The local dataset contains the following files:

| File | Rows | Columns | Description |
|---|---:|---:|---|
| `electricity.csv` | 17,544 | 1,579 | Hourly electricity meter readings |
| `metadata.csv` | 1,636 | 32 | Building characteristics and metadata |
| `weather.csv` | 331,166 | 10 | Weather observations |

**Inspection notes:**
- Dataset dimensions and column information were inspected using Python and pandas.
- Electricity missing-value analysis was performed on the first 1,000 rows only.
- Full-dataset electricity missingness and distributions have not yet been calculated.
- Raw dataset files have not been modified.

## 2. Electricity Data (`electricity.csv`)

**Shape:** 17,544 rows × 1,579 columns

The electricity dataset is stored in wide format.

| Field | Description | Data Type | Unit |
|---|---|---|---|
| `timestamp` | Timestamp associated with each hourly reading | String (to be parsed as datetime) | Date and time |
| Building ID columns | Each building column contains hourly electricity meter readings, with the building ID represented by the column name | Float64 | kWh_sum (hourly energy consumption) |

**Important observations:**
- The dataset contains 1,578 building electricity meter columns.
- Each row represents an hourly observation.
- The first 1,000 rows contained 66,713 missing values out of 1,579,000 inspected cells, approximately 4.22%.
- This missing-value percentage applies only to the inspected sample, not the complete dataset.
- The raw electricity file has not been reshaped or modified.

## 3. Building Metadata (`metadata.csv`)

**Shape:** 1,636 rows × 32 columns

Each row represents one building.

| Column | Description |
|---|---|
| `building_id` | Building identifier |
| `site_id` | Site identifier |
| `building_id_kaggle` | Building identifier used in the original competition |
| `site_id_kaggle` | Site identifier used in the original competition |
| `primaryspaceusage` | Primary building space usage |
| `sub_primaryspaceusage` | More detailed space usage category |
| `sqm` | Building floor area in square metres |
| `sqft` | Building floor area in square feet |
| `lat` | Building latitude |
| `lng` | Building longitude |
| `timezone` | Building time zone |
| `electricity` | Electricity meter availability indicator |
| `hotwater` | Hot water meter availability indicator |
| `chilledwater` | Chilled water meter availability indicator |
| `steam` | Steam meter availability indicator |
| `water` | Water meter availability indicator |
| `irrigation` | Irrigation meter availability indicator |
| `solar` | Solar meter availability indicator |
| `gas` | Gas meter availability indicator |
| `industry` | Building industry classification |
| `subindustry` | More detailed industry classification |
| `heatingtype` | Building heating system type |
| `yearbuilt` | Year the building was constructed |
| `date_opened` | Building opening date |
| `numberoffloors` | Number of floors |
| `occupants` | Occupancy information |
| `energystarscore` | ENERGY STAR score, where available |
| `eui` | Energy Use Intensity |
| `site_eui` | Site Energy Use Intensity |
| `source_eui` | Source Energy Use Intensity |
| `leed_level` | LEED certification level |
| `rating` | Building rating information |

**Important observations:**
- The dataset contains 1,636 building records.
- Meter availability fields indicate whether the corresponding meter type is available. A `Yes` indicates availability; a missing value indicates that the meter type is not available for that building.
- Building floor-area and energy-intensity fields should retain their documented units when used in later analysis.
- Some metadata fields may contain missing values.

## 4. Weather Data (`weather.csv`)

**Shape:** 331,166 rows × 10 columns

| Column | Description |
|---|---|
| `timestamp` | Weather observation timestamp |
| `site_id` | Site identifier |
| `airTemperature` | Outdoor air temperature |
| `cloudCoverage` | Cloud coverage |
| `dewTemperature` | Dew-point temperature |
| `precipDepth1HR` | Precipitation depth over one hour |
| `precipDepth6HR` | Precipitation depth over six hours |
| `seaLvlPressure` | Sea-level atmospheric pressure |
| `windDirection` | Wind direction |
| `windSpeed` | Wind speed |

**Important observations:**
- Weather records are associated with sites through `site_id`.
- Weather data may be useful for future feature engineering.
- Units, missing-value patterns, and timestamp alignment will be examined before using weather data in the forecasting pipeline.

## 5. Data Quality and Limitations

The following checks have been performed or identified for future work:

- Dataset dimensions and column names inspected.
- Data types inspected.
- Sample records inspected.
- Initial missing-value analysis performed on a 1,000-row electricity sample.
- Full electricity missingness analysis remains pending.
- Duplicate timestamp checks remain pending.
- Negative and unusual electricity readings require investigation.
- Timestamp parsing and alignment require validation.
- Weather and electricity timestamp alignment requires further investigation.

## 6. Units and Interpretation

Electricity meter readings are documented as `kWh_sum`, representing hourly energy consumption.

Other measurement units should be verified against the original BDG2 documentation before being used in calculations or visualizations.

## 7. Next Steps

The next development phase will focus on preprocessing:

1. Validate and parse timestamps.
2. Examine missing values in the selected electricity data.
3. Check duplicate timestamps and unusual readings.
4. Prepare a clean, documented dataset for exploratory analysis.
5. Preserve the original raw dataset without modification.

