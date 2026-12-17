# Phase 9 — Interactive Streamlit Dashboard Report

## 1. Dashboard Architecture
- [`dashboard/app.py`](../dashboard/app.py): Main Streamlit entry point with sidebar navigation and error handling.
- [`dashboard/components.py`](../dashboard/components.py): Modular page renderers for all 5 sections.
- [`dashboard/data_loader.py`](../dashboard/data_loader.py): Cached data/model loaders (`@st.cache_data`, `@st.cache_resource`) and aggregation helpers.

## 2. Navigation Sections
1. **Overview:** KPI cards (`building_id`, observation count, date range, mean hourly load, total consumption), historical trend chart, and workflow summary.
2. **Historical Analysis:** Interactive date-range filter, hourly time series, hour-of-day profile, day-of-week profile, monthly trend, weekday vs. weekend comparison, and consumption histogram.
3. **Model Performance:** Phase 6 validation and test metrics (`Linear Regression` vs. Persistence and Seasonal-Naive baselines) plus all 6 Phase 7 evaluation figures.
4. **Future Forecasting:** Interactive 24h / 48h / 168h recursive simulation reusing `src/simulation/forecast_simulator.py`, with explicit simulation warnings and clipping count.
5. **About the Project:** Objective, BDG2 dataset provenance, stack, limitations, and GitHub repository link.

## 3. Local Launch Command
Run from the project root:
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

## 4. Testing Results
- Covered by `tests/test_dashboard.py` (including `streamlit.testing.v1.AppTest` smoke test) alongside all Phase 3, 5, 6, 7, and 8 unit tests.
