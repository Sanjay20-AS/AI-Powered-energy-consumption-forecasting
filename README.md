# AI-Powered Energy Consumption Forecasting System

## Project Overview
The AI-Powered Energy Consumption Forecasting System is a modular Python project aimed at analyzing historical energy usage patterns, engineering relevant temporal and environmental features, training machine learning forecasting models, simulating consumption scenarios, and presenting insights through an interactive dashboard.

## Problem Statement
Accurate energy consumption forecasting is essential for grid stability, cost optimization, and sustainable resource planning. Manual or static estimation methods often fail to capture complex temporal trends, seasonal variations, and external factors. This project aims to build a structured, data-driven forecasting pipeline to address these challenges.

## Project Objectives
- Establish a clean, modular, and maintainable Python codebase.
- Prepare a structured pipeline for raw, processed, and simulated energy datasets.
- Develop and evaluate machine learning models for energy consumption forecasting.
- Support scenario-based energy consumption simulation.
- Provide an interactive dashboard for visualizing forecasts and simulation results.

## Planned Features
- Data ingestion and preprocessing (`src/data/`)
- Feature engineering for time-series and contextual variables (`src/features/`)
- Forecasting model training and evaluation (`src/models/`)
- Consumption scenario simulation (`src/simulation/`)
- Interactive visualization dashboard (`dashboard/`)
- Automated unit and integration tests (`tests/`)

## Planned Technology Stack
- **Language:** Python 3.11
- **Data Processing & Analysis:** pandas, numpy, scipy, pyarrow
- **Machine Learning & Statistics:** scikit-learn, xgboost, statsmodels
- **Visualization & Dashboard:** matplotlib, seaborn, altair, streamlit
- **Notebooks & Exploration:** jupyter, jupyterlab, ipykernel

## Initial Project Structure
```text
AI-powered-energy-consumption-forecasting/
├── data/
│   ├── raw/
│   ├── processed/
│   └── simulated/
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   └── __init__.py
│   ├── features/
│   │   └── __init__.py
│   ├── models/
│   │   └── __init__.py
│   ├── simulation/
│   │   └── __init__.py
│   └── utils/
│       └── __init__.py
├── models/
├── dashboard/
├── reports/
├── tests/
├── docs/
├── .gitignore
├── README.md
└── requirements.txt
```

## Local Setup Instructions (Windows / PowerShell)
1. Open the project folder in VS Code.
2. Activate the existing virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Verify Python is running from `.venv`:
   ```powershell
   python --version
   ```
4. (Optional) If setting up on a new machine, install dependencies from `requirements.txt`:
   ```powershell
   pip install -r requirements.txt
   ```

## Project Status
**Phase 9 — Interactive Streamlit Dashboard Integration (Completed)**

- **Phase 1:** Project structure, `.gitignore`, `README.md`, and `requirements.txt` initialized.
- **Phase 2:** Locally downloaded Building Data Genome Project 2 (BDG2) files (`electricity.csv`, `metadata.csv`, `weather.csv`) verified under `data/raw/bdg2/` and documented in `docs/dataset_sources.md` and `docs/data_dictionary.md`.
- **Phase 3:** Implemented `src/data/preprocess.py`, selected `Hog_office_Betsy` based on data-quality evidence, generated `data/processed/selected_building_electricity.csv`, and documented findings in `docs/preprocessing_report.md`.
- **Phase 4:** Completed exploratory data analysis in `notebooks/03_exploratory_data_analysis.ipynb`, generated 9 figures in `reports/figures/`, and documented findings in `docs/eda_report.md`.
- **Phase 5:** Implemented leakage-free next-hour feature engineering in `src/features/feature_engineering.py`, generated `data/processed/energy_features.csv` (`17,375` rows, `19` features), and added unit tests in `tests/test_features.py`.
- **Phase 6:** Implemented `src/models/train.py`, evaluated baselines and ML models chronologically, selected `linear_regression` (Val MAE: `81.57 kWh`, Test MAE: `26.29 kWh`, Test R²: `0.9803`), saved artifacts under `models/`, and added unit tests in `tests/test_models.py`.
- **Phase 7:** Implemented `src/models/evaluate.py` for validation error analysis, generated 6 evaluation figures in `reports/figures/`, documented findings in `docs/model_evaluation_report.md`, and added unit tests in `tests/test_evaluation.py`.
- **Phase 8:** Implemented recursive 24h/48h/168h simulation in `src/simulation/forecast_simulator.py`, generated 4 simulation figures in `reports/figures/`, documented results in `docs/simulation_report.md`, and added unit tests in `tests/test_simulation.py`.
- **Phase 9:** Built the interactive Streamlit dashboard (`dashboard/app.py`, `dashboard/components.py`, `dashboard/data_loader.py`), documented in `docs/dashboard_report.md`, and added tests in `tests/test_dashboard.py`.

### Launching the Dashboard Locally
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

### Running Phase 6 Model Training
```powershell
.\.venv\Scripts\python.exe -m src.models.train
```

### Running Phase 3 Preprocessing
```powershell
.\.venv\Scripts\python.exe -m src.data.preprocess
```

**Next Phase:** Phase 3 — Data Preprocessing.