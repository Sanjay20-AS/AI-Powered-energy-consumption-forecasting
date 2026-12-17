"""Model training and evaluation pipeline for next-hour electricity forecasting.

Trains and evaluates baseline and ML models on the Phase 5 feature dataset
using strict chronological splitting (70% train / 15% validation / 15% test)
with zero temporal leakage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


DEFAULT_FEATURES_PATH = Path("data/processed/energy_features.csv")
DEFAULT_MODEL_PATH = Path("models/selected_model.joblib")
DEFAULT_METADATA_PATH = Path("models/model_metadata.json")
DEFAULT_SUMMARY_PATH = Path("models/training_summary.json")

NON_FEATURE_COLUMNS = [
    "forecast_origin_timestamp",
    "target_timestamp",
    "building_id",
    "target_electricity_kwh",
]
TARGET_COLUMN = "target_electricity_kwh"


def load_and_validate_features(csv_path: Path | str) -> pd.DataFrame:
    """Load Phase 5 feature dataset and validate integrity."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    for col in NON_FEATURE_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    if df.isna().any().any():
        raise ValueError("Feature dataset contains missing values.")

    df["forecast_origin_timestamp"] = pd.to_datetime(
        df["forecast_origin_timestamp"], errors="raise"
    )
    df["target_timestamp"] = pd.to_datetime(df["target_timestamp"], errors="raise")

    if not df["forecast_origin_timestamp"].is_monotonic_increasing:
        raise ValueError("Dataset is not sorted chronologically.")
    if df["forecast_origin_timestamp"].duplicated().any():
        raise ValueError("Duplicate forecast_origin_timestamp values found.")

    diffs = df["target_timestamp"] - df["forecast_origin_timestamp"]
    if not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError("Not all target_timestamp values equal origin + 1 hour.")

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return approved predictive feature columns."""
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS]


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame chronologically into train, validation, and test sets."""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    return train_df, val_df, test_df


def evaluate_predictions(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R²."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def evaluate_baselines(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate Persistence and Seasonal-Naive baselines on validation and test."""
    baselines = {
        "persistence": "consumption_at_origin",
        "seasonal_naive_24h": "consumption_24h_before_origin",
    }
    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, col in baselines.items():
        results[name] = {
            "validation": evaluate_predictions(val_df[TARGET_COLUMN], val_df[col]),
            "test": evaluate_predictions(test_df[TARGET_COLUMN], test_df[col]),
        }
    return results


def build_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Create reproducible candidate ML models."""
    return {
        "linear_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgboost": XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def train_and_select_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    random_state: int = 42,
) -> tuple[str, Any, dict[str, dict[str, float]]]:
    """Train all candidate models and select the best by validation MAE (then RMSE)."""
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COLUMN]
    X_val, y_val = val_df[feature_cols], val_df[TARGET_COLUMN]

    models = build_candidate_models(random_state=random_state)
    val_metrics: dict[str, dict[str, float]] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        val_metrics[name] = evaluate_predictions(y_val, preds)

    best_name = min(
        val_metrics.keys(),
        key=lambda k: (val_metrics[k]["mae"], val_metrics[k]["rmse"]),
    )
    return best_name, models[best_name], val_metrics


def save_artifacts(
    model: Any,
    model_name: str,
    feature_cols: list[str],
    summary: dict[str, Any],
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
    summary_path: Path | str = DEFAULT_SUMMARY_PATH,
) -> None:
    """Save trained model, feature metadata, and evaluation summary."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    summary_path = Path(summary_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    metadata = {
        "selected_model": model_name,
        "feature_columns": feature_cols,
        "target_column": TARGET_COLUMN,
        "random_state": 42,
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    """CLI entry point for Phase 6 model training and evaluation."""
    parser = argparse.ArgumentParser(description="Train and evaluate forecasting models.")
    parser.add_argument("--input", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metadata-out", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_PATH)
    args = parser.parse_args()

    df = load_and_validate_features(args.input)
    feature_cols = get_feature_columns(df)
    train_df, val_df, test_df = chronological_split(df)

    baselines = evaluate_baselines(val_df, test_df)
    best_name, best_model, val_metrics = train_and_select_model(
        train_df, val_df, feature_cols, random_state=42
    )

    # Evaluate selected model once on untouched test set
    test_preds = best_model.predict(test_df[feature_cols])
    test_metrics = evaluate_predictions(test_df[TARGET_COLUMN], test_preds)

    summary = {
        "dataset_rows": len(df),
        "num_features": len(feature_cols),
        "splits": {
            "train": {
                "rows": len(train_df),
                "start": str(train_df["forecast_origin_timestamp"].min()),
                "end": str(train_df["forecast_origin_timestamp"].max()),
            },
            "validation": {
                "rows": len(val_df),
                "start": str(val_df["forecast_origin_timestamp"].min()),
                "end": str(val_df["forecast_origin_timestamp"].max()),
            },
            "test": {
                "rows": len(test_df),
                "start": str(test_df["forecast_origin_timestamp"].min()),
                "end": str(test_df["forecast_origin_timestamp"].max()),
            },
        },
        "baselines": baselines,
        "validation_metrics": val_metrics,
        "selected_model": best_name,
        "selected_model_test_metrics": test_metrics,
    }

    save_artifacts(
        best_model,
        best_name,
        feature_cols,
        summary,
        model_path=args.model_out,
        metadata_path=args.metadata_out,
        summary_path=args.summary_out,
    )

    print(f"Selected model: {best_name}")
    print("Validation metrics:", val_metrics[best_name])
    print("Test metrics:", test_metrics)


if __name__ == "__main__":
    main()
