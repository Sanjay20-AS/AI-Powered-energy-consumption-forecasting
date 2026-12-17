"""Model evaluation and error analysis for the selected Phase 6 forecasting model.

Loads the saved Linear Regression model and metadata without retraining,
reproduces the exact Phase 6 chronological 70/15/15 split, evaluates on the
validation set only, and generates time-based error-analysis figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from src.models.train import (
    DEFAULT_FEATURES_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    TARGET_COLUMN,
    chronological_split,
    load_and_validate_features,
)

DEFAULT_FIG_DIR = Path("reports/figures")


def load_model_and_metadata(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load saved model artifact and feature metadata without modifying them."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")

    model = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute MAE, RMSE, and R²."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def compute_error_dataframe(val_df: pd.DataFrame, preds: np.ndarray) -> pd.DataFrame:
    """Build validation error DataFrame with residuals and time groupings."""
    actual = val_df[TARGET_COLUMN].to_numpy(dtype=float)
    predicted = np.asarray(preds, dtype=float)
    residual = actual - predicted
    abs_error = np.abs(residual)

    # Safe percentage error: NaN where actual == 0
    pct_error = np.where(actual != 0.0, (abs_error / np.abs(actual)) * 100.0, np.nan)

    target_ts = pd.to_datetime(val_df["target_timestamp"])
    err_df = pd.DataFrame(
        {
            "target_timestamp": target_ts.values,
            "actual": actual,
            "predicted": predicted,
            "residual": residual,
            "abs_error": abs_error,
            "pct_error": pct_error,
            "hour": target_ts.dt.hour.values,
            "day_of_week": target_ts.dt.day_of_week.values,
            "day_name": target_ts.dt.day_name().values,
            "month": target_ts.dt.month.values,
            "day_type": np.where(target_ts.dt.day_of_week.values >= 5, "Weekend", "Weekday"),
        }
    )
    return err_df


def compute_group_errors(err_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate sample count, MAE, RMSE, and mean residual by a grouping column."""
    grouped = (
        err_df.groupby(group_col, sort=True)
        .agg(
            count=("abs_error", "count"),
            mae=("abs_error", "mean"),
            rmse=("residual", lambda r: float(np.sqrt(np.mean(np.square(r))))),
            mean_residual=("residual", "mean"),
        )
        .reset_index()
    )
    return grouped


def generate_evaluation_figures(err_df: pd.DataFrame, fig_dir: Path | str = DEFAULT_FIG_DIR) -> list[str]:
    """Generate and save the 6 validation error-analysis figures."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_files: list[str] = []

    # 1. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(err_df["actual"], err_df["predicted"], alpha=0.25, s=10, color="steelblue")
    lims = [
        min(err_df["actual"].min(), err_df["predicted"].min()),
        max(err_df["actual"].max(), err_df["predicted"].max()),
    ]
    ax.plot(lims, lims, "r--", linewidth=1.2, label="Ideal (y = x)")
    ax.set_title("Validation: Actual vs. Predicted Consumption")
    ax.set_xlabel("Actual Consumption (kWh)")
    ax.set_ylabel("Predicted Consumption (kWh)")
    ax.legend()
    fig.tight_layout()
    fname = "eval_actual_vs_predicted.png"
    fig.savefig(fig_dir / fname, dpi=120)
    plt.close(fig)
    saved_files.append(fname)

    # 2. Residual distribution
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.histplot(err_df["residual"], bins=50, kde=True, ax=ax, color="teal")
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1)
    ax.set_title("Validation Residual Distribution (Actual - Predicted)")
    ax.set_xlabel("Residual (kWh)")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fname = "eval_residual_distribution.png"
    fig.savefig(fig_dir / fname, dpi=120)
    plt.close(fig)
    saved_files.append(fname)

    # 3. Residuals over time
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(err_df["target_timestamp"], err_df["residual"], linewidth=0.6, color="purple")
    ax.axhline(0.0, color="red", linestyle="--", linewidth=1)
    ax.set_title("Validation Residuals Over Time")
    ax.set_xlabel("Target Timestamp")
    ax.set_ylabel("Residual (kWh)")
    fig.tight_layout()
    fname = "eval_residuals_over_time.png"
    fig.savefig(fig_dir / fname, dpi=120)
    plt.close(fig)
    saved_files.append(fname)

    # 4. Absolute error by hour
    hourly = compute_group_errors(err_df, "hour")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hourly["hour"], hourly["mae"], marker="o", color="darkorange")
    ax.set_xticks(range(0, 24))
    ax.set_title("Validation MAE by Hour of Day")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("MAE (kWh)")
    fig.tight_layout()
    fname = "eval_abs_error_by_hour.png"
    fig.savefig(fig_dir / fname, dpi=120)
    plt.close(fig)
    saved_files.append(fname)

    # 5. MAE by day of week
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = compute_group_errors(err_df, "day_name").set_index("day_name").reindex(dow_order).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 4))
    sns.barplot(data=dow, x="day_name", y="mae", ax=ax, color="steelblue")
    ax.set_title("Validation MAE by Day of Week")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("MAE (kWh)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fname = "eval_mae_by_day_of_week.png"
    fig.savefig(fig_dir / fname, dpi=120)
    plt.close(fig)
    saved_files.append(fname)

    # 6. MAE by month
    monthly = compute_group_errors(err_df, "month")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=monthly, x="month", y="mae", ax=ax, color="slateblue")
    ax.set_title("Validation MAE by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("MAE (kWh)")
    fig.tight_layout()
    fname = "eval_mae_by_month.png"
    fig.savefig(fig_dir / fname, dpi=120)
    plt.close(fig)
    saved_files.append(fname)

    return saved_files


def main() -> None:
    """CLI entry point for Phase 7 validation evaluation and error analysis."""
    parser = argparse.ArgumentParser(description="Evaluate selected model on validation set.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()

    df = load_and_validate_features(args.features)
    _, val_df, _ = chronological_split(df, train_ratio=0.70, val_ratio=0.15)
    model, metadata = load_model_and_metadata(args.model, args.metadata)

    feature_cols = metadata["feature_columns"]
    preds = model.predict(val_df[feature_cols])
    err_df = compute_error_dataframe(val_df, preds)

    model_metrics = compute_metrics(err_df["actual"], err_df["predicted"])
    pers_metrics = compute_metrics(val_df[TARGET_COLUMN], val_df["consumption_at_origin"])
    seas_metrics = compute_metrics(val_df[TARGET_COLUMN], val_df["consumption_24h_before_origin"])

    print(f"Validation rows: {len(val_df)} ({val_df['forecast_origin_timestamp'].min()} to {val_df['forecast_origin_timestamp'].max()})")
    print(f"Selected model ({metadata['selected_model']}):", model_metrics)
    print("Persistence baseline:", pers_metrics)
    print("Seasonal-naive (24h) baseline:", seas_metrics)
    print(f"Mean residual: {err_df['residual'].mean():.4f} kWh")

    print("\n--- MAE by Hour (top 3 highest) ---")
    print(compute_group_errors(err_df, "hour").sort_values("mae", ascending=False).head(3).round(2).to_string(index=False))

    print("\n--- MAE by Weekday vs Weekend ---")
    print(compute_group_errors(err_df, "day_type").round(2).to_string(index=False))

    print("\n--- MAE by Month ---")
    print(compute_group_errors(err_df, "month").round(2).to_string(index=False))

    saved = generate_evaluation_figures(err_df, args.fig_dir)
    print("\nSaved figures:", saved)


if __name__ == "__main__":
    main()
