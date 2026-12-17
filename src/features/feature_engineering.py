"""Leakage-free feature engineering pipeline for next-hour electricity forecasting.

For each forecast origin timestamp `t`:
- Input features use only information available at or before `t`.
- The target is electricity consumption at `t + 1 hour` (`target_timestamp`).
- Explicit hourly timestamp indexing is used so missing hourly intervals never
  cause positional shifts to misalign targets or lags.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_INPUT_PATH = Path("data/processed/selected_building_electricity.csv")
DEFAULT_OUTPUT_PATH = Path("data/processed/energy_features.csv")

CALENDAR_FEATURES = [
    "target_hour",
    "target_day_of_week",
    "target_day_of_month",
    "target_month",
    "target_is_weekend",
    "target_hour_sin",
    "target_hour_cos",
    "target_day_sin",
    "target_day_cos",
    "target_month_sin",
    "target_month_cos",
]

LAG_FEATURES = [
    "consumption_at_origin",
    "consumption_1h_before_origin",
    "consumption_24h_before_origin",
    "consumption_168h_before_origin",
]

ROLLING_FEATURES = [
    "rolling_mean_24h",
    "rolling_std_24h",
    "rolling_mean_168h",
    "rolling_std_168h",
]

ALL_FEATURE_COLUMNS = CALENDAR_FEATURES + LAG_FEATURES + ROLLING_FEATURES


def load_and_validate_input(csv_path: Path | str) -> pd.DataFrame:
    """Load preprocessed electricity data and validate timestamps.

    Args:
        csv_path: Path to `selected_building_electricity.csv`.

    Returns:
        Chronologically sorted DataFrame with parsed `timestamp`.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = {"timestamp", "building_id", "electricity_kwh"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError("Input contains invalid or unparseable timestamps.")

    if df["timestamp"].duplicated().any():
        dup_count = int(df["timestamp"].duplicated().sum())
        raise ValueError(f"Input contains {dup_count} duplicate timestamps.")

    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return df


def build_features(
    df: pd.DataFrame,
    lag_hours: tuple[int, int, int] = (1, 24, 168),
    rolling_windows: tuple[int, int] = (24, 168),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build leakage-free next-hour forecasting features using explicit timestamp alignment.

    Args:
        df: Validated DataFrame with `timestamp`, `building_id`, `electricity_kwh`.
        lag_hours: Historical lag offsets in hours relative to origin `t`.
        rolling_windows: Rolling window sizes in hours up to and including `t`.

    Returns:
        Tuple of (features_df, stats_dict).
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    # Create a complete 1-hour grid without imputing missing values.
    # This guarantees that lag/rolling/target lookups align to exact clock hours.
    full_grid = pd.date_range(
        start=df["timestamp"].min(),
        end=df["timestamp"].max(),
        freq="1h",
    )
    hourly_series = df.set_index("timestamp")["electricity_kwh"].reindex(full_grid)
    missing_grid_hours = int(hourly_series.isna().sum())

    origin_ts = df["timestamp"]
    target_ts = origin_ts + pd.Timedelta(hours=1)

    out = pd.DataFrame(
        {
            "forecast_origin_timestamp": origin_ts,
            "target_timestamp": target_ts,
            "building_id": df["building_id"],
        }
    )

    # Calendar features for target_timestamp (known in advance)
    t_hour = target_ts.dt.hour
    t_dow = target_ts.dt.day_of_week
    t_dom = target_ts.dt.day
    t_month = target_ts.dt.month

    out["target_hour"] = t_hour
    out["target_day_of_week"] = t_dow
    out["target_day_of_month"] = t_dom
    out["target_month"] = t_month
    out["target_is_weekend"] = (t_dow >= 5).astype(int)

    out["target_hour_sin"] = np.sin(2.0 * np.pi * t_hour / 24.0)
    out["target_hour_cos"] = np.cos(2.0 * np.pi * t_hour / 24.0)
    out["target_day_sin"] = np.sin(2.0 * np.pi * t_dow / 7.0)
    out["target_day_cos"] = np.cos(2.0 * np.pi * t_dow / 7.0)
    out["target_month_sin"] = np.sin(2.0 * np.pi * (t_month - 1) / 12.0)
    out["target_month_cos"] = np.cos(2.0 * np.pi * (t_month - 1) / 12.0)

    # Historical consumption features at or before origin t
    out["consumption_at_origin"] = origin_ts.map(hourly_series)
    for lag in lag_hours:
        col_name = f"consumption_{lag}h_before_origin"
        out[col_name] = (origin_ts - pd.Timedelta(hours=lag)).map(hourly_series)

    # Rolling statistics up to and including origin t (full window required)
    for win in rolling_windows:
        roll = hourly_series.rolling(window=win, min_periods=win)
        out[f"rolling_mean_{win}h"] = origin_ts.map(roll.mean())
        out[f"rolling_std_{win}h"] = origin_ts.map(roll.std())

    # Next-hour target at t + 1h
    out["target_electricity_kwh"] = target_ts.map(hourly_series)

    input_rows = len(out)
    required_for_dropna = ALL_FEATURE_COLUMNS + ["target_electricity_kwh"]
    out_clean = out.dropna(subset=required_for_dropna).reset_index(drop=True)
    rows_removed = input_rows - len(out_clean)

    stats = {
        "input_rows": input_rows,
        "output_rows": len(out_clean),
        "rows_removed": rows_removed,
        "missing_grid_hours": missing_grid_hours,
        "num_features": len(ALL_FEATURE_COLUMNS),
        "min_origin_timestamp": str(out_clean["forecast_origin_timestamp"].min())
        if not out_clean.empty
        else None,
        "max_origin_timestamp": str(out_clean["forecast_origin_timestamp"].max())
        if not out_clean.empty
        else None,
        "min_target_timestamp": str(out_clean["target_timestamp"].min())
        if not out_clean.empty
        else None,
        "max_target_timestamp": str(out_clean["target_timestamp"].max())
        if not out_clean.empty
        else None,
    }
    return out_clean, stats


def save_features(df: pd.DataFrame, output_path: Path | str) -> None:
    """Save engineered features to CSV without an index column."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    """CLI entry point for Phase 5 feature engineering."""
    parser = argparse.ArgumentParser(
        description="Generate leakage-free next-hour forecasting features."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to preprocessed single-building CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to save engineered features CSV.",
    )
    args = parser.parse_args()

    df = load_and_validate_input(args.input)
    features_df, stats = build_features(df)
    save_features(features_df, args.output)

    print("Feature engineering complete.")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
