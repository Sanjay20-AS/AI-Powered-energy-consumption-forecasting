"""Recursive future energy consumption simulator for Hog_office_Betsy.

Uses the saved Phase 6 Linear Regression model without retraining to
recursively forecast 24, 48, and 168 hours (7 days) ahead starting from
2018-01-01 00:00:00.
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

from src.features.feature_engineering import ALL_FEATURE_COLUMNS

DEFAULT_HISTORY_PATH = Path("data/processed/selected_building_electricity.csv")
DEFAULT_MODEL_PATH = Path("models/selected_model.joblib")
DEFAULT_METADATA_PATH = Path("models/model_metadata.json")
DEFAULT_FIG_DIR = Path("reports/figures")


def load_historical_data(
    csv_path: Path | str = DEFAULT_HISTORY_PATH,
    expected_building_id: str = "Hog_office_Betsy",
) -> pd.DataFrame:
    """Load and validate historical hourly electricity data."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Historical dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"timestamp", "building_id", "electricity_kwh"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns: {sorted(required - set(df.columns))}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    if df["electricity_kwh"].isna().any():
        raise ValueError("Historical dataset contains missing electricity_kwh values.")
    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("Historical timestamps are not sorted chronologically.")
    if df["timestamp"].duplicated().any():
        raise ValueError("Historical dataset contains duplicate timestamps.")

    unique_buildings = df["building_id"].unique().tolist()
    if unique_buildings != [expected_building_id]:
        raise ValueError(f"Expected building_id {[expected_building_id]}, got {unique_buildings}")

    diffs = df["timestamp"].diff().dropna()
    if not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError("Historical timestamps are not continuous 1-hour intervals.")

    if len(df) < 168:
        raise ValueError("At least 168 hours of history are required for 168h lags/rolling.")

    return df


def load_model_and_metadata(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load saved model and validate feature metadata against Phase 5."""
    model = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if metadata.get("feature_columns") != ALL_FEATURE_COLUMNS:
        raise ValueError("Model metadata feature_columns do not match Phase 5 ALL_FEATURE_COLUMNS.")
    return model, metadata


def build_single_feature_row(
    history_series: pd.Series,
    origin_ts: pd.Timestamp,
    target_ts: pd.Timestamp,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Construct one leakage-free feature row for target_ts = origin_ts + 1h."""
    t_hour = target_ts.hour
    t_dow = target_ts.day_of_week
    t_dom = target_ts.day
    t_month = target_ts.month

    w24 = history_series.loc[origin_ts - pd.Timedelta(hours=23) : origin_ts]
    w168 = history_series.loc[origin_ts - pd.Timedelta(hours=167) : origin_ts]

    row = {
        "target_hour": t_hour,
        "target_day_of_week": t_dow,
        "target_day_of_month": t_dom,
        "target_month": t_month,
        "target_is_weekend": int(t_dow >= 5),
        "target_hour_sin": float(np.sin(2.0 * np.pi * t_hour / 24.0)),
        "target_hour_cos": float(np.cos(2.0 * np.pi * t_hour / 24.0)),
        "target_day_sin": float(np.sin(2.0 * np.pi * t_dow / 7.0)),
        "target_day_cos": float(np.cos(2.0 * np.pi * t_dow / 7.0)),
        "target_month_sin": float(np.sin(2.0 * np.pi * (t_month - 1) / 12.0)),
        "target_month_cos": float(np.cos(2.0 * np.pi * (t_month - 1) / 12.0)),
        "consumption_at_origin": float(history_series.loc[origin_ts]),
        "consumption_1h_before_origin": float(history_series.loc[origin_ts - pd.Timedelta(hours=1)]),
        "consumption_24h_before_origin": float(history_series.loc[origin_ts - pd.Timedelta(hours=24)]),
        "consumption_168h_before_origin": float(history_series.loc[origin_ts - pd.Timedelta(hours=168)]),
        "rolling_mean_24h": float(w24.mean()),
        "rolling_std_24h": float(w24.std(ddof=1)),
        "rolling_mean_168h": float(w168.mean()),
        "rolling_std_168h": float(w168.std(ddof=1)),
    }
    return pd.DataFrame([row], columns=feature_columns)


def run_recursive_simulation(
    history_df: pd.DataFrame,
    model: Any,
    feature_columns: list[str],
    horizon_hours: int = 168,
) -> pd.DataFrame:
    """Run recursive 1-hour-ahead simulation for `horizon_hours`."""
    if horizon_hours < 1:
        raise ValueError("horizon_hours must be >= 1.")

    building_id = str(history_df["building_id"].iloc[0])
    history_series = history_df.set_index("timestamp")["electricity_kwh"].copy()
    current_origin = history_df["timestamp"].iloc[-1]

    records: list[dict[str, Any]] = []
    for step in range(1, horizon_hours + 1):
        target_ts = current_origin + pd.Timedelta(hours=1)
        X_row = build_single_feature_row(history_series, current_origin, target_ts, feature_columns)
        raw_pred = float(model.predict(X_row)[0])

        if not np.isfinite(raw_pred):
            raise ValueError(f"Non-finite prediction ({raw_pred}) at step {step} ({target_ts}).")

        clipped = raw_pred < 0.0
        pred_kwh = max(0.0, raw_pred)

        history_series.loc[target_ts] = pred_kwh
        records.append(
            {
                "forecast_step": step,
                "forecast_timestamp": target_ts,
                "building_id": building_id,
                "predicted_electricity_kwh": pred_kwh,
                "was_clipped_non_negative": clipped,
            }
        )
        current_origin = target_ts

    return pd.DataFrame(records)


def compute_horizon_summary(
    sim_df: pd.DataFrame,
    horizons: tuple[int, ...] = (24, 48, 168),
) -> list[dict[str, Any]]:
    """Compute unrounded summary statistics for each requested horizon."""
    summaries: list[dict[str, Any]] = []
    for h in horizons:
        sub = sim_df.iloc[:h]
        s = sub["predicted_electricity_kwh"]
        summaries.append(
            {
                "horizon_hours": h,
                "start_timestamp": str(sub["forecast_timestamp"].min()),
                "end_timestamp": str(sub["forecast_timestamp"].max()),
                "total_kwh": float(s.sum()),
                "mean_kwh": float(s.mean()),
                "min_kwh": float(s.min()),
                "max_kwh": float(s.max()),
            }
        )
    return summaries


def generate_simulation_figures(
    history_df: pd.DataFrame,
    sim_df: pd.DataFrame,
    fig_dir: Path | str = DEFAULT_FIG_DIR,
) -> list[str]:
    """Generate and save the 4 simulation forecast figures."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[str] = []

    hist_tail = history_df.tail(72)
    boundary = history_df["timestamp"].iloc[-1]

    horizon_specs = [
        (24, "simulation_24h_forecast.png", "24-Hour Ahead Simulated Forecast — Hog_office_Betsy"),
        (48, "simulation_48h_forecast.png", "48-Hour Ahead Simulated Forecast — Hog_office_Betsy"),
        (168, "simulation_7day_forecast.png", "7-Day (168h) Ahead Simulated Forecast — Hog_office_Betsy"),
    ]

    for h, fname, title in horizon_specs:
        sub = sim_df.iloc[:h]
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(hist_tail["timestamp"], hist_tail["electricity_kwh"], color="steelblue", label="Actual Historical (Last 72h)")
        ax.plot(sub["forecast_timestamp"], sub["predicted_electricity_kwh"], color="darkorange", linestyle="--", marker="o", markersize=2.5, label=f"Simulated Forecast ({h}h)")
        ax.axvline(boundary, color="red", linestyle=":", linewidth=1.2, label="Forecast Origin (2017-12-31 23:00)")
        ax.set_title(title)
        ax.set_xlabel("Timestamp")
        ax.set_ylabel("Electricity Consumption (kWh)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=120)
        plt.close(fig)
        saved.append(fname)

    # 4. Comparison of 24h, 48h, and 168h horizons
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(sim_df["forecast_timestamp"], sim_df["predicted_electricity_kwh"], color="darkorange", linewidth=1.5, label="168h (7-Day) Horizon")
    ax.plot(sim_df.iloc[:48]["forecast_timestamp"], sim_df.iloc[:48]["predicted_electricity_kwh"], color="teal", linewidth=2.0, label="48h Horizon")
    ax.plot(sim_df.iloc[:24]["forecast_timestamp"], sim_df.iloc[:24]["predicted_electricity_kwh"], color="navy", linewidth=2.5, label="24h Horizon")
    ax.set_title("Simulated Forecast Horizon Comparison (24h vs. 48h vs. 168h)")
    ax.set_xlabel("Forecast Timestamp")
    ax.set_ylabel("Predicted Electricity Consumption (kWh)")
    ax.legend()
    fig.tight_layout()
    fname = "simulation_forecast_comparison.png"
    fig.savefig(fig_dir / fname, dpi=120)
    plt.close(fig)
    saved.append(fname)

    return saved


def main() -> None:
    """CLI entry point for Phase 8 recursive simulation."""
    parser = argparse.ArgumentParser(description="Run recursive future energy simulation.")
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()

    history_df = load_historical_data(args.history)
    model, metadata = load_model_and_metadata(args.model, args.metadata)
    sim_df = run_recursive_simulation(
        history_df, model, metadata["feature_columns"], horizon_hours=168
    )
    summaries = compute_horizon_summary(sim_df, horizons=(24, 48, 168))
    saved_figs = generate_simulation_figures(history_df, sim_df, args.fig_dir)

    print("Simulation complete (168 hours).")
    for s in summaries:
        print(
            f"  {s['horizon_hours']}h ({s['start_timestamp']} to {s['end_timestamp']}): "
            f"total={s['total_kwh']:,.2f} kWh, mean={s['mean_kwh']:.2f} kWh, "
            f"min={s['min_kwh']:.2f} kWh, max={s['max_kwh']:.2f} kWh"
        )
    print("Saved figures:", saved_figs)


if __name__ == "__main__":
    main()
