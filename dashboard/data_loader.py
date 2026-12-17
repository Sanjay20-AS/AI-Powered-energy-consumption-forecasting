"""Data loading, validation, caching, and aggregation helpers for the dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.simulation.forecast_simulator import (
    DEFAULT_HISTORY_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    load_historical_data,
    load_model_and_metadata,
)

DEFAULT_SUMMARY_PATH = Path("models/training_summary.json")
DEFAULT_FIGURES_DIR = Path("reports/figures")


def load_historical_electricity(
    csv_path: Path | str = DEFAULT_HISTORY_PATH,
) -> pd.DataFrame:
    """Load and validate the processed single-building electricity dataset."""
    return load_historical_data(csv_path)


def load_training_summary(
    summary_path: Path | str = DEFAULT_SUMMARY_PATH,
) -> dict[str, Any]:
    """Load Phase 6 training and evaluation summary JSON."""
    summary_path = Path(summary_path)
    if not summary_path.exists():
        raise FileNotFoundError(f"Training summary not found: {summary_path}")
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_resources(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load saved Phase 6 model and metadata."""
    return load_model_and_metadata(model_path, metadata_path)


@st.cache_data(show_spinner=False)
def get_cached_historical_data(
    csv_path: str = str(DEFAULT_HISTORY_PATH),
) -> pd.DataFrame:
    """Cached historical data loader."""
    return load_historical_electricity(csv_path)


@st.cache_data(show_spinner=False)
def get_cached_training_summary(
    summary_path: str = str(DEFAULT_SUMMARY_PATH),
) -> dict[str, Any]:
    """Cached training summary loader."""
    return load_training_summary(summary_path)


@st.cache_resource(show_spinner=False)
def get_cached_model_resources(
    model_path: str = str(DEFAULT_MODEL_PATH),
    metadata_path: str = str(DEFAULT_METADATA_PATH),
) -> tuple[Any, dict[str, Any]]:
    """Cached model and metadata loader."""
    return load_model_resources(model_path, metadata_path)


def compute_overview_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute overview KPIs from the historical electricity DataFrame."""
    if df.empty:
        raise ValueError("Historical DataFrame is empty.")
    s = df["electricity_kwh"]
    return {
        "building_id": str(df["building_id"].iloc[0]),
        "observation_count": int(len(df)),
        "start_date": str(df["timestamp"].min().strftime("%Y-%m-%d")),
        "end_date": str(df["timestamp"].max().strftime("%Y-%m-%d")),
        "mean_kwh": float(s.mean()),
        "total_kwh": float(s.sum()),
    }


def filter_by_date_range(
    df: pd.DataFrame,
    start_date: pd.Timestamp | Any,
    end_date: pd.Timestamp | Any,
) -> pd.DataFrame:
    """Filter historical DataFrame inclusively by date range."""
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    mask = (df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)
    return df.loc[mask].copy()


def aggregate_hourly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Compute average electricity consumption by hour of day (0-23)."""
    return (
        df.assign(hour=df["timestamp"].dt.hour)
        .groupby("hour", as_index=False)["electricity_kwh"]
        .mean()
        .rename(columns={"electricity_kwh": "mean_kwh"})
    )


def aggregate_weekday_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Compute average electricity consumption by day of week (Mon-Sun)."""
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    grouped = (
        df.assign(day_name=df["timestamp"].dt.day_name())
        .groupby("day_name")["electricity_kwh"]
        .mean()
        .reindex(order)
        .reset_index()
        .rename(columns={"electricity_kwh": "mean_kwh"})
    )
    return grouped


def aggregate_monthly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly average electricity consumption."""
    return (
        df.assign(year_month=df["timestamp"].dt.to_period("M").astype(str))
        .groupby("year_month", as_index=False)["electricity_kwh"]
        .mean()
        .rename(columns={"electricity_kwh": "mean_kwh"})
    )
