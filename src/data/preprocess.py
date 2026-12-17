"""Data preprocessing module for single-building electricity forecasting.

This module inspects the wide-format BDG2 electricity dataset in a
memory-conscious manner, selects a high-quality building based on objective
completeness and data-quality metrics, validates timestamps and readings, and
outputs a clean chronological dataset for Phase 3.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_RAW_ELECTRICITY_PATH = Path("data/raw/bdg2/electricity.csv")
DEFAULT_OUTPUT_PATH = Path("data/processed/selected_building_electricity.csv")
DEFAULT_SUMMARY_PATH = Path("data/processed/preprocessing_summary.json")


def inspect_electricity_quality(
    csv_path: Path | str,
    chunksize: int = 2000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect all building columns in electricity.csv using chunked reading.

    Args:
        csv_path: Path to the raw electricity.csv file.
        chunksize: Number of rows to read per chunk.

    Returns:
        A tuple of:
            - DataFrame with per-building quality metrics.
            - Dictionary with overall file-level timestamp coverage metadata.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw electricity file not found: {csv_path}")

    total_rows = 0
    invalid_timestamps = 0
    min_ts: pd.Timestamp | None = None
    max_ts: pd.Timestamp | None = None

    valid_counts: pd.Series | None = None
    missing_counts: pd.Series | None = None
    negative_counts: pd.Series | None = None
    zero_counts: pd.Series | None = None
    sum_vals: pd.Series | None = None
    sum_sq_vals: pd.Series | None = None
    min_vals: pd.Series | None = None
    max_vals: pd.Series | None = None
    building_cols: list[str] = []

    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        if "timestamp" not in chunk.columns:
            raise ValueError("Expected 'timestamp' column in electricity.csv")

        if not building_cols:
            building_cols = [col for col in chunk.columns if col != "timestamp"]
            valid_counts = pd.Series(0, index=building_cols, dtype="int64")
            missing_counts = pd.Series(0, index=building_cols, dtype="int64")
            negative_counts = pd.Series(0, index=building_cols, dtype="int64")
            zero_counts = pd.Series(0, index=building_cols, dtype="int64")
            sum_vals = pd.Series(0.0, index=building_cols, dtype="float64")
            sum_sq_vals = pd.Series(0.0, index=building_cols, dtype="float64")
            min_vals = pd.Series(np.inf, index=building_cols, dtype="float64")
            max_vals = pd.Series(-np.inf, index=building_cols, dtype="float64")

        total_rows += len(chunk)
        parsed_ts = pd.to_datetime(chunk["timestamp"], errors="coerce")
        invalid_timestamps += int(parsed_ts.isna().sum())
        valid_ts = parsed_ts.dropna()
        if not valid_ts.empty:
            c_min = valid_ts.min()
            c_max = valid_ts.max()
            min_ts = c_min if min_ts is None or c_min < min_ts else min_ts
            max_ts = c_max if max_ts is None or c_max > max_ts else max_ts

        numeric_df = chunk[building_cols].apply(pd.to_numeric, errors="coerce")
        valid_counts += numeric_df.notna().sum()
        missing_counts += numeric_df.isna().sum()
        negative_counts += (numeric_df < 0).sum()
        zero_counts += (numeric_df == 0).sum()
        sum_vals += numeric_df.fillna(0.0).sum()
        sum_sq_vals += (numeric_df.fillna(0.0) ** 2).sum()

        chunk_min = numeric_df.min(skipna=True)
        chunk_max = numeric_df.max(skipna=True)
        min_vals = np.minimum(min_vals, chunk_min.fillna(np.inf))
        max_vals = np.maximum(max_vals, chunk_max.fillna(-np.inf))

    if total_rows == 0 or not building_cols:
        raise ValueError("The electricity dataset is empty or has no building columns.")

    assert valid_counts is not None and missing_counts is not None
    assert negative_counts is not None and zero_counts is not None
    assert sum_vals is not None and sum_sq_vals is not None
    assert min_vals is not None and max_vals is not None

    mean_vals = sum_vals / valid_counts.replace(0, np.nan)
    variance_vals = (sum_sq_vals / valid_counts.replace(0, np.nan)) - (mean_vals ** 2)
    std_vals = np.sqrt(np.maximum(variance_vals, 0.0))

    quality_df = pd.DataFrame(
        {
            "building_id": building_cols,
            "total_rows": total_rows,
            "valid_count": valid_counts.values,
            "missing_count": missing_counts.values,
            "missing_pct": (missing_counts.values / total_rows) * 100.0,
            "negative_count": negative_counts.values,
            "zero_count": zero_counts.values,
            "min_kwh": np.where(valid_counts.values > 0, min_vals.values, np.nan),
            "max_kwh": np.where(valid_counts.values > 0, max_vals.values, np.nan),
            "mean_kwh": mean_vals.values,
            "std_kwh": std_vals.values,
        }
    )

    file_meta = {
        "total_rows": total_rows,
        "num_buildings": len(building_cols),
        "invalid_timestamps": invalid_timestamps,
        "min_timestamp": str(min_ts) if min_ts is not None else None,
        "max_timestamp": str(max_ts) if max_ts is not None else None,
    }
    return quality_df, file_meta


def select_best_building(
    quality_df: pd.DataFrame,
    top_n: int = 10,
) -> tuple[str, pd.DataFrame]:
    """Select the most suitable building based on completeness and quality.

    Selection criteria:
    1. Zero negative readings.
    2. Meaningful variation (std_kwh > 0).
    3. Highest valid_count (lowest missing_pct).
    4. Tie-breaker: higher mean_kwh (active consumption) and fewer zeros.

    Args:
        quality_df: DataFrame returned by `inspect_electricity_quality`.
        top_n: Number of top candidate buildings to return for reporting.

    Returns:
        A tuple of (selected_building_id, top_candidates_df).
    """
    candidates = quality_df[
        (quality_df["negative_count"] == 0)
        & (quality_df["std_kwh"].fillna(0.0) > 0.0)
        & (quality_df["valid_count"] > 0)
    ].copy()

    if candidates.empty:
        raise ValueError(
            "No building satisfies basic quality criteria "
            "(zero negatives, positive variation, valid readings)."
        )

    candidates = candidates.sort_values(
        by=["valid_count", "zero_count", "std_kwh"],
        ascending=[False, True, False],
    ).reset_index(drop=True)

    selected_building_id = str(candidates.iloc[0]["building_id"])
    return selected_building_id, candidates.head(top_n)


def load_and_validate_building(
    csv_path: Path | str,
    building_id: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate timestamp and electricity readings for one building.

    Args:
        csv_path: Path to raw electricity.csv.
        building_id: Column name of the selected building.

    Returns:
        A tuple of:
            - Cleaned DataFrame with columns ['timestamp', 'building_id', 'electricity_kwh'].
            - Dictionary of validation statistics.
    """
    df = pd.read_csv(csv_path, usecols=["timestamp", building_id])
    raw_row_count = len(df)

    # Parse timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts_count = int(df["timestamp"].isna().sum())

    # Sort chronologically
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    # Check duplicate timestamps
    duplicate_ts_count = int(df["timestamp"].duplicated().sum())

    # Check expected hourly frequency & missing intervals
    valid_ts = df["timestamp"].dropna()
    missing_interval_count = 0
    if not valid_ts.empty:
        expected_range = pd.date_range(
            start=valid_ts.min(),
            end=valid_ts.max(),
            freq="1h",
        )
        missing_interval_count = int(len(expected_range.difference(valid_ts)))

    # Validate electricity readings (preserve NaNs and valid zeros)
    readings = pd.to_numeric(df[building_id], errors="coerce")
    non_numeric_count = int(readings.isna().sum() - df[building_id].isna().sum())
    missing_reading_count = int(readings.isna().sum())
    negative_count = int((readings < 0).sum())
    zero_count = int((readings == 0).sum())

    # Assess unusually high values using IQR (3 * IQR above Q3)
    valid_readings = readings.dropna()
    high_outlier_threshold = None
    high_outlier_count = 0
    if not valid_readings.empty:
        q1 = float(valid_readings.quantile(0.25))
        q3 = float(valid_readings.quantile(0.75))
        iqr = q3 - q1
        high_outlier_threshold = q3 + 3.0 * iqr
        high_outlier_count = int((valid_readings > high_outlier_threshold).sum())

    processed_df = pd.DataFrame(
        {
            "timestamp": df["timestamp"],
            "building_id": building_id,
            "electricity_kwh": readings,
        }
    )

    summary = {
        "building_id": building_id,
        "raw_row_count": raw_row_count,
        "processed_row_count": len(processed_df),
        "excluded_row_count": 0,
        "invalid_timestamp_count": invalid_ts_count,
        "duplicate_timestamp_count": duplicate_ts_count,
        "missing_hourly_intervals": missing_interval_count,
        "min_timestamp": str(valid_ts.min()) if not valid_ts.empty else None,
        "max_timestamp": str(valid_ts.max()) if not valid_ts.empty else None,
        "missing_reading_count": missing_reading_count,
        "missing_reading_pct": round((missing_reading_count / raw_row_count) * 100.0, 4)
        if raw_row_count > 0
        else 0.0,
        "non_numeric_coerced_count": non_numeric_count,
        "negative_reading_count": negative_count,
        "zero_reading_count": zero_count,
        "high_outlier_threshold_3iqr": round(high_outlier_threshold, 4)
        if high_outlier_threshold is not None
        else None,
        "high_outlier_count": high_outlier_count,
        "min_kwh": round(float(valid_readings.min()), 4) if not valid_readings.empty else None,
        "max_kwh": round(float(valid_readings.max()), 4) if not valid_readings.empty else None,
        "mean_kwh": round(float(valid_readings.mean()), 4) if not valid_readings.empty else None,
        "median_kwh": round(float(valid_readings.median()), 4)
        if not valid_readings.empty
        else None,
    }
    return processed_df, summary


def save_processed_dataset(
    df: pd.DataFrame,
    output_path: Path | str,
    summary: dict[str, Any] | None = None,
    summary_path: Path | str | None = None,
) -> None:
    """Save the processed single-building dataset and optional JSON summary."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    if summary is not None and summary_path is not None:
        summary_path = Path(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


def main() -> None:
    """CLI entry point for Phase 3 preprocessing."""
    parser = argparse.ArgumentParser(
        description="Preprocess BDG2 electricity data for a single selected building."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_ELECTRICITY_PATH,
        help="Path to raw electricity.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to save processed single-building CSV",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="Path to save JSON preprocessing summary",
    )
    args = parser.parse_args()

    print(f"Inspecting {args.input} in chunks...")
    quality_df, file_meta = inspect_electricity_quality(args.input)
    selected_id, top_candidates = select_best_building(quality_df, top_n=10)

    print(f"Selected building: {selected_id}")
    print("\nTop 5 candidate buildings:")
    print(
        top_candidates[
            ["building_id", "valid_count", "missing_pct", "negative_count", "zero_count", "mean_kwh"]
        ]
        .head(5)
        .to_string(index=False)
    )

    processed_df, validation_summary = load_and_validate_building(args.input, selected_id)
    full_summary = {
        "file_metadata": file_meta,
        "validation_summary": validation_summary,
        "top_candidates": top_candidates[
            ["building_id", "valid_count", "missing_count", "missing_pct", "negative_count", "zero_count", "mean_kwh", "std_kwh"]
        ].to_dict(orient="records"),
    }

    save_processed_dataset(
        processed_df,
        args.output,
        summary=full_summary,
        summary_path=args.summary,
    )
    print(f"\nSaved processed dataset to: {args.output}")
    print(f"Saved summary to: {args.summary}")


if __name__ == "__main__":
    main()
