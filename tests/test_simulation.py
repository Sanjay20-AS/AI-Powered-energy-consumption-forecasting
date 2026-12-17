"""Unit tests for Phase 8 recursive energy consumption simulation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.feature_engineering import ALL_FEATURE_COLUMNS
from src.simulation.forecast_simulator import (
    build_single_feature_row,
    compute_horizon_summary,
    load_historical_data,
    run_recursive_simulation,
)


class _MockLinearModel:
    """Lightweight mock model returning a constant or lag-based prediction."""

    def __init__(self, value: float = 100.0) -> None:
        self.value = value
        self.seen_columns: list[str] = []

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.seen_columns = list(X.columns)
        return np.array([self.value], dtype=float)


class _MockRecursiveModel:
    """Mock model returning 0.5 * consumption_at_origin + 10.0."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.array([0.5 * float(X["consumption_at_origin"].iloc[0]) + 10.0])


class TestSimulation(unittest.TestCase):
    """Test suite for src.simulation.forecast_simulator."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _make_history(self, n_hours: int = 180) -> pd.DataFrame:
        ts = pd.date_range("2017-12-24 12:00:00", periods=n_hours, freq="1h")
        vals = np.linspace(200.0, 400.0, n_hours)
        return pd.DataFrame(
            {
                "timestamp": ts,
                "building_id": "Hog_office_Betsy",
                "electricity_kwh": vals,
            }
        )

    def test_load_historical_data_validation(self) -> None:
        df = self._make_history(180)
        csv_path = self.tmp_path / "hist.csv"
        df.to_csv(csv_path, index=False)
        raw_before = csv_path.read_text(encoding="utf-8")

        loaded = load_historical_data(csv_path, expected_building_id="Hog_office_Betsy")
        self.assertEqual(len(loaded), 180)
        self.assertEqual(csv_path.read_text(encoding="utf-8"), raw_before)

    def test_first_timestamp_increments_and_horizons(self) -> None:
        df = self._make_history(180)
        last_ts = df["timestamp"].iloc[-1]
        model = _MockLinearModel(250.0)

        sim_df = run_recursive_simulation(df, model, ALL_FEATURE_COLUMNS, horizon_hours=168)
        self.assertEqual(len(sim_df), 168)
        self.assertEqual(sim_df["forecast_timestamp"].iloc[0], last_ts + pd.Timedelta(hours=1))
        self.assertEqual(model.seen_columns, ALL_FEATURE_COLUMNS)

        diffs = sim_df["forecast_timestamp"].diff().dropna()
        self.assertTrue((diffs == pd.Timedelta(hours=1)).all())

        summaries = compute_horizon_summary(sim_df, horizons=(24, 48, 168))
        self.assertEqual([s["horizon_hours"] for s in summaries], [24, 48, 168])
        self.assertAlmostEqual(summaries[0]["total_kwh"], 24 * 250.0)

    def test_recursive_use_of_previous_predictions_and_no_future_leakage(self) -> None:
        df = self._make_history(180)
        model = _MockRecursiveModel()
        sim_df = run_recursive_simulation(df, model, ALL_FEATURE_COLUMNS, horizon_hours=3)

        last_actual = float(df["electricity_kwh"].iloc[-1])
        expected_step1 = 0.5 * last_actual + 10.0
        expected_step2 = 0.5 * expected_step1 + 10.0
        self.assertAlmostEqual(sim_df["predicted_electricity_kwh"].iloc[0], expected_step1)
        self.assertAlmostEqual(sim_df["predicted_electricity_kwh"].iloc[1], expected_step2)

        # Verify rolling_std_24h uses ddof=1 and only values up to origin
        hist_series = df.set_index("timestamp")["electricity_kwh"]
        origin_ts = df["timestamp"].iloc[-1]
        row = build_single_feature_row(
            hist_series, origin_ts, origin_ts + pd.Timedelta(hours=1), ALL_FEATURE_COLUMNS
        )
        expected_std = hist_series.iloc[-24:].std(ddof=1)
        self.assertAlmostEqual(float(row["rolling_std_24h"].iloc[0]), float(expected_std), places=6)

    def test_non_finite_and_negative_policy(self) -> None:
        df = self._make_history(180)
        neg_model = _MockLinearModel(-50.0)
        sim_neg = run_recursive_simulation(df, neg_model, ALL_FEATURE_COLUMNS, horizon_hours=2)
        self.assertTrue((sim_neg["predicted_electricity_kwh"] == 0.0).all())
        self.assertTrue(sim_neg["was_clipped_non_negative"].all())

        nan_model = _MockLinearModel(float("nan"))
        with self.assertRaises(ValueError):
            run_recursive_simulation(df, nan_model, ALL_FEATURE_COLUMNS, horizon_hours=1)


if __name__ == "__main__":
    unittest.main()
