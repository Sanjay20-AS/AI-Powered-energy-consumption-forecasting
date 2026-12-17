"""Unit tests for Phase 5 leakage-free feature engineering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.feature_engineering import (
    ALL_FEATURE_COLUMNS,
    build_features,
    load_and_validate_input,
    save_features,
)


class TestFeatureEngineering(unittest.TestCase):
    """Test suite for src.features.feature_engineering."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _make_hourly_df(self, n_hours: int = 200, start: str = "2016-01-01 00:00:00") -> pd.DataFrame:
        ts = pd.date_range(start=start, periods=n_hours, freq="1h")
        vals = np.arange(1, n_hours + 1, dtype=float) * 10.0
        return pd.DataFrame(
            {
                "timestamp": ts,
                "building_id": "test_bldg",
                "electricity_kwh": vals,
            }
        )

    def test_target_alignment_and_lags(self) -> None:
        df = self._make_hourly_df(200)
        out, stats = build_features(df)

        # 168 initial hours + 1 final hour = 169 removed
        self.assertEqual(stats["rows_removed"], 169)
        self.assertEqual(len(out), 31)

        first = out.iloc[0]
        # First valid origin is index 168 (2016-01-08 00:00:00), value = 1690.0
        self.assertEqual(first["forecast_origin_timestamp"], pd.Timestamp("2016-01-08 00:00:00"))
        self.assertEqual(first["target_timestamp"], pd.Timestamp("2016-01-08 01:00:00"))
        self.assertEqual(first["consumption_at_origin"], 1690.0)
        self.assertEqual(first["consumption_1h_before_origin"], 1680.0)
        self.assertEqual(first["consumption_24h_before_origin"], 1450.0)
        self.assertEqual(first["consumption_168h_before_origin"], 10.0)
        self.assertEqual(first["target_electricity_kwh"], 1700.0)

    def test_rolling_statistics_and_no_leakage(self) -> None:
        df = self._make_hourly_df(200)
        # Modify future value at index 169 (target of first row) to ensure it does not leak into rolling stats
        df_mod = df.copy()
        df_mod.loc[169, "electricity_kwh"] = 999999.0

        out_orig, _ = build_features(df)
        out_mod, _ = build_features(df_mod)

        # Features at origin index 168 (row 0) must be identical despite future spike
        for col in ALL_FEATURE_COLUMNS:
            self.assertAlmostEqual(out_orig.iloc[0][col], out_mod.iloc[0][col], places=6)

        # Verify rolling_mean_24h at index 168 equals mean of indices 145..168
        expected_24 = df["electricity_kwh"].iloc[145:169].mean()
        expected_std_24 = df["electricity_kwh"].iloc[145:169].std()
        self.assertAlmostEqual(out_orig.iloc[0]["rolling_mean_24h"], expected_24, places=6)
        self.assertAlmostEqual(out_orig.iloc[0]["rolling_std_24h"], expected_std_24, places=6)

    def test_cyclical_calendar_encodings(self) -> None:
        df = self._make_hourly_df(200)
        out, _ = build_features(df)
        first = out.iloc[0]
        # target_timestamp is 2016-01-08 01:00:00 (Friday, hour=1, month=1)
        self.assertEqual(first["target_hour"], 1)
        self.assertEqual(first["target_day_of_week"], 4)
        self.assertEqual(first["target_month"], 1)
        self.assertEqual(first["target_is_weekend"], 0)
        self.assertAlmostEqual(first["target_hour_sin"], np.sin(2 * np.pi * 1 / 24), places=6)
        self.assertAlmostEqual(first["target_hour_cos"], np.cos(2 * np.pi * 1 / 24), places=6)

    def test_missing_hourly_timestamp_not_treated_as_consecutive(self) -> None:
        df = self._make_hourly_df(200)
        # Drop hour 175 (2016-01-08 07:00:00)
        df_gap = df.drop(index=175).reset_index(drop=True)
        out, _ = build_features(df_gap)

        # Origin 174 (06:00:00) has no 07:00:00 target, so it must NOT use 08:00:00 as target
        self.assertFalse(
            (out["forecast_origin_timestamp"] == pd.Timestamp("2016-01-08 06:00:00")).any()
        )
        # All remaining rows must have exact 1h difference
        diffs = out["target_timestamp"] - out["forecast_origin_timestamp"]
        self.assertTrue((diffs == pd.Timedelta(hours=1)).all())

    def test_duplicate_timestamps_rejected(self) -> None:
        df = self._make_hourly_df(10)
        df_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        csv_path = self.tmp_path / "dup.csv"
        df_dup.to_csv(csv_path, index=False)
        with self.assertRaises(ValueError):
            load_and_validate_input(csv_path)

    def test_no_missing_values_chronological_and_input_unchanged(self) -> None:
        df = self._make_hourly_df(200)
        in_path = self.tmp_path / "input.csv"
        out_path = self.tmp_path / "features.csv"
        df.to_csv(in_path, index=False)
        raw_before = in_path.read_text(encoding="utf-8")

        loaded = load_and_validate_input(in_path)
        out, _ = build_features(loaded)
        save_features(out, out_path)

        self.assertFalse(out[ALL_FEATURE_COLUMNS + ["target_electricity_kwh"]].isna().any().any())
        self.assertTrue(out["forecast_origin_timestamp"].is_monotonic_increasing)
        self.assertEqual(in_path.read_text(encoding="utf-8"), raw_before)


if __name__ == "__main__":
    unittest.main()
