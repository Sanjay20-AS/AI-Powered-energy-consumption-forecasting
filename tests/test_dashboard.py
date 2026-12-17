"""Unit tests for Phase 9 Streamlit dashboard helpers and app smoke test."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard.data_loader import (
    aggregate_hourly_profile,
    aggregate_monthly_profile,
    aggregate_weekday_profile,
    compute_overview_kpis,
    filter_by_date_range,
    load_historical_electricity,
    load_training_summary,
)


class TestDashboard(unittest.TestCase):
    """Test suite for dashboard.data_loader and dashboard.app."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _make_sample_df(self, n_hours: int = 200) -> pd.DataFrame:
        ts = pd.date_range("2017-01-01 00:00:00", periods=n_hours, freq="1h")
        vals = np.linspace(100.0, 300.0, n_hours)
        return pd.DataFrame(
            {
                "timestamp": ts,
                "building_id": "Hog_office_Betsy",
                "electricity_kwh": vals,
            }
        )

    def test_load_historical_and_missing_file(self) -> None:
        df = self._make_sample_df(180)
        csv_path = self.tmp_path / "hist.csv"
        df.to_csv(csv_path, index=False)

        loaded = load_historical_electricity(csv_path)
        self.assertEqual(len(loaded), 180)

        with self.assertRaises(FileNotFoundError):
            load_historical_electricity(self.tmp_path / "missing.csv")

    def test_kpis_filtering_and_aggregations(self) -> None:
        df = self._make_sample_df(200)
        kpis = compute_overview_kpis(df)
        self.assertEqual(kpis["building_id"], "Hog_office_Betsy")
        self.assertEqual(kpis["observation_count"], 200)
        self.assertAlmostEqual(kpis["mean_kwh"], 200.0, places=4)

        filtered = filter_by_date_range(df, "2017-01-02", "2017-01-03")
        self.assertEqual(len(filtered), 48)

        hourly = aggregate_hourly_profile(df)
        self.assertEqual(len(hourly), 24)

        weekday = aggregate_weekday_profile(df)
        self.assertEqual(len(weekday), 7)

        monthly = aggregate_monthly_profile(df)
        self.assertEqual(len(monthly), 1)

    def test_load_training_summary(self) -> None:
        summary_path = self.tmp_path / "summary.json"
        summary_path.write_text(json.dumps({"selected_model": "linear_regression"}), encoding="utf-8")
        loaded = load_training_summary(summary_path)
        self.assertEqual(loaded["selected_model"], "linear_regression")

        with self.assertRaises(FileNotFoundError):
            load_training_summary(self.tmp_path / "no_summary.json")

    def test_streamlit_apptest_smoke(self) -> None:
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit.testing.v1.AppTest not available")

        app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
