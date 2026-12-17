"""Unit tests for Phase 6 model training and evaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.train import (
    chronological_split,
    evaluate_baselines,
    evaluate_predictions,
    get_feature_columns,
    save_artifacts,
    train_and_select_model,
)


class TestModels(unittest.TestCase):
    """Test suite for src.models.train."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _make_synthetic_features(self, n_rows: int = 100) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        origin_ts = pd.date_range("2016-01-08 00:00:00", periods=n_rows, freq="1h")
        target_ts = origin_ts + pd.Timedelta(hours=1)
        origin_val = 500.0 + rng.normal(0, 20, size=n_rows)
        lag24 = 490.0 + rng.normal(0, 25, size=n_rows)
        target_val = 0.9 * origin_val + 0.1 * lag24 + rng.normal(0, 5, size=n_rows)

        return pd.DataFrame(
            {
                "forecast_origin_timestamp": origin_ts,
                "target_timestamp": target_ts,
                "building_id": "test_bldg",
                "target_hour": target_ts.hour,
                "consumption_at_origin": origin_val,
                "consumption_24h_before_origin": lag24,
                "target_electricity_kwh": target_val,
            }
        )

    def test_chronological_split_no_shuffle(self) -> None:
        df = self._make_synthetic_features(100)
        train_df, val_df, test_df = chronological_split(df, 0.70, 0.15)
        self.assertEqual(len(train_df), 70)
        self.assertEqual(len(val_df), 15)
        self.assertEqual(len(test_df), 15)
        self.assertTrue(
            train_df["forecast_origin_timestamp"].max()
            < val_df["forecast_origin_timestamp"].min()
        )
        self.assertTrue(
            val_df["forecast_origin_timestamp"].max()
            < test_df["forecast_origin_timestamp"].min()
        )

    def test_get_feature_columns_excludes_non_features(self) -> None:
        df = self._make_synthetic_features(20)
        cols = get_feature_columns(df)
        self.assertEqual(
            cols,
            ["target_hour", "consumption_at_origin", "consumption_24h_before_origin"],
        )

    def test_evaluate_baselines_and_predictions(self) -> None:
        df = self._make_synthetic_features(100)
        _, val_df, test_df = chronological_split(df)
        res = evaluate_baselines(val_df, test_df)
        self.assertIn("persistence", res)
        self.assertIn("seasonal_naive_24h", res)
        self.assertIn("mae", res["persistence"]["validation"])
        self.assertIn("rmse", res["persistence"]["test"])

        perfect = evaluate_predictions(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
        self.assertEqual(perfect["mae"], 0.0)
        self.assertEqual(perfect["rmse"], 0.0)
        self.assertEqual(perfect["r2"], 1.0)

    def test_train_select_and_save_reload(self) -> None:
        df = self._make_synthetic_features(120)
        feature_cols = get_feature_columns(df)
        train_df, val_df, test_df = chronological_split(df)

        best_name, best_model, val_metrics = train_and_select_model(
            train_df, val_df, feature_cols, random_state=42
        )
        self.assertIn(best_name, {"linear_regression", "random_forest", "xgboost"})
        self.assertEqual(len(val_metrics), 3)

        model_path = self.tmp_path / "model.joblib"
        meta_path = self.tmp_path / "meta.json"
        summary_path = self.tmp_path / "summary.json"
        save_artifacts(
            best_model,
            best_name,
            feature_cols,
            {"selected_model": best_name},
            model_path=model_path,
            metadata_path=meta_path,
            summary_path=summary_path,
        )

        reloaded = joblib.load(model_path)
        preds = reloaded.predict(test_df[feature_cols])
        self.assertEqual(preds.shape, (len(test_df),))


if __name__ == "__main__":
    unittest.main()
