"""Unit tests for Phase 7 model evaluation and error analysis."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.models.evaluate import (
    compute_error_dataframe,
    compute_group_errors,
    compute_metrics,
    load_model_and_metadata,
)
from src.models.train import chronological_split


class TestEvaluation(unittest.TestCase):
    """Test suite for src.models.evaluate."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_compute_metrics_and_residuals(self) -> None:
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([110.0, 190.0, 300.0])
        m = compute_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["mae"], 6.6667, places=4)
        self.assertAlmostEqual(m["rmse"], 8.1650, places=4)
        self.assertGreater(m["r2"], 0.9)

    def test_zero_actual_safe_pct_error_and_grouping(self) -> None:
        val_df = pd.DataFrame(
            {
                "target_timestamp": pd.to_datetime(
                    [
                        "2017-06-01 08:00:00",
                        "2017-06-01 09:00:00",
                        "2017-06-03 08:00:00",  # Saturday
                    ]
                ),
                "target_electricity_kwh": [0.0, 100.0, 50.0],
            }
        )
        preds = np.array([10.0, 90.0, 60.0])
        err_df = compute_error_dataframe(val_df, preds)

        self.assertTrue(np.isnan(err_df.loc[0, "pct_error"]))
        self.assertAlmostEqual(err_df.loc[1, "residual"], 10.0)
        self.assertAlmostEqual(err_df.loc[2, "residual"], -10.0)

        grouped = compute_group_errors(err_df, "day_type")
        self.assertEqual(set(grouped["day_type"]), {"Weekday", "Weekend"})

    def test_load_model_and_chronological_split_without_modifying(self) -> None:
        # Create synthetic model & metadata
        X = np.array([[1.0], [2.0], [3.0], [4.0]])
        y = np.array([2.0, 4.0, 6.0, 8.0])
        reg = LinearRegression().fit(X, y)

        model_path = self.tmp_path / "model.joblib"
        meta_path = self.tmp_path / "meta.json"
        joblib.dump(reg, model_path)
        meta_path.write_text(
            json.dumps({"selected_model": "linear_regression", "feature_columns": ["f1"]}),
            encoding="utf-8",
        )
        model_bytes_before = model_path.read_bytes()

        loaded_model, loaded_meta = load_model_and_metadata(model_path, meta_path)
        self.assertEqual(loaded_meta["feature_columns"], ["f1"])
        preds = loaded_model.predict(np.array([[5.0]]))
        self.assertAlmostEqual(float(preds[0]), 10.0, places=5)
        self.assertEqual(model_path.read_bytes(), model_bytes_before)

        # Verify split proportions
        df = pd.DataFrame({"x": range(100)})
        tr, va, te = chronological_split(df, 0.70, 0.15)
        self.assertEqual((len(tr), len(va), len(te)), (70, 15, 15))


if __name__ == "__main__":
    unittest.main()
