"""Unit tests for Phase 3 data preprocessing using small synthetic datasets."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.preprocess import (
    inspect_electricity_quality,
    load_and_validate_building,
    save_processed_dataset,
    select_best_building,
)


class TestPreprocess(unittest.TestCase):
    """Test suite for src.data.preprocess."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_csv(self, filename: str, df: pd.DataFrame) -> Path:
        path = self.tmp_path / filename
        df.to_csv(path, index=False)
        return path

    def test_completeness_and_building_selection(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": [
                    "2016-01-01 00:00:00",
                    "2016-01-01 01:00:00",
                    "2016-01-01 02:00:00",
                    "2016-01-01 03:00:00",
                ],
                "b_missing": [10.0, None, None, 12.0],
                "b_negative": [10.0, -1.0, 11.0, 12.0],
                "b_constant": [5.0, 5.0, 5.0, 5.0],
                "b_good": [10.0, 12.5, 15.0, 11.0],
            }
        )
        csv_path = self._write_csv("elec.csv", df)
        quality_df, meta = inspect_electricity_quality(csv_path, chunksize=2)

        self.assertEqual(meta["total_rows"], 4)
        self.assertEqual(meta["num_buildings"], 4)

        b_missing_row = quality_df[quality_df["building_id"] == "b_missing"].iloc[0]
        self.assertEqual(b_missing_row["valid_count"], 2)
        self.assertEqual(b_missing_row["missing_count"], 2)
        self.assertAlmostEqual(b_missing_row["missing_pct"], 50.0)

        selected, top_df = select_best_building(quality_df, top_n=5)
        self.assertEqual(selected, "b_good")
        self.assertEqual(len(top_df), 2)  # b_good and b_missing (b_negative & b_constant excluded)

    def test_timestamp_parsing_sorting_and_duplicates(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": [
                    "2016-01-01 02:00:00",
                    "2016-01-01 00:00:00",
                    "2016-01-01 00:00:00",  # duplicate
                    "not-a-timestamp",      # invalid
                ],
                "b_test": [20.0, 10.0, 10.0, 30.0],
            }
        )
        csv_path = self._write_csv("elec_ts.csv", df)
        processed_df, summary = load_and_validate_building(csv_path, "b_test")

        self.assertEqual(summary["invalid_timestamp_count"], 1)
        self.assertEqual(summary["duplicate_timestamp_count"], 1)
        self.assertEqual(summary["missing_hourly_intervals"], 1)  # 01:00:00 is missing
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(processed_df["timestamp"]))
        # First two valid sorted rows should be 00:00:00, then 02:00:00
        valid_ts = processed_df["timestamp"].dropna().tolist()
        self.assertEqual(valid_ts, sorted(valid_ts))

    def test_missing_negative_and_zero_preservation(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": [
                    "2016-01-01 00:00:00",
                    "2016-01-01 01:00:00",
                    "2016-01-01 02:00:00",
                    "2016-01-01 03:00:00",
                ],
                "b_vals": [0.0, None, -5.0, 25.0],
            }
        )
        csv_path = self._write_csv("elec_vals.csv", df)
        processed_df, summary = load_and_validate_building(csv_path, "b_vals")

        self.assertEqual(summary["zero_reading_count"], 1)
        self.assertEqual(summary["missing_reading_count"], 1)
        self.assertEqual(summary["negative_reading_count"], 1)
        # Verify zero, NaN, and negative are preserved without silent modification
        self.assertEqual(processed_df.loc[0, "electricity_kwh"], 0.0)
        self.assertTrue(pd.isna(processed_df.loc[1, "electricity_kwh"]))
        self.assertEqual(processed_df.loc[2, "electricity_kwh"], -5.0)

    def test_output_columns_and_save_without_modifying_input(self) -> None:
        df = pd.DataFrame(
            {
                "timestamp": ["2016-01-01 00:00:00", "2016-01-01 01:00:00"],
                "b_out": [15.5, 16.2],
            }
        )
        csv_path = self._write_csv("raw_input.csv", df)
        raw_before = csv_path.read_text(encoding="utf-8")

        processed_df, summary = load_and_validate_building(csv_path, "b_out")
        out_path = self.tmp_path / "processed" / "selected.csv"
        save_processed_dataset(processed_df, out_path, summary=summary)

        self.assertTrue(out_path.exists())
        loaded_out = pd.read_csv(out_path)
        self.assertEqual(
            list(loaded_out.columns),
            ["timestamp", "building_id", "electricity_kwh"],
        )
        self.assertEqual(len(loaded_out), 2)
        self.assertEqual(csv_path.read_text(encoding="utf-8"), raw_before)


if __name__ == "__main__":
    unittest.main()
