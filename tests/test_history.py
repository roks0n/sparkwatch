import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from history import FleetSample, History, SparkSample


def fleet(ts, decode=None, power=None, mem=None, temp=None, online=1, sparks=1):
    return FleetSample(ts, decode, power, mem, temp, online, sparks)


class HistoryStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "data" / "sparkwatch.db"
        self.history = History(self.path)

    def tearDown(self):
        self.history.close()
        self.tmp.cleanup()

    def test_records_average_per_bucket_and_keeps_empty_buckets_as_gaps(self):
        self.history.record(fleet(100.0, decode=100.0, power=50.0, mem=1000.0, temp=40.0))
        self.history.record(fleet(102.0, decode=200.0, power=60.0, mem=2000.0, temp=50.0))
        self.history.record(fleet(107.0, decode=300.0, power=70.0, mem=3000.0, temp=60.0))
        result = self.history.query(100.0, 110.0, buckets=2)
        self.assertEqual(result["bucket_s"], 5.0)
        first, second = result["points"]
        self.assertAlmostEqual(first["decode_tps"], 150.0)
        self.assertAlmostEqual(first["power_w"], 55.0)
        self.assertAlmostEqual(first["mem_used_mb"], 1500.0)
        self.assertAlmostEqual(first["gpu_temp_c"], 45.0)
        self.assertEqual(first["samples"], 2)
        self.assertAlmostEqual(second["decode_tps"], 300.0)
        self.assertEqual(second["samples"], 1)

    def test_missing_values_stay_null_and_are_not_zero(self):
        self.history.record(fleet(100.0, decode=None, power=50.0, mem=1000.0, temp=None, online=1, sparks=2))
        (point,) = self.history.query(99.0, 101.0, buckets=1)["points"]
        self.assertIsNone(point["decode_tps"])
        self.assertIsNone(point["gpu_temp_c"])
        self.assertAlmostEqual(point["power_w"], 50.0)
        self.assertEqual(point["samples"], 1)

    def test_rows_persist_after_the_database_is_reopened(self):
        self.history.record(fleet(100.0, decode=42.0, power=12.0, mem=300.0, temp=55.0))
        self.history.close()
        self.history = History(self.path)
        (point,) = self.history.query(99.0, 101.0, buckets=1)["points"]
        self.assertAlmostEqual(point["decode_tps"], 42.0)
        self.assertAlmostEqual(point["gpu_temp_c"], 55.0)

    def test_all_range_starts_at_the_oldest_sample(self):
        self.history.record(fleet(1000.0, decode=10.0))
        self.history.record(fleet(1002.0, decode=20.0))
        result = self.history.query(0.0, 1004.0, buckets=2)
        self.assertEqual(result["from"], 1000.0)
        self.assertAlmostEqual(result["points"][0]["decode_tps"], 10.0)
        self.assertAlmostEqual(result["points"][1]["decode_tps"], 20.0)

    def test_spark_rows_are_stored_with_the_fleet_row(self):
        self.history.record(fleet(100.0, decode=10.0, power=5.0, mem=100.0, temp=44.0, online=1, sparks=2),
                            (SparkSample(100.0, "spark-1", True, 10.0, 5.0, 100.0, 44.0),
                             SparkSample(100.0, "spark-2", False, None, None, None, None)))
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute(
                "SELECT spark, online, decode_tps, gpu_temp_c FROM spark_samples ORDER BY spark").fetchall()
        self.assertEqual(rows, [("spark-1", 1, 10.0, 44.0), ("spark-2", 0, None, None)])

    def test_bad_ranges_are_rejected(self):
        for from_ts, to_ts, buckets in ((10.0, 10.0, 10), (10.0, 5.0, 10), (0.0, 10.0, 0), (float("nan"), 10.0, 10)):
            with self.subTest(from_ts=from_ts, to_ts=to_ts, buckets=buckets), self.assertRaises(ValueError):
                self.history.query(from_ts, to_ts, buckets)

    def test_bucket_count_is_capped(self):
        self.history.record(fleet(100.0, decode=1.0))
        self.assertEqual(len(self.history.query(99.0, 101.0, buckets=999999)["points"]), 2000)


if __name__ == "__main__":
    unittest.main()
