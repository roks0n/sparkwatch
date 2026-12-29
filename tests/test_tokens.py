import sqlite3
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from history import FleetSample, History, TokenCounter
from parse import parse_sample
from server import Online, SparkConfig, token_counters
from test_parse import vllm


def utc(stamp):
    return datetime.fromisoformat(stamp).replace(tzinfo=UTC).timestamp()


def fleet(ts):
    return FleetSample(ts, 450, None, None, None, 1, 1)


class TokenHistory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "history.db"
        self.history = History(self.path)

    def tearDown(self):
        self.history.close()

    def test_existing_history_is_not_converted_from_rates(self):
        self.history.record(fleet(100))
        self.history.close()
        conn = sqlite3.connect(self.path)
        conn.executescript("DROP TABLE token_baselines; DROP TABLE fleet_tokens;")
        conn.close()
        self.history = History(self.path)
        self.assertEqual(self.history.query(99, 101, 1)["points"][0]["decode_tps"], 450)
        self.assertTrue(all(p["total"] is None for p in self.history.tokens("daily", 101)["points"]))

    def test_independent_engines_workers_and_restart(self):
        def record(ts, sampled_at, a, b):
            metrics = (f'vllm:generation_tokens_total{{engine="0"}} {a}\n'
                       f'vllm:generation_tokens_total{{engine="1"}} {b}')
            reading, _ = parse_sample(vllm(sampled_at, metrics), None, 2)
            counters = []
            for name, worker in (("head", None), ("worker", "head")):
                counters.extend(token_counters(SparkConfig(name, "local", (8000,), worker), Online(reading)))
            self.history.record(fleet(ts), counters=tuple(counters))

        record(3596, 3596, 100, 200)
        self.assertIsNone(self.history.tokens("daily", 3597)["points"][-1]["total"])
        record(3598, 3598, 5, 230)
        self.history.close()
        self.history = History(self.path)
        record(3600, 3598, 5, 230)
        record(3601, 3596, 999, 999)
        self.assertIsNone(self.history.tokens("hourly", 3602)["points"][-1]["total"])
        record(3602, 3602, 10, 232)
        self.assertEqual(self.history.tokens("daily", 3603)["points"][-1]["total"], 37)

    def record_total(self, stamp, value):
        ts = utc(stamp)
        self.history.record(fleet(ts), counters=(TokenCounter(b"head", ts, value),))

    def test_outage_across_midnight_does_not_count_missed_tokens_on_recovery(self):
        self.record_total("2025-01-01T23:59:56", 100)
        self.record_total("2025-01-01T23:59:58", 110)
        self.record_total("2025-01-02T03:00:00", 1110)
        now = utc("2025-01-02T03:00:01")
        self.assertIsNone(self.history.tokens("daily", now)["summary"]["daily"]["total"])
        self.record_total("2025-01-02T03:00:02", 1117)
        points = self.history.tokens("daily", now + 2)["points"]
        self.assertEqual([p["total"] for p in points[-2:]], [10, 7])

    def test_label_order_does_not_split_one_engine(self):
        spark = SparkConfig("head", "local", (8000,), None)
        model = r'model_name="a,b\"c\\d"'
        for ts, value in enumerate((100, 110, 120, 130), 1):
            labels = f'engine="0",{model}' if ts % 2 else f'{model}, engine="0"'
            metric = f"vllm:generation_tokens_total{{{labels}}} {value}"
            reading, _ = parse_sample(vllm(ts, metric), None, 2)
            self.history.record(fleet(ts), counters=tuple(token_counters(spark, Online(reading))))
        self.assertEqual(self.history.tokens("daily", 5)["points"][-1]["total"], 30)

    def test_gap_limit_uses_interval_and_helper_grace_per_source(self):
        spark = SparkConfig("head", "local", (8000,), None)
        for ts, value in ((1, 100), (35, 110), (70, 200), (80, 207)):
            metrics = f"vllm:generation_tokens_total {value}"
            if ts != 35:
                metrics += f'\nvllm:generation_tokens_total{{engine="other"}} {value}'
            reading, _ = parse_sample(vllm(ts, metrics), None, interval=10, extra_dt=5)
            self.history.record(fleet(ts), counters=tuple(token_counters(spark, Online(reading))))
        self.assertEqual(self.history.tokens("daily", 81)["points"][-1]["total"], 24)

    def record_increase(self, stamp, delta):
        ts = utc(stamp)
        for t, value in ((ts - 2, 100), (ts, 100 + delta)):
            self.history.record(fleet(t), counters=(TokenCounter(b"head", t, value),))

    def test_monday_and_equal_elapsed_cutoffs(self):
        self.record_increase("2024-12-30", 10)
        self.record_increase("2024-12-30T12:30", 20)
        self.record_increase("2025-01-05", 0)
        self.record_increase("2025-01-05T12:30", 5)
        self.record_increase("2025-01-06", 15)
        self.record_increase("2025-01-06T12:30", 10)
        data = self.history.tokens("weekly", utc("2025-01-06T12:30"))
        self.assertEqual(data["points"][-2:], [
            {"t": utc("2024-12-30"), "total": 35}, {"t": utc("2025-01-06"), "total": 15},
        ])
        self.assertEqual(data["summary"]["weekly"], {"total": 15, "previous": 10, "change_pct": 50})
        self.assertEqual(data["summary"]["daily"], {"total": 15, "previous": 0, "change_pct": None})

    def test_month_end_caps_prior_at_leap_day(self):
        self.record_total("2024-02-29T23:59:58", 1)
        self.record_total("2024-02-29T23:59:59", 41)
        self.record_total("2024-03-01", 51)
        data = self.history.tokens("monthly", utc("2024-03-31"))
        self.assertEqual(data["points"][0], {"t": utc("2023-04-01"), "total": None})
        self.assertEqual(data["summary"]["monthly"], {"total": 10, "previous": 40, "change_pct": -75})
