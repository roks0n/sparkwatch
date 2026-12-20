"""SQLite store for Sparkwatch history. Uses only the Python standard library."""

import math
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

MAX_BUCKETS = 2000

SCHEMA = """
CREATE TABLE IF NOT EXISTS fleet_samples (
    ts REAL PRIMARY KEY,
    decode_tps REAL,
    power_w REAL,
    mem_used_mb REAL,
    gpu_temp_c REAL,
    online INTEGER NOT NULL,
    sparks INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS spark_samples (
    ts REAL NOT NULL,
    spark TEXT NOT NULL,
    online INTEGER NOT NULL,
    decode_tps REAL,
    power_w REAL,
    mem_used_mb REAL,
    gpu_temp_c REAL,
    PRIMARY KEY (ts, spark)
);
CREATE INDEX IF NOT EXISTS idx_spark_samples_ts ON spark_samples(ts);
"""


@dataclass(frozen=True)
class FleetSample:
    ts: float
    decode_tps: float | None
    power_w: float | None
    mem_used_mb: float | None
    gpu_temp_c: float | None
    online: int
    sparks: int


@dataclass(frozen=True)
class SparkSample:
    ts: float
    spark: str
    online: bool
    decode_tps: float | None
    power_w: float | None
    mem_used_mb: float | None
    gpu_temp_c: float | None


class History:
    """One connection shared by the recorder thread and the HTTP handlers under a lock."""

    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def record(self, fleet: FleetSample, sparks: tuple[SparkSample, ...] = ()) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO fleet_samples"
                " (ts, decode_tps, power_w, mem_used_mb, gpu_temp_c, online, sparks)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (fleet.ts, fleet.decode_tps, fleet.power_w, fleet.mem_used_mb,
                 fleet.gpu_temp_c, fleet.online, fleet.sparks),
            )
            if sparks:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO spark_samples"
                    " (ts, spark, online, decode_tps, power_w, mem_used_mb, gpu_temp_c)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [(s.ts, s.spark, int(s.online), s.decode_tps, s.power_w, s.mem_used_mb, s.gpu_temp_c)
                     for s in sparks],
                )
            self._conn.commit()

    def query(self, from_ts: float, to_ts: float, buckets: int = 600) -> dict:
        if not (math.isfinite(from_ts) and math.isfinite(to_ts)):
            raise ValueError("from and to must be finite numbers")
        if buckets < 1:
            raise ValueError("buckets must be at least 1")
        buckets = min(int(buckets), MAX_BUCKETS)
        with self._lock:
            if from_ts <= 0:  # "all": start at the oldest stored sample
                row = self._conn.execute(
                    "SELECT MIN(ts) FROM fleet_samples WHERE ts < ?", (to_ts,)).fetchone()
                from_ts = row[0] if row and row[0] is not None else to_ts - 1.0
            if to_ts <= from_ts:
                raise ValueError("to must be greater than from")
            bucket_s = (to_ts - from_ts) / buckets
            rows = self._conn.execute(
                "SELECT CAST((ts - ?) / ? AS INTEGER) AS bucket,"
                " AVG(decode_tps), AVG(power_w), AVG(mem_used_mb), AVG(gpu_temp_c), COUNT(*) "
                "FROM fleet_samples WHERE ts >= ? AND ts < ? GROUP BY bucket",
                (from_ts, bucket_s, from_ts, to_ts),
            ).fetchall()
        by_bucket = {}
        for bucket, decode, power, mem, temp, count in rows:
            if 0 <= bucket < buckets:
                by_bucket[bucket] = (decode, power, mem, temp, count)

        def rounded(value):
            return None if value is None else round(value, 3)

        points = []
        for i in range(buckets):
            row = by_bucket.get(i)
            decode, power, mem, temp, count = row if row else (None, None, None, None, 0)
            points.append({
                "t": from_ts + i * bucket_s,
                "decode_tps": rounded(decode),
                "power_w": rounded(power),
                "mem_used_mb": rounded(mem),
                "gpu_temp_c": rounded(temp),
                "samples": count,
            })
        return {"from": from_ts, "to": to_ts, "bucket_s": bucket_s, "points": points}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
