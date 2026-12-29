"""SQLite store for Sparkwatch history. Uses only the Python standard library."""

import math
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

MAX_BUCKETS = 2000
TOKEN_BUCKETS = {"hourly": 24, "daily": 30, "weekly": 12, "monthly": 12}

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
CREATE TABLE IF NOT EXISTS token_baselines (
    source BLOB PRIMARY KEY,
    sampled_at REAL NOT NULL,
    counter INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS fleet_tokens (
    ts REAL PRIMARY KEY,
    cumulative INTEGER NOT NULL
);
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


@dataclass(frozen=True)
class TokenCounter:
    source: bytes
    sampled_at: float
    value: int
    max_dt: float = 10.0


def _starts(group: str, now: float, count: int) -> list[int]:
    hour = datetime.fromtimestamp(now, UTC).replace(minute=0, second=0, microsecond=0)
    day = hour.replace(hour=0)
    start = {
        "hourly": hour,
        "daily": day,
        "weekly": day - timedelta(days=day.weekday()),
        "monthly": day.replace(day=1),
    }[group]
    starts = [int(start.timestamp())]
    for _ in range(count - 1):
        if group == "monthly":
            start = (start - timedelta(days=1)).replace(day=1)
        else:
            start -= timedelta(hours={"hourly": 1, "daily": 24, "weekly": 168}[group])
        starts.append(int(start.timestamp()))
    return starts[::-1]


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

    def record(self, fleet: FleetSample, sparks: tuple[SparkSample, ...] = (),
               counters: tuple[TokenCounter, ...] = ()) -> None:
        with self._lock, self._conn:
            if counters:
                self._record_tokens(fleet.ts, counters)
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

    def _record_tokens(self, ts: float, counters: tuple[TokenCounter, ...]) -> None:
        latest = self._conn.execute("SELECT MAX(ts) FROM fleet_samples").fetchone()[0]
        if latest is not None and ts <= latest:
            return
        deltas = []
        for sample in counters:
            old = self._conn.execute(
                "SELECT sampled_at, counter FROM token_baselines WHERE source = ?", (sample.source,)
            ).fetchone()
            if old and sample.sampled_at <= old[0]:
                continue
            if old and sample.sampled_at - old[0] < sample.max_dt and sample.value >= old[1]:
                deltas.append(sample.value - old[1])
            self._conn.execute(
                "INSERT OR REPLACE INTO token_baselines VALUES (?, ?, ?)",
                (sample.source, sample.sampled_at, sample.value),
            )
        if deltas:
            self._conn.execute(
                "INSERT INTO fleet_tokens VALUES (?, ? + COALESCE("
                "(SELECT cumulative FROM fleet_tokens ORDER BY ts DESC LIMIT 1), 0))",
                (ts, sum(deltas)),
            )

    def _tokens_between(self, start: float, end: float) -> int | None:
        """Two index seeks per [start, end), independent of the number of samples."""
        sql = "SELECT ts, cumulative FROM fleet_tokens WHERE ts < ? ORDER BY ts DESC LIMIT 1"
        last = self._conn.execute(sql, (end,)).fetchone()
        if last is None or last[0] < start:
            return None
        before = self._conn.execute(sql, (start,)).fetchone()
        return last[1] - (before[1] if before else 0)

    def tokens(self, group: str, now: float) -> dict:
        if group not in TOKEN_BUCKETS:
            raise ValueError("group must be hourly, daily, weekly or monthly")
        starts = _starts(group, now, TOKEN_BUCKETS[group])
        summary = {}
        with self._lock:
            points = [{"t": start, "total": self._tokens_between(start, end)}
                      for start, end in zip(starts, starts[1:] + [now])]
            for period in ("daily", "weekly", "monthly"):
                prior, current = _starts(period, now, 2)
                total = self._tokens_between(current, now)
                previous = self._tokens_between(prior, min(current, prior + (now - current)))
                change = (total - previous) * 100 / previous if previous and total is not None else None
                summary[period] = {"total": total, "previous": previous, "change_pct": change}
        return {"group": group, "summary": summary, "points": points}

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
