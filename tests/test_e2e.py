"""Runs the real server with a local Spark, a fake vLLM, and a host that does not resolve."""

import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RATE = 40.0
RATE2 = 90.0
MODEL2 = "/root/.cache/huggingface/hub/models--acme--Tiny-2B/snapshots/5d1c0ffee"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(predicate, timeout: float):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.3)
    raise AssertionError(f"condition not met within {timeout} s")


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.llm_port, cls.llm_port2, cls.port = free_port(), free_port(), free_port()
        llm_port, llm_port2 = cls.llm_port, cls.llm_port2
        cls.tmp = tempfile.TemporaryDirectory()
        mock_bin = Path(cls.tmp.name) / "bin"
        mock_bin.mkdir()
        ss_mock = mock_bin / "ss"
        ss_mock.write_text(
            "#!/usr/bin/env bash\n"
            f"echo '0 0 100.64.0.10:{llm_port} 100.64.0.25:51001'\n"
            f"echo '0 0 100.64.0.10:{llm_port} 100.64.0.25:51002'\n"
            f"echo '0 0 127.0.0.1:{llm_port} 127.0.0.1:51003'\n"
        )
        ss_mock.chmod(ss_mock.stat().st_mode | stat.S_IXUSR)
        ts_mock = mock_bin / "tailscale"
        ts_mock.write_text(
            "#!/usr/bin/env bash\n"
            "cat <<'EOF'\n"
            '{"BackendState":"Running","Peer":{"k":{"HostName":"dev-laptop","OS":"macOS","UserID":7,"TailscaleIPs":["100.64.0.25"]}},'
            '"User":{"7":{"DisplayName":"Test User","LoginName":"test@example.invalid"}}}\n'
            "EOF\n"
        )
        ts_mock.chmod(ts_mock.stat().st_mode | stat.S_IXUSR)
        server_env = dict(os.environ, PATH=f"{mock_bin}:{os.environ.get('PATH', '')}")

        config = Path(cls.tmp.name) / "config.toml"
        config.write_text(f"""
port = {cls.port}
interval = 1

[[spark]]
name = "here"
host = "local"
llm_ports = [{free_port()}, {llm_port}, {llm_port2}]

[[spark]]
name = "nowhere"
host = "nowhere.invalid"
""")
        cls.fakes = [
            subprocess.Popen([sys.executable, str(HERE / "fake_vllm.py"), str(llm_port), str(RATE)]),
            subprocess.Popen([sys.executable, str(HERE / "fake_vllm.py"), str(llm_port2), str(RATE2), MODEL2]),
        ]
        cls.server = subprocess.Popen(
            [sys.executable, str(HERE.parent / "src" / "server.py"), str(config)],
            stdout=subprocess.DEVNULL,
            env=server_env,
        )

    @classmethod
    def tearDownClass(cls):
        for p in (*cls.fakes, cls.server):
            p.terminate()
            p.wait(timeout=5)
        cls.tmp.cleanup()

    def snapshot(self) -> dict | None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/snapshot", timeout=2) as r:
                return json.load(r)
        except OSError:
            return None

    def history(self, path: str) -> dict | None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=2) as r:
                return json.load(r)
        except OSError:
            return None

    def spark(self, name: str, ready) -> dict:
        def check():
            snap = self.snapshot()
            spark = snap and next(s for s in snap["sparks"] if s["name"] == name)
            return spark if spark and ready(spark) else None
        return wait_for(check, timeout=20)

    def test_local_spark_reports_every_model_and_its_decode_rate(self):
        here = self.spark("here", lambda s: len(s["llms"]) == 2 and all(m["decode_tps"] is not None for m in s["llms"]))
        self.assertEqual((here["link"], here["error"]), ("online", None))
        by_model = {m["model"]: m for m in here["llms"]}
        self.assertEqual(sorted(by_model), ["acme/Tiny-2B", "acme/Tiny-7B"])
        for model, rate in (("acme/Tiny-7B", RATE), ("acme/Tiny-2B", RATE2)):
            llm = by_model[model]
            self.assertEqual((llm["backend"], llm["context"]), ("vllm", 32768))
            self.assertEqual((llm["running"], llm["queued"], llm["prefill_tps"]), (3, 0, None))
            self.assertAlmostEqual(llm["decode_tps"], rate, delta=rate * 0.1)
            print(f"\nfake vLLM {model} rate {rate} tok/s, dashboard decode_tps {llm['decode_tps']}", file=sys.stderr)
        self.assertEqual(here["clients"], {
            "status": "ok",
            "tailscale": "ok",
            "ports": {
                str(self.llm_port): [{
                    "ips": ["100.64.0.25"],
                    "connections": 2,
                    "device": "dev-laptop",
                    "os": "macOS",
                    "owner": "Test User",
                    "tailscale": True,
                    "ips_truncated": False,
                }],
                str(self.llm_port2): [],
            },
            "truncated_ports": [],
        })

    def test_unresolvable_host_is_offline_with_an_error(self):
        nowhere = self.spark("nowhere", lambda s: s["link"] == "offline")
        self.assertIsNone(nowhere["hw"])
        self.assertEqual(nowhere["llms"], [])
        self.assertIsNone(nowhere["clients"])
        self.assertIsInstance(nowhere["error"], str)
        self.assertNotEqual(nowhere["error"].strip(), "")
        print(f"\noffline error: {nowhere['error']}", file=sys.stderr)

    def test_history_records_fleet_metrics_in_a_persistent_database(self):
        self.spark("here", lambda s: len(s["llms"]) == 2 and all(m["decode_tps"] is not None for m in s["llms"]))
        end = time.time() + 1

        def check():
            data = self.history(f"/api/history?from={end - 30}&to={end}&buckets=30")
            points = data and [p for p in data["points"] if p["samples"]]
            return data if points and any(p["decode_tps"] is not None for p in points) else None

        data = wait_for(check, timeout=15)
        point = next(p for p in reversed(data["points"]) if p["samples"])
        self.assertAlmostEqual(point["decode_tps"], RATE + RATE2, delta=(RATE + RATE2) * 0.25)
        self.assertIsNotNone(point["mem_used_mb"])
        self.assertTrue((Path(self.tmp.name) / "data" / "sparkwatch.db").exists())

    def test_tokens_api(self):
        def measured():
            data = self.history("/api/tokens")
            return data if data and data["summary"]["daily"]["total"] else None

        data = wait_for(measured, timeout=15)
        self.assertEqual(data["group"], "daily")
        self.assertEqual(set(data["summary"]), {"daily", "weekly", "monthly"})
        self.assertEqual(data["points"][-1]["total"], data["summary"]["daily"]["total"])
        for group, count in (("hourly", 24), ("daily", 30), ("weekly", 12), ("monthly", 12)):
            data = self.history(f"/api/tokens?group={group}")
            self.assertEqual((data["group"], len(data["points"])), (group, count))
        for group in ("", "yearly", "daily&group=weekly"):
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/tokens?group={group}", timeout=2)
            self.assertEqual(error.exception.code, 400)
            error.exception.close()

    def test_events_stream_sends_a_full_snapshot_each_tick(self):
        wait_for(self.snapshot, timeout=10)
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/events", timeout=5) as r:
            messages = []
            while len(messages) < 2:
                line = r.readline().decode()
                if line.startswith("data: "):
                    messages.append(json.loads(line[6:]))
        self.assertEqual([[s["name"] for s in m["sparks"]] for m in messages], [["here", "nowhere"]] * 2)
        self.assertEqual(messages[0]["interval"], 1.0)


if __name__ == "__main__":
    unittest.main()
