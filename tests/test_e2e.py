"""Runs the real server with a local Spark, a fake vLLM, and a host that does not resolve."""

import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RATE = 40.0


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
        llm_port, cls.port = free_port(), free_port()
        cls.tmp = tempfile.TemporaryDirectory()
        config = Path(cls.tmp.name) / "config.toml"
        config.write_text(f"""
port = {cls.port}
interval = 1

[[spark]]
name = "here"
host = "local"
llm_ports = [{free_port()}, {llm_port}]

[[spark]]
name = "nowhere"
host = "nowhere.invalid"
""")
        cls.fake = subprocess.Popen([sys.executable, str(HERE / "fake_vllm.py"), str(llm_port), str(RATE)])
        cls.server = subprocess.Popen([sys.executable, str(HERE.parent / "src" / "server.py"), str(config)], stdout=subprocess.DEVNULL)

    @classmethod
    def tearDownClass(cls):
        for p in (cls.server, cls.fake):
            p.terminate()
            p.wait(timeout=5)
        cls.tmp.cleanup()

    def snapshot(self) -> dict | None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/snapshot", timeout=2) as r:
                return json.load(r)
        except OSError:
            return None

    def spark(self, name: str, ready) -> dict:
        def check():
            snap = self.snapshot()
            spark = snap and next(s for s in snap["sparks"] if s["name"] == name)
            return spark if spark and ready(spark) else None
        return wait_for(check, timeout=20)

    def test_local_spark_reports_fake_model_and_its_decode_rate(self):
        here = self.spark("here", lambda s: s["llm"] and s["llm"]["decode_tps"] is not None)
        llm = here["llm"]
        self.assertEqual((here["link"], here["error"]), ("online", None))
        self.assertEqual((llm["backend"], llm["model"], llm["context"]), ("vllm", "acme/Tiny-7B", 32768))
        self.assertEqual((llm["running"], llm["queued"], llm["prefill_tps"]), (3, 0, None))
        self.assertAlmostEqual(llm["decode_tps"], RATE, delta=RATE * 0.1)
        print(f"\nfake vLLM rate {RATE} tok/s, dashboard decode_tps {llm['decode_tps']}", file=sys.stderr)

    def test_unresolvable_host_is_offline_with_an_error(self):
        nowhere = self.spark("nowhere", lambda s: s["link"] == "offline")
        self.assertIsNone(nowhere["hw"])
        self.assertIsNone(nowhere["llm"])
        self.assertIsInstance(nowhere["error"], str)
        self.assertNotEqual(nowhere["error"].strip(), "")
        print(f"\noffline error: {nowhere['error']}", file=sys.stderr)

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
