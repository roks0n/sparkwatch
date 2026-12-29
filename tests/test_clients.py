"""Synthetic unit, sampler, server, and UI tests for Phase 1 connected clients."""

import json
import os
import select
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import parse
import server
from history import History
from parse import Client, Clients, parse_sample
from server import Collector, Connecting, Offline, Online, SparkConfig, history_rows, spark_view

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_SH = ROOT / "src" / "sample.sh"
INDEX_HTML = ROOT / "src" / "index.html"
IDLE = [s for s in (Path(__file__).parent / "fixtures" / "spark-idle.txt").read_text().split("__END__\n") if s.strip()]


def with_vllm(
    t: float = 100.0,
    ports: tuple[int, ...] = (8000,),
    clients_section: str | None = None,
    *,
    base: str | None = None,
    gen_tokens: int = 100,
    prefill: tuple[int, float, int] | None = None,
) -> str:
    lines = (IDLE[0] if base is None else base).splitlines()
    out = "\n".join([lines[0], str(t)] + lines[2:]) + "\n"
    for port in ports:
        models = json.dumps({"data": [{"id": f"acme/Model-{port}", "max_model_len": 32768}]})
        metric_lines = [f"vllm:generation_tokens_total {gen_tokens}"]
        if prefill is not None:
            kv, secs, count = prefill
            metric_lines.extend([
                f"vllm:request_prefill_kv_computed_tokens_sum {kv}",
                f"vllm:request_prefill_time_seconds_sum {secs}",
                f"vllm:request_prefill_time_seconds_count {count}",
            ])
        out += f"__LLM {port} /v1/models__\n{models}\n__LLM {port} /metrics__\n" + "\n".join(metric_lines) + "\n"
    if clients_section is not None:
        out += f"__CLIENTS__\n{clients_section}\n"
    return out


def write_exec(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def make_mock_env(
    tmp: Path,
    *,
    curl_body: str,
    ss_script: str | None = None,
    tailscale_script: str | None = None,
    include_python3: bool = True,
) -> dict[str, str]:
    """Create a strictly isolated PATH with synthetic mocks and standard coreutils only."""
    bin_dir = tmp / "bin"
    bin_dir.mkdir()

    # Link only safe standard utilities needed by sample.sh and mocks (never ss or tailscale).
    for cmd in ("bash", "cat", "date", "grep", "df", "tail", "nproc", "timeout", "sleep"):
        target = shutil.which(cmd)
        if not target:
            raise RuntimeError(f"required utility {cmd} not found in PATH")
        (bin_dir / cmd).symlink_to(target)
    if include_python3:
        (bin_dir / "python3").symlink_to(sys.executable)

    write_exec(bin_dir / "nvidia-smi", "#!/usr/bin/env bash\necho 'NVIDIA GB10, 0, 38, 5.2, 405'\n")
    write_exec(bin_dir / "curl", curl_body)
    if ss_script is not None:
        write_exec(bin_dir / "ss", ss_script)
    if tailscale_script is not None:
        write_exec(bin_dir / "tailscale", tailscale_script)

    env = {"PATH": str(bin_dir), "LC_ALL": "C"}
    if "HOME" in os.environ:
        env["HOME"] = os.environ["HOME"]
    return env


def run_one_sample(env: dict[str, str], ports: list[int]) -> str:
    """Run sample.sh in a subprocess and capture the first complete sample before __END__."""
    bash = shutil.which("bash")
    assert bash is not None
    proc = subprocess.Popen(
        [bash, "-s", "--", "1", *map(str, ports)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    proc.stdin.write(SAMPLE_SH.read_bytes())
    proc.stdin.close()
    chunks = []
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            if line == b"__END__\n":
                break
            chunks.append(line.decode("utf-8", errors="replace"))
    finally:
        proc.kill()
        proc.wait(timeout=5)
        proc.stdout.close()
        proc.stderr.close()
    return "".join(chunks)


class ParseClientsTests(unittest.TestCase):
    def test_missing_clients_section_is_none_distinct_from_empty(self):
        reading, _ = parse_sample(with_vllm(100.0, (8000,), clients_section=None), None, 2)
        self.assertIsNone(reading.clients)

    def test_empty_port_list_is_ok_and_empty(self):
        payload = json.dumps({"status": "ok", "tailscale": "skipped", "ports": {"8000": []}})
        reading, _ = parse_sample(with_vllm(100.0, (8000,), payload), None, 2)
        self.assertEqual(reading.clients, Clients("ok", "skipped", {8000: ()}))

    def test_unavailable_status_is_distinct_from_empty(self):
        payload = json.dumps({"status": "unavailable", "reason": "ss"})
        reading, _ = parse_sample(with_vllm(100.0, (8000,), payload), None, 2)
        self.assertEqual(reading.clients, Clients("unavailable", None, {}))

    def test_malformed_clients_section_never_breaks_hw_or_llm(self):
        for bad in ("", "not json", "[]", json.dumps({"status": "ok", "ports": "bad"})):
            with self.subTest(bad=bad):
                reading, _ = parse_sample(with_vllm(100.0, (8000,), bad), None, 2)
                self.assertEqual(reading.clients, Clients("unavailable", None, {}))
                self.assertEqual(reading.hw.cpu.cores, 20)
                self.assertEqual(len(reading.llms), 1)

    def test_deeply_nested_clients_json_degrades_to_unavailable_and_keeps_metrics(self):
        depth = 100_000
        _, mem = parse_sample(with_vllm(100.0, (8000,), base=IDLE[0], gen_tokens=1000), None, 2)
        cases = (
            ("nested_list", "[" * depth + "]" * depth),
            ("nested_dict", '{"a":' * depth + "{}" + "}" * depth),
        )
        for label, payload in cases:
            with self.subTest(case=label):
                sample = with_vllm(102.0, (8000,), payload, base=IDLE[1], gen_tokens=1100)
                reading, _ = parse_sample(sample, mem, 2)
                self.assertEqual(reading.clients, Clients("unavailable", None, {}))
                self.assertEqual(reading.hw.cpu.cores, 20)
                self.assertEqual(reading.hw.cpu.util_pct, 3.1)
                self.assertEqual(len(reading.llms), 1)
                self.assertEqual(reading.llms[0].decode_tps, 50.0)

        sentinel = '{"sentinel":"deep"}'
        orig_loads = parse.json.loads

        def fake_loads(raw, *args, **kwargs):
            if raw == sentinel:
                raise RecursionError("maximum recursion depth exceeded")
            return orig_loads(raw, *args, **kwargs)

        sample = with_vllm(102.0, (8000,), sentinel, base=IDLE[1], gen_tokens=1100)
        with mock.patch.object(parse.json, "loads", side_effect=fake_loads):
            reading, _ = parse_sample(sample, mem, 2)
        self.assertEqual(reading.clients, Clients("unavailable", None, {}))
        self.assertEqual(reading.hw.cpu.cores, 20)
        self.assertEqual(reading.hw.cpu.util_pct, 3.1)
        self.assertEqual(len(reading.llms), 1)
        self.assertEqual(reading.llms[0].decode_tps, 50.0)

    def test_sanitizes_hostile_fields_normalizes_ips_and_drops_emails(self):
        long_email_host = "a" * 85 + "@corp.example"
        long_email_owner = "b" * 85 + "@corp.example"
        payload = json.dumps({
            "status": "ok",
            "tailscale": "ok",
            "ports": {
                "8000": [
                    {
                        "ips": ["::ffff:100.64.0.25", "fd7a:115c:a1e0:0::25", "127.0.0.1", "not-an-ip"],
                        "connections": 3,
                        "device": "alice\u202e\r\n__END__\t\u200bmbp.tail99999.ts.net.",
                        "os": "macOS\x00\u206615\u2069",
                        "owner": "alice@example.com",
                        "tailscale": False,  # recomputed as True from validated IPs
                        "login_name": "secret@example.com",
                        "node_key": "nodekey:secret",
                    },
                    {
                        "ips": ["192.168.1.40"],
                        "connections": 2,
                        "device": long_email_host,
                        "os": None,
                        "owner": long_email_owner,
                        "tailscale": True,  # recomputed as False
                    },
                    {
                        "ips": ["192.168.1.41"],
                        "connections": 1,
                        "device": "workstation.tail12345.ts.net",
                        "os": None,
                        "owner": "Office\u200b Desk",
                    },
                    {"ips": ["100.64.0.50"], "connections": True},  # bool rejected
                    {"ips": ["100.64.0.51"], "connections": 0},     # non-positive rejected
                    {"ips": ["127.0.0.1"], "connections": 2},       # loopback-only rejected
                ],
                "9999": [{"ips": ["100.64.0.99"], "connections": 1}],  # non-serving port ignored
            },
        })
        reading, _ = parse_sample(with_vllm(100.0, (8000,), payload), None, 2)
        self.assertEqual(reading.clients, Clients(
            status="ok",
            tailscale="ok",
            ports={
                8000: (
                    Client(("100.64.0.25", "fd7a:115c:a1e0::25"), 3, "alice __END__ mbp", "macOS 15", None, True),
                    Client(("192.168.1.40",), 2, None, None, None, False),
                    Client(("192.168.1.41",), 1, "workstation", None, "Office Desk", False),
                ),
            },
        ))

    def test_bad_port_keys_and_oversized_port_strings_do_not_break_metrics(self):
        huge_digits = "9" * 5000
        payload = json.dumps({
            "status": "ok",
            "tailscale": "skipped",
            "ports": {
                "²": [{"ips": ["100.64.0.25"], "connections": 1}],
                huge_digits: [{"ips": ["100.64.0.25"], "connections": 1}],
                "99999": [{"ips": ["100.64.0.25"], "connections": 1}],
                "8000": [],
            },
            "truncated_ports": ["²", huge_digits, True, "99999"],
        })
        sample = (
            with_vllm(100.0, (8000,), clients_section=None)
            + f"__LLM \u0668\u0660\u0660\u0660 /v1/models__\n{{}}\n"
            + f"__LLM {huge_digits} /v1/models__\n{{}}\n"
            + f"__CLIENTS__\n{payload}\n"
        )
        reading, _ = parse_sample(sample, None, 2)
        self.assertEqual(reading.hw.cpu.cores, 20)
        self.assertEqual(len(reading.llms), 1)
        self.assertEqual(reading.clients, Clients("ok", "skipped", {8000: ()}, ()))

    def test_parser_propagates_and_detects_peer_and_ip_truncation(self):
        peers_65 = [{"ips": [f"100.64.1.{i}"], "connections": 1} for i in range(1, 66)]
        peers_65[0]["ips"] = [f"100.64.2.{i}" for i in range(1, 10)]  # 9 IPs -> capped at 8
        payload = json.dumps({"status": "ok", "tailscale": "ok", "ports": {"8000": peers_65}})
        reading, _ = parse_sample(with_vllm(100.0, (8000,), payload), None, 2)
        assert reading.clients is not None
        self.assertEqual(reading.clients.truncated_ports, (8000,))
        self.assertEqual(len(reading.clients.ports[8000]), 64)
        nine_ip_peer = next(c for c in reading.clients.ports[8000] if c.ips[0] == "100.64.2.1")
        self.assertEqual(len(nine_ip_peer.ips), 8)
        self.assertTrue(nine_ip_peer.ips_truncated)

        # Also honors explicit truncated_ports and ips_truncated flags from sampler.
        flagged = json.dumps({
            "status": "ok",
            "tailscale": "ok",
            "ports": {"8000": [{"ips": ["100.64.0.25"], "connections": 2, "ips_truncated": True}]},
            "truncated_ports": ["8000"],
        })
        r2, _ = parse_sample(with_vllm(102.0, (8000,), flagged), None, 2)
        assert r2.clients is not None
        self.assertEqual(r2.clients.truncated_ports, (8000,))
        self.assertTrue(r2.clients.ports[8000][0].ips_truncated)
        view = spark_view(SparkConfig("spark-1", "local", (8000,), None), Online(r2))
        self.assertEqual(view["clients"]["truncated_ports"], ["8000"])
        self.assertTrue(view["clients"]["ports"]["8000"][0]["ips_truncated"])

    def test_no_stale_clients_across_samples_or_offline_links(self):
        p1 = json.dumps({"status": "ok", "tailscale": "ok", "ports": {
            "8000": [{"ips": ["100.64.0.25"], "connections": 2, "device": "laptop", "os": "linux", "owner": "Alice"}],
        }})
        p2 = json.dumps({"status": "ok", "tailscale": "skipped", "ports": {"8000": []}})
        r1, mem = parse_sample(with_vllm(100.0, (8000,), p1), None, 2)
        r2, _ = parse_sample(with_vllm(102.0, (8000,), p2), mem, 2)
        self.assertEqual(len(r1.clients.ports[8000]), 1)
        self.assertEqual(r2.clients.ports[8000], ())

        cfg = SparkConfig("spark-1", "local", (8000,), None)
        online_view = spark_view(cfg, Online(r1))
        self.assertEqual(online_view["clients"]["ports"]["8000"][0]["device"], "laptop")
        self.assertIsNone(spark_view(cfg, Offline("down"))["clients"])
        self.assertIsNone(spark_view(cfg, Connecting())["clients"])

    def test_no_client_data_is_persisted_to_history_sqlite(self):
        payload = json.dumps({"status": "ok", "tailscale": "ok", "ports": {
            "8000": [{"ips": ["100.64.0.25"], "connections": 2, "device": "alice-mbp", "os": "macOS", "owner": "Alice"}],
        }})
        reading, _ = parse_sample(with_vllm(100.0, (8000,), payload), None, 2)
        cfg = SparkConfig("spark-1", "local", (8000,), None)
        snap = {"generated_at": 100.0, "interval": 2.0, "sparks": [spark_view(cfg, Online(reading))]}
        fleet, sparks = history_rows(snap)
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "sparkwatch.db"
            h = History(db_path)
            h.record(fleet, sparks, tuple(server.token_counters(cfg, Online(reading))))
            h.close()
            raw_bytes = db_path.read_bytes()
            for token in (b"alice-mbp", b"100.64.0.25", b"Alice", b"clients"):
                self.assertNotIn(token, raw_bytes)
            conn = sqlite3.connect(db_path)
            try:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            finally:
                conn.close()
            self.assertEqual(tables, {"fleet_samples", "spark_samples", "token_baselines", "fleet_tokens"})


class SyntheticSamplerTests(unittest.TestCase):
    CURL_TWO_PORTS = """#!/usr/bin/env bash
url="${@: -1}"
case "$url" in
  http://127.0.0.1:8000/v1/models) echo '{"data":[{"id":"acme/Model-A","max_model_len":32768}]}' ;;
  http://127.0.0.1:8000/metrics) echo 'vllm:generation_tokens_total 100' ;;
  http://127.0.0.1:8888/v1/models) echo '{"data":[{"id":"acme/Model-B","max_model_len":65536}]}' ;;
  http://127.0.0.1:8888/metrics) echo 'vllm:generation_tokens_total 200' ;;
  *) exit 22 ;;
esac
"""
    CURL_IDLE = "#!/usr/bin/env bash\nexit 22\n"

    def test_end_to_end_sampler_filters_remotely_merges_dual_stack_and_prevents_leaks(self):
        ss_script = """#!/usr/bin/env bash
cat <<'EOF'
0 0 100.64.0.10:8000 100.64.0.25:51001
0 0 100.64.0.10:8000 100.64.0.25:51002
0 0 [::ffff:100.64.0.10]:8000 [::ffff:100.64.0.25]:51003
ESTAB 0 0 ::ffff:100.64.0.10:8000 ::ffff:100.64.0.25:51004
0 0 [fd7a:115c:a1e0::10]:8000 [fd7a:115c:a1e0::25]:51005
0 0 192.168.1.10:8000 192.168.1.40:52001
0 0 127.0.0.1:8000 127.0.0.1:53001
0 0 [::1]:8000 [::1]:53002
0 0 [::ffff:127.0.0.1]:8000 [::ffff:127.0.0.1]:53003
0 0 100.64.0.10:54000 100.64.0.25:8000
0 0 fd7a:115c:a1e0::10:8888 fd7a:115c:a1e0::30:55001
0 0 100.64.0.10:8888 100.64.0.77:55002
0 0 100.64.0.10:8888 100.64.0.88:55003
EOF
"""
        ts_payload = {
            "BackendState": "Running",
            "Self": {
                "HostName": "spark-1",
                "DNSName": "spark-1.tail99999.ts.net.",
                "OS": "linux",
                "UserID": 1,
                "TailscaleIPs": ["100.64.0.10", "fd7a:115c:a1e0::10"],
            },
            "Peer": {
                "nodekey:secret-alice": {
                    "HostName": "alice-mbp",
                    "DNSName": "alice-mbp.tail99999.ts.net.",
                    "OS": "macOS",
                    "UserID": 10,
                    "TailscaleIPs": ["100.64.0.25", "fd7a:115c:a1e0::25"],
                },
                "nodekey:secret-bob": {
                    "HostName": "<img src=x onerror=alert(1)>\n__END__\n__TIME__\n0",
                    "DNSName": "bob-box.tail99999.ts.net.",
                    "OS": "linux",
                    "UserID": 20,
                    "TailscaleIPs": ["fd7a:115c:a1e0::30"],
                },
                "nodekey:secret-dns-only": {
                    "HostName": "",
                    "DNSName": "dns-only.tail99999.ts.net.",
                    "OS": "windows",
                    "UserID": 10,
                    "TailscaleIPs": ["100.64.0.88"],
                },
                "nodekey:secret-unconnected": {
                    "HostName": "unconnected-secret-device",
                    "DNSName": "unconnected-secret-device.tail99999.ts.net.",
                    "OS": "iOS",
                    "UserID": 30,
                    "TailscaleIPs": ["100.64.0.99"],
                },
            },
            "User": {
                "10": {"DisplayName": "Alice Example", "LoginName": "alice@private.example", "ProfilePicURL": "https://secret"},
                "20": {"DisplayName": "bob@private.example", "LoginName": "bob@private.example"},
                "30": {"DisplayName": "Unconnected Person", "LoginName": "carol@private.example"},
            },
        }
        ts_script = f"#!/usr/bin/env bash\ncat <<'EOF'\n{json.dumps(ts_payload)}\nEOF\n"

        with tempfile.TemporaryDirectory() as td:
            env = make_mock_env(Path(td), curl_body=self.CURL_TWO_PORTS, ss_script=ss_script, tailscale_script=ts_script)
            raw = run_one_sample(env, [8000, 8888, 9999])

        # Verify remote filtering: sensitive or unconnected tailnet details never leave sample.sh.
        for forbidden in (
            "unconnected-secret-device",
            "100.64.0.99",
            "Unconnected Person",
            "alice@private.example",
            "bob@private.example",
            "carol@private.example",
            "nodekey:secret",
            "tail99999.ts.net",
            "https://secret",
        ):
            self.assertNotIn(forbidden, raw)

        reading, _ = parse_sample(raw, None, 1)
        self.assertEqual([m.port for m in reading.llms], [8000, 8888])
        self.assertIsNotNone(reading.clients)
        assert reading.clients is not None
        self.assertEqual(reading.clients.status, "ok")
        self.assertEqual(reading.clients.tailscale, "ok")
        self.assertEqual(reading.clients.ports[8000], (
            Client(("100.64.0.25", "fd7a:115c:a1e0::25"), 5, "alice-mbp", "macOS", "Alice Example", True),
            Client(("192.168.1.40",), 1, None, None, None, False),
        ))
        self.assertEqual(reading.clients.ports[8888], (
            Client(("100.64.0.77",), 1, None, None, None, True),
            Client(("fd7a:115c:a1e0::30",), 1, "<img src=x onerror=alert(1)> __END__ __TIME__ 0", "linux", None, True),
            Client(("100.64.0.88",), 1, "dns-only", "windows", "Alice Example", True),
        ))

    def test_idle_spark_skips_ss_and_tailscale_completely(self):
        with tempfile.TemporaryDirectory() as td:
            marker = Path(td) / "called"
            mark_script = f"#!/usr/bin/env bash\necho called >> '{marker}'\nexit 0\n"
            env = make_mock_env(Path(td), curl_body=self.CURL_IDLE, ss_script=mark_script, tailscale_script=mark_script)
            raw = run_one_sample(env, [8000, 8888])
            self.assertFalse(marker.exists(), "idle Spark must not run ss or tailscale")
        reading, _ = parse_sample(raw, None, 1)
        self.assertEqual(reading.llms, ())
        self.assertIsNone(reading.clients)

    def test_serving_spark_with_no_remote_peers_skips_tailscale(self):
        with tempfile.TemporaryDirectory() as td:
            marker = Path(td) / "ts_called"
            ss_script = "#!/usr/bin/env bash\necho '0 0 127.0.0.1:8000 127.0.0.1:44444'\n"
            ts_script = f"#!/usr/bin/env bash\necho called >> '{marker}'\nexit 0\n"
            env = make_mock_env(Path(td), curl_body=self.CURL_TWO_PORTS, ss_script=ss_script, tailscale_script=ts_script)
            raw = run_one_sample(env, [8000])
            self.assertFalse(marker.exists(), "tailscale must not run when no Tailscale peers are connected")
        reading, _ = parse_sample(raw, None, 1)
        self.assertEqual(reading.clients, Clients("ok", "skipped", {8000: ()}))

    def test_missing_ss_marks_unavailable_and_keeps_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            env = make_mock_env(Path(td), curl_body=self.CURL_TWO_PORTS, ss_script=None, tailscale_script=None)
            raw = run_one_sample(env, [8000])
        reading, _ = parse_sample(raw, None, 1)
        self.assertEqual(len(reading.llms), 1)
        self.assertEqual(reading.clients, Clients("unavailable", None, {}))

    def test_ss_denied_and_timeout_mark_unavailable(self):
        for label, ss_script in (
            ("denied", "#!/usr/bin/env bash\necho 'permission denied' >&2\nexit 1\n"),
            ("timeout", "#!/usr/bin/env bash\nsleep 3\n"),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                ts_marker = Path(td) / "ts_called"
                ts_script = f"#!/usr/bin/env bash\necho called >> '{ts_marker}'\n"
                env = make_mock_env(Path(td), curl_body=self.CURL_TWO_PORTS, ss_script=ss_script, tailscale_script=ts_script)
                raw = run_one_sample(env, [8000])
                self.assertFalse(ts_marker.exists())
                reading, _ = parse_sample(raw, None, 1)
                self.assertEqual(len(reading.llms), 1)
                self.assertEqual(reading.clients, Clients("unavailable", None, {}))

    def test_tailscale_failures_fall_back_to_ip(self):
        ss_script = "#!/usr/bin/env bash\necho '0 0 100.64.0.10:8000 100.64.0.25:51001'\n"
        cases = (
            ("missing", None),
            ("denied", "#!/usr/bin/env bash\nexit 1\n"),
            ("malformed", "#!/usr/bin/env bash\necho '{not-json'\n"),
            ("stopped", "#!/usr/bin/env bash\necho '{\"BackendState\":\"Stopped\",\"Peer\":null}'\n"),
            ("timeout", "#!/usr/bin/env bash\nsleep 3\n"),
        )
        for label, ts_script in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                env = make_mock_env(Path(td), curl_body=self.CURL_TWO_PORTS, ss_script=ss_script, tailscale_script=ts_script)
                raw = run_one_sample(env, [8000])
            reading, _ = parse_sample(raw, None, 1)
            self.assertEqual(reading.clients, Clients(
                status="ok",
                tailscale="unavailable",
                ports={8000: (Client(("100.64.0.25",), 1, None, None, None, True),)},
            ))

    def test_missing_python3_marks_unavailable_and_keeps_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            env = make_mock_env(Path(td), curl_body=self.CURL_TWO_PORTS, include_python3=False)
            raw = run_one_sample(env, [8000])
        reading, _ = parse_sample(raw, None, 1)
        self.assertEqual(len(reading.llms), 1)
        self.assertEqual(reading.clients, Clients("unavailable", None, {}))

    def test_unrecognizable_non_empty_ss_output_is_unavailable_not_zero(self):
        for label, body in (
            ("error_text", "Error: netlink failure on stdout\n"),
            ("header_only", "Recv-Q Send-Q Local Address:Port Peer Address:Port\n"),
            ("garbage", "not a socket line at all\n"),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                ts_marker = Path(td) / "ts_called"
                ss_script = f"#!/usr/bin/env bash\nprintf '%s' {json.dumps(body)}\nexit 0\n"
                ts_script = f"#!/usr/bin/env bash\necho called >> '{ts_marker}'\n"
                env = make_mock_env(Path(td), curl_body=self.CURL_TWO_PORTS, ss_script=ss_script, tailscale_script=ts_script)
                raw = run_one_sample(env, [8000])
                self.assertFalse(ts_marker.exists())
                reading, _ = parse_sample(raw, None, 1)
                self.assertEqual(len(reading.llms), 1)
                self.assertEqual(reading.clients, Clients("unavailable", None, {}))

    def test_sampler_suppresses_email_and_fqdn_hostnames_and_login_matching_owners(self):
        long_email_host = "x" * 85 + "@secret-host.example"
        long_email_owner = "y" * 85 + "@secret-owner.example"
        ss_script = """#!/usr/bin/env bash
cat <<'EOF'
0 0 100.64.0.10:8000 100.64.0.21:51001
0 0 100.64.0.10:8000 100.64.0.22:51002
0 0 100.64.0.10:8000 100.64.0.23:51003
0 0 100.64.0.10:8000 100.64.0.24:51004
EOF
"""
        ts_payload = {
            "BackendState": "Running",
            "Peer": {
                "nodekey:1": {
                    "HostName": "alice@corp.example",
                    "DNSName": "alice-corp-example.tail88888.ts.net.",
                    "OS": "macOS",
                    "UserID": 1,
                    "TailscaleIPs": ["100.64.0.21"],
                },
                "nodekey:2": {
                    "HostName": long_email_host,
                    "DNSName": "long-fallback.tail88888.ts.net.",
                    "OS": "linux",
                    "UserID": 2,
                    "TailscaleIPs": ["100.64.0.22"],
                },
                "nodekey:3": {
                    "HostName": "workstation\u202e\u200b.tail88888.ts.net.",
                    "DNSName": "workstation.tail88888.ts.net.",
                    "OS": "linux",
                    "UserID": 3,
                    "TailscaleIPs": ["100.64.0.23"],
                },
                "nodekey:4": {
                    "HostName": "dev-box",
                    "DNSName": "dev-box.tail88888.ts.net.",
                    "OS": "windows",
                    "UserID": 4,
                    "TailscaleIPs": ["100.64.0.24"],
                },
            },
            "User": {
                "1": {"DisplayName": "AliceHandle", "LoginName": "alicehandle"},
                "2": {"DisplayName": long_email_owner, "LoginName": "user2"},
                "3": {"DisplayName": "Real\u200b Name", "LoginName": "real@corp.example"},
                "4": {"DisplayName": "Tagged Devices", "LoginName": "tagged devices"},
            },
        }
        ts_script = f"#!/usr/bin/env bash\ncat <<'EOF'\n{json.dumps(ts_payload)}\nEOF\n"
        with tempfile.TemporaryDirectory() as td:
            env = make_mock_env(Path(td), curl_body=self.CURL_TWO_PORTS, ss_script=ss_script, tailscale_script=ts_script)
            raw = run_one_sample(env, [8000])

        for forbidden in (
            "alice@corp.example",
            "alice-corp-example",
            "long-fallback",
            "x" * 20,
            "y" * 20,
            "tail88888.ts.net",
            "AliceHandle",
            "alicehandle",
            "real@corp.example",
            "Tagged Devices",
            "\u202e",
            "\u200b",
        ):
            self.assertNotIn(forbidden, raw)

        reading, _ = parse_sample(raw, None, 1)
        assert reading.clients is not None
        by_ip = {c.ips[0]: c for c in reading.clients.ports[8000]}
        self.assertEqual(by_ip["100.64.0.21"], Client(("100.64.0.21",), 1, None, "macOS", None, True))
        self.assertEqual(by_ip["100.64.0.22"], Client(("100.64.0.22",), 1, None, "linux", None, True))
        self.assertEqual(by_ip["100.64.0.23"], Client(("100.64.0.23",), 1, "workstation", "linux", "Real Name", True))
        self.assertEqual(by_ip["100.64.0.24"], Client(("100.64.0.24",), 1, "dev-box", "windows", None, True))

    def test_sampler_flags_65_peers_and_9_ip_truncation(self):
        ss_lines = [f"0 0 100.64.0.10:8000 100.64.1.{i}:51001" for i in range(1, 66)]
        # Add 9 distinct IPs belonging to one multi-IP Tailscale peer (peer #1).
        multi_ips = [f"100.64.2.{i}" for i in range(1, 10)]
        ss_lines.extend(f"0 0 100.64.0.10:8000 {ip}:52001" for ip in multi_ips)
        ss_script = "#!/usr/bin/env bash\ncat <<'EOF'\n" + "\n".join(ss_lines) + "\nEOF\n"
        ts_payload = {
            "BackendState": "Running",
            "Peer": {
                "nodekey:multi": {
                    "HostName": "multi-ip-box",
                    "OS": "linux",
                    "TailscaleIPs": multi_ips,
                },
            },
        }
        ts_script = f"#!/usr/bin/env bash\ncat <<'EOF'\n{json.dumps(ts_payload)}\nEOF\n"
        with tempfile.TemporaryDirectory() as td:
            env = make_mock_env(Path(td), curl_body=self.CURL_TWO_PORTS, ss_script=ss_script, tailscale_script=ts_script)
            raw = run_one_sample(env, [8000])

        reading, _ = parse_sample(raw, None, 1)
        assert reading.clients is not None
        self.assertEqual(reading.clients.truncated_ports, (8000,))
        self.assertEqual(len(reading.clients.ports[8000]), 64)
        top = reading.clients.ports[8000][0]
        self.assertEqual(top.device, "multi-ip-box")
        self.assertEqual(top.connections, 9)
        self.assertEqual(len(top.ips), 8)
        self.assertTrue(top.ips_truncated)

    def test_invalid_or_empty_models_never_invoke_ss_or_tailscale_or_emit_clients(self):
        cases = (
            ("empty_data", '{"data":[]}', None, None, True),
            ("missing_id", '{"data":[{}]}', None, None, True),
            ("empty_id", '{"data":[{"id":"   "}]}', None, None, False),
            ("html_200", "<html><body>not a model server</body></html>", None, None, True),
            ("broken_llamacpp_slots", '{"data":[{"id":"ignored"}]}', "[1]", None, True),
        )
        for label, models_body, slots_body, props_body, expect_no_llm in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                ss_marker = td_path / "ss.called"
                ts_marker = td_path / "ts.called"
                slots_case = f"  http://127.0.0.1:8000/slots) printf '%s\\n' {json.dumps(slots_body)} ;;\n" if slots_body else ""
                props_case = f"  http://127.0.0.1:8000/props) printf '%s\\n' {json.dumps(props_body)} ;;\n" if props_body else ""
                curl_script = (
                    "#!/usr/bin/env bash\n"
                    'url="${@: -1}"\n'
                    'case "$url" in\n'
                    f"  http://127.0.0.1:8000/v1/models) printf '%s\\n' {json.dumps(models_body)} ;;\n"
                    + slots_case
                    + props_case
                    + "  *) exit 22 ;;\n"
                    "esac\n"
                )
                ss_script = f"#!/usr/bin/env bash\necho called >> '{ss_marker}'\necho '0 0 100.64.0.10:8000 100.64.0.25:51001'\n"
                ts_script = f"#!/usr/bin/env bash\necho called >> '{ts_marker}'\necho '{{\"BackendState\":\"Running\"}}'\n"
                env = make_mock_env(td_path, curl_body=curl_script, ss_script=ss_script, tailscale_script=ts_script)
                raw = run_one_sample(env, [8000])
                self.assertFalse(ss_marker.exists(), f"{label}: ss must not run")
                self.assertFalse(ts_marker.exists(), f"{label}: tailscale must not run")
                self.assertNotIn("__CLIENTS__", raw)
                self.assertNotIn("100.64.0.25", raw)
                reading, _ = parse_sample(raw, None, 1)
                if expect_no_llm:
                    self.assertEqual(reading.llms, ())
                self.assertIsNone(reading.clients)

    def test_mixed_ports_only_inspect_validated_model_ports(self):
        curl_script = """#!/usr/bin/env bash
url="${@: -1}"
case "$url" in
  http://127.0.0.1:8000/v1/models) echo '{"data":[{"id":"acme/Model-A","max_model_len":32768}]}' ;;
  http://127.0.0.1:8000/metrics) echo 'vllm:generation_tokens_total 100' ;;
  http://127.0.0.1:8888/v1/models) echo '{"data":[]}' ;;
  http://127.0.0.1:8889/v1/models) echo '<html>unrelated service</html>' ;;
  *) exit 22 ;;
esac
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ss_args_log = td_path / "ss.args"
            ss_script = (
                "#!/usr/bin/env bash\n"
                f"printf '%s\\n' \"$*\" >> '{ss_args_log}'\n"
                "echo '0 0 100.64.0.10:8000 100.64.0.25:51001'\n"
                "echo '0 0 100.64.0.10:8888 100.64.0.88:52001'\n"
                "echo '0 0 100.64.0.10:8889 100.64.0.89:53001'\n"
            )
            ts_payload = {
                "BackendState": "Running",
                "Peer": {
                    "k1": {"HostName": "valid-peer", "OS": "macOS", "TailscaleIPs": ["100.64.0.25"]},
                    "k2": {"HostName": "invalid-port-peer", "OS": "linux", "TailscaleIPs": ["100.64.0.88"]},
                },
            }
            ts_script = f"#!/usr/bin/env bash\ncat <<'EOF'\n{json.dumps(ts_payload)}\nEOF\n"
            env = make_mock_env(td_path, curl_body=curl_script, ss_script=ss_script, tailscale_script=ts_script)
            raw = run_one_sample(env, [8000, 8888, 8889])
            ss_args = ss_args_log.read_text()

        self.assertIn(":8000", ss_args)
        self.assertNotIn(":8888", ss_args)
        self.assertNotIn(":8889", ss_args)
        self.assertNotIn("100.64.0.88", raw)
        self.assertNotIn("100.64.0.89", raw)
        self.assertNotIn("invalid-port-peer", raw)
        reading, _ = parse_sample(raw, None, 1)
        self.assertEqual([m.port for m in reading.llms], [8000])
        self.assertEqual(reading.clients, Clients(
            status="ok",
            tailscale="ok",
            ports={8000: (Client(("100.64.0.25",), 1, "valid-peer", "macOS", None, True),)},
        ))

    def test_llamacpp_props_alias_validates_port_when_v1_models_is_empty(self):
        curl_script = """#!/usr/bin/env bash
url="${@: -1}"
case "$url" in
  http://127.0.0.1:8080/v1/models) echo '{"data":[]}' ;;
  http://127.0.0.1:8080/metrics) echo 'llamacpp:tokens_predicted_total 123.00' ;;
  http://127.0.0.1:8080/slots) echo '[{"id":0,"is_processing":false,"n_decoded":0,"n_prompt_tokens_processed":0}]' ;;
  http://127.0.0.1:8080/props) echo '{"model_alias":"gemma-3-27b","default_generation_settings":{"n_ctx":32768}}' ;;
  *) exit 22 ;;
esac
"""
        ss_script = "#!/usr/bin/env bash\necho '0 0 100.64.0.10:8080 100.64.0.25:51001'\n"
        ts_script = "#!/usr/bin/env bash\necho '{\"BackendState\":\"Running\",\"Peer\":{\"k\":{\"HostName\":\"llama-client\",\"OS\":\"linux\",\"TailscaleIPs\":[\"100.64.0.25\"]}}}'\n"
        with tempfile.TemporaryDirectory() as td:
            env = make_mock_env(Path(td), curl_body=curl_script, ss_script=ss_script, tailscale_script=ts_script)
            raw = run_one_sample(env, [8080])
        reading, _ = parse_sample(raw, None, 1)
        self.assertEqual([(m.port, m.backend, m.model) for m in reading.llms], [(8080, "llama.cpp", "gemma-3-27b")])
        self.assertEqual(reading.generation, {(8080, ""): 123})
        self.assertEqual(reading.clients, Clients(
            status="ok",
            tailscale="ok",
            ports={8080: (Client(("100.64.0.25",), 1, "llama-client", "linux", None, True),)},
        ))


class CollectorDeadlineTests(unittest.TestCase):
    @staticmethod
    def _make_fake_proc(w_in: int, r_out: int, r_err: int, returncode: int = 0):
        class FakeProc:
            def __init__(self):
                self.stdin = os.fdopen(w_in, "wb", buffering=0)
                self.stdout = os.fdopen(r_out, "rb", buffering=0)
                self.stderr = os.fdopen(r_err, "rb", buffering=0)
                self.returncode = returncode
                self._alive = True

            def poll(self):
                return None if self._alive else self.returncode

            def kill(self):
                self._alive = False

            def wait(self, timeout=None):
                self._alive = False
                return self.returncode

        return FakeProc()

    @staticmethod
    def _fill_pipe(write_fd: int) -> None:
        """Fill a pipe until nonblocking writes raise BlockingIOError."""
        os.set_blocking(write_fd, False)
        block = b"x" * 4096
        while True:
            try:
                os.write(write_fd, block)
            except BlockingIOError:
                break

    def _run_delayed_session(
        self,
        llm_ports: tuple[int, ...],
        delay_s: float,
        *,
        interval: float = 1.0,
        sample_ports: tuple[int, ...] = (8000,),
        gen_delta: int = 500,
    ) -> tuple[bool, str, int, server.Link]:
        """Drive Collector.session() with a deterministic fake clock and real OS pipes."""
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        r_err, w_err = os.pipe()
        sample1 = (with_vllm(100.0, sample_ports, base=IDLE[0], gen_tokens=1000, prefill=(1000, 1.0, 1)) + "__END__\n").encode()
        sample2 = (
            with_vllm(100.0 + delay_s, sample_ports, base=IDLE[1], gen_tokens=1000 + gen_delta, prefill=(5000, 1.5, 2))
            + "__END__\n"
        ).encode()
        os.write(w_out, sample1)

        os.set_blocking(r_in, False)
        proc = self._make_fake_proc(w_in, r_out, r_err)
        collector = Collector(SparkConfig("spark-1", "local", llm_ports, None), interval=interval)
        clock = [0.0]
        sent_second = [False]
        parsed_count = [0]
        received_stdin = bytearray()
        stdin_eof = [False]
        orig_parse = server.parse_sample
        orig_selector = server.selectors.DefaultSelector

        def drain_stdin():
            if stdin_eof[0]:
                return
            while True:
                try:
                    chunk = os.read(r_in, 65536)
                except BlockingIOError:
                    break
                if not chunk:
                    stdin_eof[0] = True
                    break
                received_stdin.extend(chunk)

        class FakeSelector:
            def __init__(self):
                self._real = orig_selector()

            def register(self, fileobj, events):
                return self._real.register(fileobj, events)

            def unregister(self, fileobj):
                return self._real.unregister(fileobj)

            def close(self):
                return self._real.close()

            def select(self, timeout=None):
                drain_stdin()
                ready = self._real.select(timeout=0)
                if ready:
                    return ready
                clock[0] += max(0.01, timeout or 0.0)
                if not sent_second[0] and clock[0] >= delay_s:
                    sent_second[0] = True
                    os.write(w_out, sample2)
                    return self._real.select(timeout=0)
                return []

        def spy_parse(text, prev, parse_interval, *args, **kwargs):
            res = orig_parse(text, prev, parse_interval, *args, **kwargs)
            parsed_count[0] += 1
            if parsed_count[0] >= 2:
                collector.stopping.set()
            return res

        try:
            with (
                mock.patch.object(server.subprocess, "Popen", return_value=proc),
                mock.patch.object(server.selectors, "DefaultSelector", FakeSelector),
                mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]),
                mock.patch.object(server, "parse_sample", side_effect=spy_parse),
            ):
                got, err = collector.session()
            drain_stdin()
        finally:
            os.close(r_in)
            os.close(w_out)
            os.close(w_err)
        self.assertEqual(bytes(received_stdin), server.SCRIPT)
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)
        self.assertIsNone(collector.proc)
        return got, err, parsed_count[0], collector.link

    def test_collector_reserves_helper_budget_when_llm_ports_configured(self):
        # 12.5 s delayed sample (slow hardware + 1 s sleep + client helper timeout) survives with llm_ports
        # and still computes CPU and LLM rates within the aligned bounded gap.
        got, err, count, link = self._run_delayed_session((8000,), delay_s=12.5)
        self.assertEqual((got, err, count), (True, "", 2))
        self.assertIsInstance(link, Online)
        assert isinstance(link, Online)
        self.assertEqual(link.reading.hw.cpu.util_pct, 3.1)
        self.assertEqual(link.reading.llms[0].decode_tps, 40.0)
        self.assertEqual(link.reading.llms[0].prefill_tps, 8000.0)

        # Without llm_ports, the original 11 s patience still applies.
        got_no_llm, err_no_llm, count_no_llm, _ = self._run_delayed_session((), delay_s=12.5)
        self.assertEqual((got_no_llm, err_no_llm, count_no_llm), (True, "no sample for 11 s", 1))

        # A truly stalled Spark with llm_ports still times out past the reserved deadline (16 s).
        got_stall, err_stall, count_stall, _ = self._run_delayed_session((8000,), delay_s=17.5)
        self.assertEqual((got_stall, err_stall, count_stall), (True, "no sample for 16 s", 1))

    def test_slow_client_lookup_preserves_rates_and_stale_and_no_port_guards(self):
        # Configured ports with interval=2.0: 14.0 s gap (< 15.0 s aligned limit) computes CPU & token rates.
        got, err, count, link = self._run_delayed_session((8000,), delay_s=14.0, interval=2.0, gen_delta=700)
        self.assertEqual((got, err, count), (True, "", 2))
        assert isinstance(link, Online)
        self.assertEqual(link.reading.hw.cpu.util_pct, 3.1)
        self.assertEqual(link.reading.llms[0].decode_tps, 50.0)
        self.assertEqual(link.reading.llms[0].prefill_tps, 8000.0)

        # Stale guard with configured ports: 15.5 s arrives before the 16 s collector deadline,
        # but exceeds the bounded 15.0 s allowed rate gap -> CPU and decode rates stay null.
        got_stale, err_stale, count_stale, link_stale = self._run_delayed_session((8000,), delay_s=15.5, interval=1.0)
        self.assertEqual((got_stale, err_stale, count_stale), (True, "", 2))
        assert isinstance(link_stale, Online)
        self.assertIsNone(link_stale.reading.hw.cpu.util_pct)
        self.assertIsNone(link_stale.reading.llms[0].decode_tps)

        # No-port guard: without llm_ports, a 10.5 s gap arrives before the 11 s collector deadline,
        # but still exceeds the unextended 10.0 s rate gap -> CPU rate stays null.
        got_noport, err_noport, count_noport, link_noport = self._run_delayed_session(
            (), delay_s=10.5, interval=1.0, sample_ports=(),
        )
        self.assertEqual((got_noport, err_noport, count_noport), (True, "", 2))
        assert isinstance(link_noport, Online)
        self.assertIsNone(link_noport.reading.hw.cpu.util_pct)

        # Direct parse_sample checks: default guard stays 10 s; extra_dt extends bounded gap and ignores bad values.
        s1 = with_vllm(100.0, (8000,), base=IDLE[0], gen_tokens=1000)
        s2_12_5 = with_vllm(112.5, (8000,), base=IDLE[1], gen_tokens=1500)
        s2_15_0 = with_vllm(115.0, (8000,), base=IDLE[1], gen_tokens=1500)
        _, mem = parse_sample(s1, None, 2.0)
        r_default, _ = parse_sample(s2_12_5, mem, 2.0)
        self.assertIsNone(r_default.hw.cpu.util_pct)
        self.assertIsNone(r_default.llms[0].decode_tps)
        r_aligned, _ = parse_sample(s2_12_5, mem, 2.0, extra_dt=server.CLIENT_HELPER_PATIENCE_S)
        self.assertEqual(r_aligned.hw.cpu.util_pct, 3.1)
        self.assertEqual(r_aligned.llms[0].decode_tps, 40.0)
        r_at_bound, _ = parse_sample(s2_15_0, mem, 2.0, extra_dt=server.CLIENT_HELPER_PATIENCE_S)
        self.assertIsNone(r_at_bound.hw.cpu.util_pct)
        self.assertIsNone(r_at_bound.llms[0].decode_tps)
        for bad_extra in (-5.0, float("nan"), float("inf")):
            r_bad, _ = parse_sample(s2_12_5, mem, 2.0, extra_dt=bad_extra)
            self.assertIsNone(r_bad.hw.cpu.util_pct)
            self.assertIsNone(r_bad.llms[0].decode_tps)

    def test_script_delivery_handles_partial_writes_drains_stderr_and_closes_stdin_eof(self):
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        r_err, w_err = os.pipe()
        os.set_blocking(r_in, False)
        stderr_payload = b"Warning: Permanently added 'spark-1' to the list of known hosts.\n" * 4
        os.write(w_err, stderr_payload)

        sample1 = (with_vllm(100.0, (8000,), base=IDLE[0]) + "__END__\n").encode()
        proc = self._make_fake_proc(w_in, r_out, r_err)
        collector = Collector(SparkConfig("spark-1", "spark-1.example", (8000,), None), interval=1.0)
        clock = [0.0]
        received_stdin = bytearray()
        drained_stderr = bytearray()
        stdin_eof = [False]
        stdin_writes = [0]
        orig_write = os.write
        orig_read = os.read
        orig_parse = server.parse_sample
        orig_selector = server.selectors.DefaultSelector

        def partial_write(fd, data):
            if fd == w_in:
                stdin_writes[0] += 1
                data = data[:2048]
            return orig_write(fd, data)

        def spying_read(fd, n):
            chunk = orig_read(fd, n)
            if fd == r_err and chunk:
                drained_stderr.extend(chunk)
            return chunk

        class FakeSelector:
            def __init__(self):
                self._real = orig_selector()

            def register(self, fileobj, events):
                return self._real.register(fileobj, events)

            def unregister(self, fileobj):
                return self._real.unregister(fileobj)

            def close(self):
                return self._real.close()

            def select(self, timeout=None):
                while True:
                    if not stdin_eof[0]:
                        readable, _, _ = select.select([r_in], [], [], 0)
                        if readable:
                            chunk = orig_read(r_in, 2048)
                            if chunk:
                                received_stdin.extend(chunk)
                            else:
                                stdin_eof[0] = True
                                orig_write(w_out, sample1)
                    ready = self._real.select(timeout=0)
                    if ready:
                        return ready
                    if not stdin_eof[0] and select.select([r_in], [], [], 0)[0]:
                        continue
                    clock[0] += max(0.01, timeout or 0.0)
                    return []

        def spy_parse(text, prev, parse_interval, *args, **kwargs):
            res = orig_parse(text, prev, parse_interval, *args, **kwargs)
            collector.stopping.set()
            return res

        try:
            with (
                mock.patch.object(server.subprocess, "Popen", return_value=proc),
                mock.patch.object(server.selectors, "DefaultSelector", FakeSelector),
                mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]),
                mock.patch.object(server.os, "write", side_effect=partial_write),
                mock.patch.object(server.os, "read", side_effect=spying_read),
                mock.patch.object(server, "parse_sample", side_effect=spy_parse),
            ):
                got, err = collector.session()
        finally:
            os.close(r_in)
            os.close(w_out)
            os.close(w_err)

        self.assertEqual((got, err), (True, ""))
        self.assertTrue(stdin_eof[0], "remote reader must observe EOF after full SCRIPT delivery")
        self.assertEqual(bytes(received_stdin), server.SCRIPT)
        self.assertEqual(bytes(drained_stderr), stderr_payload)
        self.assertGreater(stdin_writes[0], 1, "SCRIPT delivery must span multiple partial writes")
        self.assertIsInstance(collector.link, Online)
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)
        self.assertIsNone(collector.proc)

    def test_stalled_stdin_times_out_under_deadline_drains_stderr_and_cleans_up(self):
        for llm_ports, expected_error in (((8000,), "no sample for 16 s"), ((), "no sample for 11 s")):
            with self.subTest(llm_ports=llm_ports):
                r_in, w_in = os.pipe()
                r_out, w_out = os.pipe()
                r_err, w_err = os.pipe()
                self._fill_pipe(w_in)
                proc = self._make_fake_proc(w_in, r_out, r_err)
                collector = Collector(SparkConfig("spark-1", "spark-1.example", llm_ports, None), interval=1.0)
                clock = [0.0]
                stderr_ticks = [0]
                drained_stderr = bytearray()
                orig_read = os.read
                orig_selector = server.selectors.DefaultSelector

                def spying_read(fd, n):
                    chunk = orig_read(fd, n)
                    if fd == r_err and chunk:
                        drained_stderr.extend(chunk)
                    return chunk

                class FakeSelector:
                    def __init__(self):
                        self._real = orig_selector()

                    def register(self, fileobj, events):
                        return self._real.register(fileobj, events)

                    def unregister(self, fileobj):
                        return self._real.unregister(fileobj)

                    def close(self):
                        return self._real.close()

                    def select(self, timeout=None):
                        ready = self._real.select(timeout=0)
                        if ready:
                            return ready
                        clock[0] += max(0.01, timeout or 0.0)
                        if stderr_ticks[0] < 3:
                            stderr_ticks[0] += 1
                            os.write(w_err, b"Warning: handshake pending\n")
                            return self._real.select(timeout=0)
                        return []

                try:
                    with (
                        mock.patch.object(server.subprocess, "Popen", return_value=proc),
                        mock.patch.object(server.selectors, "DefaultSelector", FakeSelector),
                        mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]),
                        mock.patch.object(server.os, "read", side_effect=spying_read),
                    ):
                        got, err = collector.session()
                finally:
                    os.close(r_in)
                    os.close(w_out)
                    os.close(w_err)

                self.assertEqual((got, err), (False, expected_error))
                self.assertEqual(bytes(drained_stderr), b"Warning: handshake pending\n" * 3)
                self.assertFalse(proc._alive)
                self.assertTrue(proc.stdin.closed)
                self.assertTrue(proc.stdout.closed)
                self.assertTrue(proc.stderr.closed)
                self.assertIsNone(collector.proc)

    def test_stalled_stdin_is_stoppable_and_cleans_up(self):
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        r_err, w_err = os.pipe()
        self._fill_pipe(w_in)
        proc = self._make_fake_proc(w_in, r_out, r_err)
        collector = Collector(SparkConfig("spark-1", "spark-1.example", (8000,), None), interval=1.0)
        clock = [0.0]
        orig_selector = server.selectors.DefaultSelector

        class FakeSelector:
            def __init__(self):
                self._real = orig_selector()

            def register(self, fileobj, events):
                return self._real.register(fileobj, events)

            def unregister(self, fileobj):
                return self._real.unregister(fileobj)

            def close(self):
                return self._real.close()

            def select(self, timeout=None):
                ready = self._real.select(timeout=0)
                if ready:
                    return ready
                clock[0] += max(0.01, timeout or 0.0)
                if clock[0] >= 2.0:
                    collector.stop()
                return []

        try:
            with (
                mock.patch.object(server.subprocess, "Popen", return_value=proc),
                mock.patch.object(server.selectors, "DefaultSelector", FakeSelector),
                mock.patch.object(server.time, "monotonic", side_effect=lambda: clock[0]),
            ):
                got, err = collector.session()
        finally:
            os.close(r_in)
            os.close(w_out)
            os.close(w_err)

        self.assertEqual((got, err), (False, ""))
        self.assertLess(clock[0], 5.0)
        self.assertFalse(proc._alive)
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)
        self.assertIsNone(collector.proc)

    def test_broken_stdin_pipe_still_drains_stderr_and_reports_ssh_error(self):
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        r_err, w_err = os.pipe()
        os.close(r_in)  # force BrokenPipeError on stdin write
        os.write(w_err, b"spark@host: Permission denied (publickey).\n")
        os.close(w_err)
        os.close(w_out)
        proc = self._make_fake_proc(w_in, r_out, r_err, returncode=255)
        collector = Collector(SparkConfig("spark-1", "spark-1.example", (8000,), None), interval=1.0)

        with mock.patch.object(server.subprocess, "Popen", return_value=proc):
            got, err = collector.session()

        self.assertEqual((got, err), (False, "ssh authentication failed"))
        self.assertFalse(proc._alive)
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)
        self.assertIsNone(collector.proc)


class UiRenderingTests(unittest.TestCase):
    def test_index_html_js_renders_clients_hostile_names_partial_coverage_and_workers_safely(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        html = INDEX_HTML.read_text()
        start = html.index("<script>") + len("<script>")
        end = html.index("</script>", start)
        script = html[start:end]

        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

class Node {
  constructor(tag, text = "") {
    this.tag = tag;
    this.className = "";
    this._text = text;
    this.children = [];
    this.style = {};
    this.attrs = {};
    this.title = "";
    this.type = "";
    this.classList = {
      _set: new Set(),
      add(c) { this._set.add(c); },
      remove(c) { this._set.delete(c); },
      toggle(c, on) { if (on) this._set.add(c); else this._set.delete(c); },
    };
    Object.defineProperty(this, "innerHTML", {
      set() { throw new Error("innerHTML must never be used"); },
      get() { throw new Error("innerHTML must never be read"); },
    });
    Object.defineProperty(this, "outerHTML", {
      set() { throw new Error("outerHTML must never be used"); },
      get() { throw new Error("outerHTML must never be read"); },
    });
  }
  get textContent() {
    if (this.tag === "#text") return this._text;
    return this._text + this.children.map(c => c.textContent).join("");
  }
  set textContent(v) {
    this._text = v == null ? "" : String(v);
    this.children = [];
  }
  get lastChild() { return this.children[this.children.length - 1] || null; }
  append(...kids) {
    for (const k of kids) {
      if (k == null || k === false) continue;
      this.children.push(typeof k === "string" ? new Node("#text", k) : k);
    }
  }
  replaceChildren(...kids) {
    this._text = "";
    this.children = [];
    this.append(...kids);
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(type, handler) { this["on" + type] = handler; }
  contains(node) { return this === node || this.children.some(c => c.contains(node)); }
  getBoundingClientRect() { return { width: 300, left: 0 }; }
  queryAll(pred, out = []) {
    if (pred(this)) out.push(this);
    for (const c of this.children) c.queryAll(pred, out);
    return out;
  }
}

const byId = {};
for (const id of ["sub", "cards", "kpis", "clients-badges", "clients-body", "ranges", "charts", "token-groups", "tokens"]) {
  byId[id] = new Node("div");
}

const tokenRequests = [];
const sandbox = {
  document: {
    body: new Node("body"),
    createElement: tag => new Node(tag),
    createElementNS: (_ns, tag) => new Node(tag),
    createTextNode: t => new Node("#text", String(t)),
    getElementById: id => byId[id],
  },
  window: { addEventListener() {} },
  EventSource: class { constructor() {} },
  fetch: url => new Promise(resolve => {
    if (url.startsWith("/api/tokens")) tokenRequests.push({ url, resolve });
  }),
  setInterval: () => 0,
  setTimeout: () => 0,
  clearTimeout: () => {},
  Date, Math, Number, String, Array, Object, Set, JSON,
};

const code = fs.readFileSync(process.argv[2], "utf8");
vm.runInNewContext(code, sandbox);

const hw = {
  uptime_s: 3600,
  gpu: { name: "NVIDIA GB10", util_pct: 20, temp_c: 50, power_w: 40, clock_mhz: 1500, procs: [] },
  mem: { total_mb: 120000, available_mb: 80000, used_mb: 40000, gpu_mb: 30000, system_mb: 10000 },
  swap: { total_mb: 16000, used_mb: 0 },
  cpu: { util_pct: 5, temp_c: 45, cores: 20, load1: 0.5 },
  disk: { total_b: 1e12, used_b: 2e11, avail_b: 8e11 },
};

// 1) Hostile names + worker anti-double-counting + partial coverage + IP enrichment across Sparks.
const hostileDevice = '<img src=x onerror=alert(1)>';
const hostileOwner = '"><script>alert(2)</script>';
const snap1 = {
  interval: 2,
  sparks: [
    {
      name: "spark-1",
      host: "spark-1.example.ts.net",
      worker_of: null,
      link: "online",
      error: null,
      hw,
      llms: [{ port: 8000, backend: "vllm", model: "acme/Model-A", context: 32768, decode_tps: 40, prefill_tps: 500, running: 1, queued: 0, slots_total: null }],
      clients: {
        status: "ok",
        tailscale: "ok",
        ports: {
          "8000": [
            { ips: ["100.64.0.25", "fd7a:115c:a1e0::25"], connections: 2, device: hostileDevice, os: "macOS", owner: hostileOwner, tailscale: true },
          ],
        },
      },
    },
    {
      // Worker of spark-1: even if it carried llms/clients, must NEVER be double-counted in fleet or render .models.
      name: "spark-2",
      host: "spark-2.example.ts.net",
      worker_of: "spark-1",
      link: "online",
      error: null,
      hw,
      llms: [{ port: 8000, backend: "vllm", model: "acme/Model-A", context: 32768, decode_tps: 40, prefill_tps: 500, running: 1, queued: 0, slots_total: null }],
      clients: {
        status: "ok",
        tailscale: "ok",
        ports: { "8000": [{ ips: ["100.64.0.25"], connections: 9, device: hostileDevice, os: "macOS", owner: hostileOwner, tailscale: true }] },
      },
    },
    {
      // Third spark has Tailscale unavailable (IP fallback) for same peer IP -> fleet merges & enriches!
      name: "spark-3",
      host: "spark-3.example.ts.net",
      worker_of: null,
      link: "online",
      error: null,
      hw,
      llms: [{ port: 8888, backend: "vllm", model: "acme/Model-B", context: 65536, decode_tps: 20, prefill_tps: null, running: 0, queued: 0, slots_total: null }],
      clients: {
        status: "ok",
        tailscale: "unavailable",
        ports: { "8888": [{ ips: ["100.64.0.25"], connections: 1, device: null, os: null, owner: null, tailscale: true }] },
      },
    },
    {
      // Fourth spark serves a model but ss is unavailable -> partial coverage!
      name: "spark-4",
      host: "spark-4.example.ts.net",
      worker_of: null,
      link: "online",
      error: null,
      hw,
      llms: [{ port: 8000, backend: "vllm", model: "acme/Model-C", context: 32768, decode_tps: 0, prefill_tps: null, running: 0, queued: 0, slots_total: null }],
      clients: { status: "unavailable", tailscale: null, ports: {} },
    },
  ],
};

sandbox.render(snap1);

const cards = byId["cards"].children;
assert.strictEqual(cards.length, 4);
// Worker card (spark-2) must not render .models or duplicate clients.
assert.strictEqual(cards[1].queryAll(n => n.className === "models").length, 0);
// Head card (spark-1) renders hostile names as literal textContent.
assert(cards[0].textContent.includes(hostileDevice));
assert(cards[0].textContent.includes(hostileOwner));
assert(cards[0].textContent.includes("Established TCP connections"));
// Spark-3 shows IP fallback warning.
assert(cards[2].textContent.includes("Tailscale metadata unavailable"));
// Spark-4 shows Unavailable, not None.
assert(cards[3].textContent.includes("Unavailable"));
assert(!cards[3].textContent.includes("None"));

// Fleet panel: deduplicated to 1 peer with 2 + 1 = 3 TCP (NOT +9 from worker!), plus partial coverage badge.
const badgesText = byId["clients-badges"].textContent;
assert(badgesText.includes("1 peer · 3 TCP"), `unexpected badges: ${badgesText}`);
assert(badgesText.includes("Partial · 2/3 serving Sparks"), `unexpected badges: ${badgesText}`);
assert(badgesText.includes("Tailscale metadata unavailable on 1 Spark"), `unexpected badges: ${badgesText}`);
const fleetRows = byId["clients-body"].queryAll(n => n.className === "fleet-client-row");
assert.strictEqual(fleetRows.length, 1);
assert(fleetRows[0].textContent.includes(hostileDevice));
assert(fleetRows[0].textContent.includes("3 TCP"));
assert(fleetRows[0].textContent.includes("spark-1 · acme/Model-A (2)"));
assert(fleetRows[0].textContent.includes("spark-3 · acme/Model-B (1)"));

// 2) All serving Sparks unavailable -> shows Unavailable, never "0 peers".
const snapUnavailable = {
  interval: 2,
  sparks: [snap1.sparks[3]],
};
sandbox.render(snapUnavailable);
assert(byId["clients-badges"].textContent.includes("Unavailable"));
assert(!byId["clients-badges"].textContent.includes("0 peers"));
assert(byId["clients-body"].textContent.includes("unavailable on all serving Sparks"));

// 3) Empty (0 established TCP connections) -> no stale clients remain from snap1.
const snapEmpty = {
  interval: 2,
  sparks: [{
    ...snap1.sparks[0],
    clients: { status: "ok", tailscale: "skipped", ports: { "8000": [] }, truncated_ports: [] },
  }],
};
sandbox.render(snapEmpty);
assert(byId["clients-badges"].textContent.includes("0 peers · 0 TCP"));
assert(byId["clients-body"].textContent.includes("No established TCP connections"));
assert(!byId["clients-body"].textContent.includes(hostileDevice));
assert(byId["cards"].children[0].textContent.includes("None"));

// 4) Capped port (>64 peers) and IP-truncated peer (>8 IPs) -> lower-bound labels on model and fleet panels.
const cappedPeers = Array.from({ length: 64 }, (_, idx) => ({
  ips: idx === 0 ? ["100.64.2.1", "100.64.2.2"] : [`100.64.1.${idx + 1}`],
  connections: idx === 0 ? 9 : 1,
  device: idx === 0 ? "multi-ip-box" : null,
  os: idx === 0 ? "linux" : null,
  owner: null,
  tailscale: true,
  ips_truncated: idx === 0,
}));
const snapCapped = {
  interval: 2,
  sparks: [{
    ...snap1.sparks[0],
    clients: {
      status: "ok",
      tailscale: "ok",
      ports: { "8000": cappedPeers },
      truncated_ports: ["8000"],
    },
  }],
};
sandbox.render(snapCapped);
const cappedCardText = byId["cards"].children[0].textContent;
assert(cappedCardText.includes("64+ peers · 72+ TCP"), `unexpected model cap text: ${cappedCardText}`);
assert(cappedCardText.includes("Showing top 64 peers — peer and TCP counts are lower bounds"));
assert(cappedCardText.includes("(+more)"));
const cappedBadges = byId["clients-badges"].textContent;
assert(cappedBadges.includes("64+ peers · 72+ TCP"), `unexpected fleet cap badges: ${cappedBadges}`);
assert(cappedBadges.includes("Capped · lower bound (1 port >64 peers)"), `unexpected fleet cap badges: ${cappedBadges}`);
const cappedFleetText = byId["clients-body"].textContent;
assert(cappedFleetText.includes("100.64.2.1, 100.64.2.2 (+more)"));

async function checkTokens() {
  const buttons = byId["token-groups"].children;
  const panel = byId.tokens;
  assert.deepStrictEqual(buttons.map(b => b.textContent), ["Hourly", "Daily", "Weekly", "Monthly"]);
  const summary = {
    daily: { total: 0, previous: 100, change_pct: -100 },
    weekly: { total: 1250, previous: 1000, change_pct: 25 },
    monthly: { total: 1250, previous: 0, change_pct: null },
  };
  for (const group of ["daily", "hourly", "weekly", "monthly"]) {
    const button = buttons.find(b => b.textContent.toLowerCase() === group);
    if (group !== "daily") button.onclick();
    assert.deepStrictEqual(buttons.filter(b => b.attrs["aria-pressed"] === "true"), [button]);
    const request = tokenRequests.shift();
    assert.strictEqual(request.url, `/api/tokens?group=${group}`);
    const count = { daily: 30, hourly: 24, weekly: 12, monthly: 12 }[group];
    const hours = { hourly: 1, daily: 24, weekly: 168 };
    const points = Array.from({ length: count }, (_, i) => ({
      t: group === "monthly" ? Date.UTC(2024, i, 1) / 1000 : Date.UTC(2024, 0, 1, i * hours[group]) / 1000,
      total: i === 1 ? 1250 : i === count - 1 ? 0 : null,
    }));
    request.resolve({ ok: true, json: async () => ({ group, summary, points }) });
    await new Promise(setImmediate);
    assert(panel.textContent.includes("Today0-100.0%"));
    assert(panel.textContent.includes("This week1,250+25.0%"));
    assert(panel.textContent.includes("This month1,250Change –"));
    const [bars] = panel.queryAll(n => n.className === "token-bars");
    const [detail] = panel.queryAll(n => n.className.startsWith("token-detail"));
    assert.strictEqual(bars.children.length, count);
    const [gap, measured] = bars.children;
    assert.strictEqual(gap.children.length, 0);
    gap.onpointerenter();
    assert(detail.textContent.endsWith("UTC · No data"));
    measured.onpointerenter();
    assert(detail.textContent.endsWith("UTC · 1,250 tokens"));
    assert.strictEqual(bars.lastChild.children.length, 1);
    bars.lastChild.onfocus();
    assert(detail.textContent.endsWith("UTC · 0 tokens"));
  }
}
checkTokens().then(() => console.log("UI_RENDER_OK")).catch(error => {
  console.error(error);
  process.exitCode = 1;
});
"""
        with tempfile.TemporaryDirectory() as td:
            script_path = Path(td) / "app.js"
            harness_path = Path(td) / "harness.js"
            script_path.write_text(script)
            harness_path.write_text(harness)
            # First check JS syntax explicitly, then run the DOM harness.
            syntax = subprocess.run([node, "--check", str(script_path)], capture_output=True, text=True)
            self.assertEqual(syntax.returncode, 0, f"JS syntax check failed: {syntax.stderr}")
            run = subprocess.run([node, str(harness_path), str(script_path)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"UI harness failed:\nstdout: {run.stdout}\nstderr: {run.stderr}")
            self.assertIn("UI_RENDER_OK", run.stdout)


if __name__ == "__main__":
    unittest.main()
