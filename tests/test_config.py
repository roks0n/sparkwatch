import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import server
from server import Collector, Config, ConfigError, Offline, SparkConfig, _first_error, load_config

GOOD = """
interval = 2
[[spark]]
name = "a"
host = "spark-1.example"
llm_ports = [8000, 8080]
[[spark]]
name = "b"
host = "local"
worker_of = "a"
"""


def load(text: str) -> Config:
    with tempfile.NamedTemporaryFile("w", suffix=".toml") as f:
        f.write(text)
        f.flush()
        return load_config(Path(f.name))


class LoadConfig(unittest.TestCase):
    def test_valid_config(self):
        self.assertEqual(load(GOOD), Config("127.0.0.1", 5555, 2.0, (
            SparkConfig("a", "spark-1.example", (8000, 8080), None),
            SparkConfig("b", "local", (), "a"),
        )))

    def test_errors_name_the_problem(self):
        cases = {
            GOOD.replace('worker_of = "a"', 'worker_of = "c"'): "spark 'b': worker_of names an unknown spark 'c'",
            GOOD.replace('name = "b"', 'name = "a"'): "duplicate spark name 'a'",
            GOOD.replace("8080]", '"8080"]'): "spark 'a' llm_ports: port must be an integer from 1 to 65535, got '8080'",
            GOOD.replace("8080]", "70000]"): "spark 'a' llm_ports: port must be an integer from 1 to 65535, got 70000",
            GOOD.replace("interval = 2", "interval = 0"): "interval must be a number of seconds from 1 to 30, got 0",
            GOOD.replace('"spark-1.example"', '"-oProxyCommand=x"'): "spark 'a': host must be an ssh host name or 'local', got '-oProxyCommand=x'",
        }
        for text, message in cases.items():
            with self.subTest(message=message), self.assertRaises(ConfigError) as caught:
                load(text)
            self.assertEqual(str(caught.exception), message)


class ErrorCategories(unittest.TestCase):
    def test_known_ssh_failures_map_to_a_short_category(self):
        cases = {
            b"zeus@h: Permission denied (publickey).": "ssh authentication failed",
            b"no such identity: /home/x/.ssh/k: No such file or directory": "ssh authentication failed",
            b"ssh: Could not resolve hostname h: Name or service not known": "host name does not resolve",
            b"ssh: connect to host h port 22: Connection refused": "host unreachable",
            b"Host key verification failed.": "host key not trusted",
        }
        for stderr, expected in cases.items():
            with self.subTest(stderr=stderr):
                self.assertEqual(_first_error(stderr), expected)

    def test_the_category_never_carries_internal_paths(self):
        text = _first_error(b"no such identity: /home/sparkwatch/.config/sparkrun/ssh/k: No such file or directory")
        self.assertNotIn("/home/", text)
        self.assertNotIn("sparkrun", text)

    def test_unknown_and_empty_failures_are_generic(self):
        self.assertEqual(_first_error(b"something odd happened"), "ssh failed")
        self.assertEqual(_first_error(b""), "ssh failed")
        self.assertEqual(_first_error(b"Warning: Permanently added 'h' to the list of known hosts."), "ssh failed")


class CollectorSurvives(unittest.TestCase):
    def test_an_unexpected_error_in_a_session_marks_the_spark_offline_and_the_loop_goes_on(self):
        collector = Collector(SparkConfig("x", "local", (), None), 1)
        calls = []

        def session():
            calls.append(collector.link)
            if len(calls) == 1:
                raise AttributeError("boom")
            collector.stopping.set()
            return False, ""

        collector.session = session
        backoff, server.BACKOFF_S = server.BACKOFF_S, (0,)
        try:
            collector.start()
            collector.join(timeout=5)
        finally:
            server.BACKOFF_S = backoff
        self.assertFalse(collector.is_alive())
        self.assertEqual(calls[1], Offline("internal error"))


if __name__ == "__main__":
    unittest.main()
