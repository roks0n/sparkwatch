"""Sparkwatch: a light dashboard for DGX Spark machines. Run: uv run src/server.py [config.toml]"""

import dataclasses
import hashlib
import json
import math
import os
import re
import select
import selectors
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import tomllib
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from history import FleetSample, History, SparkSample, TokenCounter
from parse import Clients, Reading, parse_sample

HERE = Path(__file__).resolve().parent
SCRIPT = (HERE / "sample.sh").read_bytes()
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]
BACKOFF_S = (2, 5, 15, 30)
CLIENT_HELPER_PATIENCE_S = 5  # reserves sample.sh's 4 s optional client helper timeout + margin
HOST_RE = re.compile(r"^[A-Za-z0-9_.@-]+$")


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class SparkConfig:
    name: str
    host: str  # an ssh destination, or "local" to run the sample script here
    llm_ports: tuple[int, ...]
    worker_of: str | None


@dataclass(frozen=True)
class Config:
    bind: str
    port: int
    interval: float
    sparks: tuple[SparkConfig, ...]


def _port(value, where: str) -> int:
    if type(value) is not int or not 1 <= value <= 65535:
        raise ConfigError(f"{where}: port must be an integer from 1 to 65535, got {value!r}")
    return value


def load_config(path: Path) -> Config:
    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"{path}: {e}") from None
    interval = raw.get("interval", 2)
    if type(interval) not in (int, float) or not 1 <= interval <= 30:
        raise ConfigError(f"interval must be a number of seconds from 1 to 30, got {interval!r}")
    entries = raw.get("spark")
    if not isinstance(entries, list) or not entries:
        raise ConfigError("add at least one [[spark]] table")
    sparks = []
    for i, e in enumerate(entries):
        name, host, ports = e.get("name"), e.get("host"), e.get("llm_ports", [])
        if not isinstance(name, str) or not name:
            raise ConfigError(f"spark #{i + 1}: name must be a non-empty string")
        if not isinstance(host, str) or not HOST_RE.match(host) or host.startswith("-"):
            raise ConfigError(f"spark {name!r}: host must be an ssh host name or 'local', got {host!r}")
        if not isinstance(ports, list):
            raise ConfigError(f"spark {name!r}: llm_ports must be a list of integers")
        worker_of = e.get("worker_of")
        sparks.append(SparkConfig(name, host, tuple(_port(p, f"spark {name!r} llm_ports") for p in ports), worker_of))
    names = [s.name for s in sparks]
    for s in sparks:
        if names.count(s.name) > 1:
            raise ConfigError(f"duplicate spark name {s.name!r}")
        if s.worker_of is not None and (s.worker_of not in names or s.worker_of == s.name):
            raise ConfigError(f"spark {s.name!r}: worker_of names an unknown spark {s.worker_of!r}")
    bind = raw.get("bind", "127.0.0.1")
    if not isinstance(bind, str):
        raise ConfigError("bind must be a string")
    return Config(bind, _port(raw.get("port", 5555), "port"), float(interval), tuple(sparks))


@dataclass(frozen=True)
class Connecting:
    pass


@dataclass(frozen=True)
class Online:
    reading: Reading


@dataclass(frozen=True)
class Offline:
    error: str


Link = Connecting | Online | Offline


class Collector(threading.Thread):
    """Keeps one sample.sh process running for one Spark and publishes its latest Link state."""

    def __init__(self, spark: SparkConfig, interval: float):
        super().__init__(name=f"collector-{spark.name}", daemon=True)
        self.spark, self.interval = spark, interval
        self.link: Link = Connecting()  # only this thread writes it; readers take the whole value
        self.proc: subprocess.Popen | None = None
        self.stopping = threading.Event()

    def command(self) -> list[str]:
        args = ["bash", "-s", "--", f"{self.interval:g}", *map(str, self.spark.llm_ports)]
        if self.spark.host == "local":
            return args
        return ["ssh", *SSH_OPTS, "--", self.spark.host, *args]

    def run(self):
        failures = 0
        while not self.stopping.is_set():
            try:
                got_samples, error = self.session()
            except Exception as e:  # a dead thread would leave the card frozen on its last reading
                print(f"collector {self.spark.name}: {type(e).__name__}: {e}", flush=True)
                got_samples, error = False, "internal error"
            failures = 0 if got_samples else failures + 1
            if self.stopping.is_set():
                break
            self.link = Offline(error)
            self.stopping.wait(BACKOFF_S[min(failures, len(BACKOFF_S) - 1)])

    def session(self) -> tuple[bool, str]:
        """Run one process until it fails. Returns whether any sample arrived, and why it ended."""
        try:
            self.proc = proc = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as e:
            return False, str(e)
        sel = selectors.DefaultSelector()
        out, err, memory, got = b"", b"", None, False
        helper_patience = CLIENT_HELPER_PATIENCE_S if self.spark.llm_ports else 0
        patience = 3 * self.interval + 8 + helper_patience
        deadline = time.monotonic() + patience
        error = ""
        stdin_open = False
        stderr_open = False
        stdin_view = memoryview(SCRIPT)
        stdin_pos = 0

        def close_stdin():
            nonlocal stdin_open
            if not stdin_open:
                return
            stdin_open = False
            try:
                sel.unregister(proc.stdin)
            except (KeyError, ValueError):
                pass
            try:
                proc.stdin.close()
            except OSError:
                pass

        try:
            if proc.stdin is not None:
                os.set_blocking(proc.stdin.fileno(), False)
                if stdin_view:
                    sel.register(proc.stdin, selectors.EVENT_WRITE)
                    stdin_open = True
                else:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
            os.set_blocking(proc.stdout.fileno(), False)
            os.set_blocking(proc.stderr.fileno(), False)
            sel.register(proc.stdout, selectors.EVENT_READ)
            sel.register(proc.stderr, selectors.EVENT_READ)
            stderr_open = True
            while not self.stopping.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    error = f"no sample for {patience:g} s"
                    break
                ready = sel.select(timeout=min(1.0, remaining))
                if self.stopping.is_set():
                    break
                if not ready:
                    if time.monotonic() >= deadline:
                        error = f"no sample for {patience:g} s"
                        break
                    continue
                eof = False
                for key, _ in ready:
                    if key.fileobj is proc.stdin:
                        try:
                            written = os.write(key.fd, stdin_view[stdin_pos:])
                        except BlockingIOError:
                            continue
                        except OSError:
                            close_stdin()
                            continue
                        if written <= 0:
                            close_stdin()
                            continue
                        stdin_pos += written
                        if stdin_pos >= len(stdin_view):
                            close_stdin()
                        continue
                    try:
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if key.fileobj is proc.stderr:
                        if chunk:
                            err = (err + chunk)[-2000:]
                        else:
                            stderr_open = False
                            sel.unregister(proc.stderr)
                    elif not chunk:
                        sel.unregister(proc.stdout)
                        eof = True
                    else:
                        out += chunk
                *samples, out = out.split(b"\n__END__\n")
                for raw in samples:
                    try:
                        reading, memory = parse_sample(
                            raw.decode(errors="replace"),
                            memory,
                            self.interval,
                            extra_dt=helper_patience,
                        )
                        self.link = Online(reading)
                        got = True
                    except ValueError as e:
                        self.link = Offline(str(e))
                    deadline = time.monotonic() + patience
                if eof:
                    if self.stopping.is_set():
                        break
                    close_stdin()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    if stderr_open:
                        while True:
                            try:
                                chunk = os.read(proc.stderr.fileno(), 65536)
                            except (BlockingIOError, OSError):
                                break
                            if not chunk:
                                break
                            err = (err + chunk)[-2000:]
                    error = _first_error(err) or f"connection ended (exit {proc.returncode})"
                    break
        finally:
            sel.close()
            _reap(proc)
            self.proc = None
        return got, error

    def stop(self):
        self.stopping.set()
        proc = self.proc
        if proc and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass


def _reap(proc: subprocess.Popen):
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except OSError:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    for f in (proc.stdout, proc.stderr):
        if f is not None:
            try:
                f.close()
            except OSError:
                pass


def _first_error(err: bytes) -> str:
    lines = [l.strip() for l in err.decode(errors="replace").splitlines() if l.strip() and not l.startswith("Warning:")]
    low = lines[0][:200].lower() if lines else ""
    if low:
        print(f"ssh: {low}", flush=True)
    if "permission denied" in low or "no such identity" in low:
        return "ssh authentication failed"
    if "could not resolve" in low or "name or service not known" in low:
        return "host name does not resolve"
    if "connection refused" in low or "connection timed out" in low or "no route to host" in low:
        return "host unreachable"
    if "host key verification failed" in low:
        return "host key not trusted"
    return "ssh failed"


MAX_EVENTS = 8
CLIENT_TIMEOUT_S = 30  # a client that sends or reads nothing for this long is dropped


def _peer_gone(sock) -> bool:
    """True when the client has closed the connection, so the slot is freed without waiting for a failed write."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
    except (OSError, ValueError):
        return True
    if not readable:
        return False
    try:
        return sock.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True


def _clients_view(clients: Clients | None) -> dict | None:
    if clients is None:
        return None
    return {
        "status": clients.status,
        "tailscale": clients.tailscale,
        "ports": {
            str(port): [
                {
                    "ips": list(c.ips),
                    "connections": c.connections,
                    "device": c.device,
                    "os": c.os,
                    "owner": c.owner,
                    "tailscale": c.tailscale,
                    "ips_truncated": c.ips_truncated,
                }
                for c in peers
            ]
            for port, peers in clients.ports.items()
        },
        "truncated_ports": [str(port) for port in clients.truncated_ports],
    }


def spark_view(spark: SparkConfig, link: Link) -> dict:
    match link:
        case Online(reading):
            state, error, sampled_at = "online", None, reading.t
            hw = dataclasses.asdict(reading.hw)
            llms = [dataclasses.asdict(m) for m in reading.llms]
            clients = _clients_view(reading.clients)
        case Offline(error):
            state, sampled_at, hw, llms, clients = "offline", None, None, [], None
        case Connecting():
            state, error, sampled_at, hw, llms, clients = "connecting", None, None, [], [], None
    return {"name": spark.name, "host": spark.host, "worker_of": spark.worker_of, "link": state,
            "error": error, "sampled_at": sampled_at, "hw": hw, "llms": llms, "clients": clients}


def token_counters(spark: SparkConfig, link: Link) -> list[TokenCounter]:
    if spark.worker_of or not isinstance(link, Online) or not math.isfinite(link.reading.t):
        return []
    reading = link.reading
    models = {m.port: m for m in reading.llms}
    counters = []
    for (port, labels), value in reading.generation.items():
        model = models[port]
        # Do not store raw Prometheus labels or host names in history.
        key = (spark.name, spark.host, port, model.backend, model.model, labels)
        source = hashlib.sha256(json.dumps(key).encode()).digest()
        counters.append(TokenCounter(source, reading.t, value, reading.max_dt))
    return counters


def snapshot(config: Config, collectors: list[Collector]) -> dict:
    return {"generated_at": time.time(), "interval": config.interval,
            "sparks": [spark_view(c.spark, c.link) for c in collectors]}


def history_rows(snap: dict) -> tuple[FleetSample, tuple[SparkSample, ...]]:
    """Build one fleet row and one row per Spark from a snapshot."""
    ts = snap["generated_at"]
    online = [s for s in snap["sparks"] if s["link"] == "online"]
    decodes = [m["decode_tps"] for s in online if not s.get("worker_of")
               for m in (s.get("llms") or []) if m.get("decode_tps") is not None]
    powers = [s["hw"]["gpu"]["power_w"] for s in online if s["hw"]["gpu"]["power_w"] is not None]
    mems = [s["hw"]["mem"]["used_mb"] for s in online if s["hw"]["mem"]["used_mb"] is not None]
    temps = [s["hw"]["gpu"]["temp_c"] for s in online if s["hw"]["gpu"]["temp_c"] is not None]
    fleet = FleetSample(
        ts=ts,
        decode_tps=sum(decodes) if decodes else None,
        power_w=sum(powers) if powers else None,
        mem_used_mb=sum(mems) if mems else None,
        gpu_temp_c=max(temps) if temps else None,
        online=len(online),
        sparks=len(snap["sparks"]),
    )
    sparks = []
    for s in snap["sparks"]:
        if s["link"] == "online":
            hw = s["hw"]
            llms = s.get("llms") or []
            decodes_s = [m["decode_tps"] for m in llms if m.get("decode_tps") is not None]
            sparks.append(SparkSample(
                ts=ts, spark=s["name"], online=True,
                decode_tps=sum(decodes_s) if decodes_s else None,
                power_w=hw["gpu"]["power_w"], mem_used_mb=hw["mem"]["used_mb"],
                gpu_temp_c=hw["gpu"]["temp_c"],
            ))
        else:
            sparks.append(SparkSample(ts, s["name"], False, None, None, None, None))
    return fleet, tuple(sparks)


class Recorder(threading.Thread):
    """Writes one fleet sample per interval to SQLite, independent of dashboard clients."""

    def __init__(self, config: Config, collectors: list[Collector], history: History):
        super().__init__(name="recorder", daemon=True)
        self.config, self.collectors, self.history = config, collectors, history
        self.stopping = threading.Event()

    def run(self):
        deadline = time.monotonic()
        while not self.stopping.is_set():
            try:
                links = [(c.spark, c.link) for c in self.collectors]
                fleet, sparks = history_rows({"generated_at": time.time(),
                                              "sparks": [spark_view(s, link) for s, link in links]})
                counters = tuple(c for s, link in links for c in token_counters(s, link))
                self.history.record(fleet, sparks, counters)
            except Exception as e:  # keep recording after a transient error
                print(f"recorder: {type(e).__name__}: {e}", flush=True)
            deadline += self.config.interval
            delay = deadline - time.monotonic()
            if delay < 0:
                deadline = time.monotonic()
                delay = 0
            if self.stopping.wait(delay):
                break

    def stop(self):
        self.stopping.set()


def make_handler(config: Config, collectors: list[Collector], history: History | None = None):
    events_slots = threading.Semaphore(MAX_EVENTS)

    class Handler(BaseHTTPRequestHandler):
        timeout = CLIENT_TIMEOUT_S

        def log_message(self, *args):
            pass

        def send(self, body: bytes, content_type: str):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path == "/":
                self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/snapshot":
                self.send(json.dumps(snapshot(config, collectors)).encode(), "application/json")
            elif path in ("/api/history", "/api/tokens"):
                if history is None:
                    self.send_error(503, "history is not enabled")
                elif path == "/api/tokens":
                    groups = parse_qs(query, keep_blank_values=True).get("group", ["daily"])
                    try:
                        if len(groups) != 1:
                            raise ValueError("specify one group")
                        result = history.tokens(groups[0], time.time())
                    except ValueError as e:
                        self.send_error(400, str(e))
                        return
                    self.send(json.dumps(result).encode(), "application/json")
                else:
                    self.history(query)
            elif path == "/events":
                self.events()
            else:
                self.send_error(404)

        def history(self, query: str):
            try:
                qs = parse_qs(query)

                def number(name: str, default: float) -> float:
                    raw = qs.get(name, [None])[0]
                    if raw is None:
                        return default
                    value = float(raw)
                    if not math.isfinite(value):
                        raise ValueError(f"{name} must be a finite number")
                    return value

                now = time.time()
                to_ts = number("to", now)
                from_ts = number("from", to_ts - 86400)
                buckets = int(number("buckets", 600))
                result = history.query(from_ts, to_ts, buckets)
            except (ValueError, TypeError) as e:
                self.send_error(400, str(e))
                return
            self.send(json.dumps(result).encode(), "application/json")

        def events(self):
            if not events_slots.acquire(blocking=False):
                self.send_error(503, "too many event streams")
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                while True:
                    if _peer_gone(self.connection):
                        break
                    self.wfile.write(f"data: {json.dumps(snapshot(config, collectors))}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(config.interval)
            except OSError:  # the client left, or stopped reading for CLIENT_TIMEOUT_S
                pass
            finally:
                events_slots.release()

    return Handler


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "config.toml"
    try:
        config = load_config(path)
    except ConfigError as e:
        sys.exit(f"config error: {e}")
    collectors = [Collector(s, config.interval) for s in config.sparks]
    try:
        history = History(path.parent / "data" / "sparkwatch.db")
    except (OSError, sqlite3.Error) as e:
        sys.exit(f"cannot open history database: {e}")
    try:
        server = ThreadingHTTPServer((config.bind, config.port),
                                     make_handler(config, collectors, history))
    except OSError as e:
        history.close()
        sys.exit(f"cannot listen on {config.bind}:{config.port}: {e.strerror}")
    server.daemon_threads = True
    recorder = Recorder(config, collectors, history)
    for c in collectors:
        c.start()
    recorder.start()
    # A shell starts background jobs with SIGINT ignored; restore it so Ctrl-C and kill -INT always stop us cleanly.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"Sparkwatch on http://{config.bind}:{config.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        recorder.stop()
        for c in collectors:
            c.stop()
        recorder.join(timeout=3)
        for c in collectors:
            c.join(timeout=3)
        server.server_close()
        history.close()


if __name__ == "__main__":
    main()
