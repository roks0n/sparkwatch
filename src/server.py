"""Sparkwatch: a light dashboard for DGX Spark machines. Run: uv run src/server.py [config.toml]"""

import dataclasses
import json
import os
import re
import select
import selectors
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from parse import Reading, parse_sample

HERE = Path(__file__).resolve().parent
SCRIPT = (HERE / "sample.sh").read_bytes()
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]
BACKOFF_S = (2, 5, 15, 30)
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
        try:
            proc.stdin.write(SCRIPT)
            proc.stdin.close()
        except BrokenPipeError:
            pass
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        sel.register(proc.stderr, selectors.EVENT_READ)
        out, err, memory, got = b"", b"", None, False
        patience = 3 * self.interval + 8
        deadline = time.monotonic() + patience
        error = ""
        try:
            while not self.stopping.is_set():
                ready = sel.select(timeout=max(0.0, min(1.0, deadline - time.monotonic())))
                if time.monotonic() > deadline:
                    error = f"no sample for {patience:g} s"
                    break
                eof = False
                for key, _ in ready:
                    chunk = os.read(key.fd, 65536)
                    if key.fileobj is proc.stderr:
                        err = (err + chunk)[-2000:]
                        if not chunk:
                            sel.unregister(proc.stderr)
                    elif not chunk:
                        eof = True
                    else:
                        out += chunk
                *samples, out = out.split(b"\n__END__\n")
                for raw in samples:
                    try:
                        reading, memory = parse_sample(raw.decode(errors="replace"), memory, self.interval)
                        self.link = Online(reading)
                        got = True
                    except ValueError as e:
                        self.link = Offline(str(e))
                    deadline = time.monotonic() + patience
                if eof:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    error = _first_error(err) or f"connection ended (exit {proc.returncode})"
                    break
        finally:
            sel.close()
            _reap(proc)
        return got, error

    def stop(self):
        self.stopping.set()
        if self.proc and self.proc.poll() is None:
            self.proc.kill()


def _reap(proc: subprocess.Popen):
    if proc.poll() is None:
        proc.kill()
        proc.wait()
    for f in (proc.stdout, proc.stderr):
        f.close()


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


def spark_view(spark: SparkConfig, link: Link) -> dict:
    match link:
        case Online(reading):
            state, error, sampled_at = "online", None, reading.t
            hw = dataclasses.asdict(reading.hw)
            llm = dataclasses.asdict(reading.llm) if reading.llm else None
        case Offline(error):
            state, sampled_at, hw, llm = "offline", None, None, None
        case Connecting():
            state, error, sampled_at, hw, llm = "connecting", None, None, None, None
    return {"name": spark.name, "host": spark.host, "worker_of": spark.worker_of, "link": state,
            "error": error, "sampled_at": sampled_at, "hw": hw, "llm": llm}


def snapshot(config: Config, collectors: list[Collector]) -> dict:
    return {"generated_at": time.time(), "interval": config.interval,
            "sparks": [spark_view(c.spark, c.link) for c in collectors]}


def make_handler(config: Config, collectors: list[Collector]):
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
            path = self.path.split("?", 1)[0]
            if path == "/":
                self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/snapshot":
                self.send(json.dumps(snapshot(config, collectors)).encode(), "application/json")
            elif path == "/events":
                self.events()
            else:
                self.send_error(404)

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
        server = ThreadingHTTPServer((config.bind, config.port), make_handler(config, collectors))
    except OSError as e:
        sys.exit(f"cannot listen on {config.bind}:{config.port}: {e.strerror}")
    server.daemon_threads = True
    for c in collectors:
        c.start()
    # A shell starts background jobs with SIGINT ignored; restore it so Ctrl-C and kill -INT always stop us cleanly.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"Sparkwatch on http://{config.bind}:{config.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for c in collectors:
            c.stop()
        for c in collectors:
            c.join(timeout=3)
        server.server_close()


if __name__ == "__main__":
    main()
