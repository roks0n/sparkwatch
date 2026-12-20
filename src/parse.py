"""Turn one raw sample from sample.sh into typed hardware and LLM state. Pure functions, no I/O."""

import json
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Literal

MARKER = re.compile(r"^__([A-Z]+)(?: (\d+) (\S+))?__$")
HF_CACHE_PATH = re.compile(r"models--([^/]+?)--([^/]+)/snapshots/")
PROM_LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+(\S+)")
PREFILL_HOLD_S = 20.0


@dataclass(frozen=True)
class Proc:
    pid: int
    name: str
    mem_mb: float | None


@dataclass(frozen=True)
class Gpu:
    name: str
    util_pct: float | None
    temp_c: float | None
    power_w: float | None
    clock_mhz: float | None
    procs: list[Proc]


@dataclass(frozen=True)
class Mem:
    total_mb: int
    available_mb: int
    used_mb: int
    gpu_mb: float | None
    system_mb: float | None


@dataclass(frozen=True)
class Swap:
    total_mb: int
    used_mb: int


@dataclass(frozen=True)
class Cpu:
    util_pct: float | None
    temp_c: float | None
    cores: int
    load1: float


@dataclass(frozen=True)
class Disk:
    total_b: int
    used_b: int
    avail_b: int


@dataclass(frozen=True)
class Hw:
    uptime_s: float
    gpu: Gpu
    mem: Mem
    swap: Swap
    cpu: Cpu
    disk: Disk


@dataclass(frozen=True)
class Llm:
    port: int
    backend: Literal["vllm", "llama.cpp", "tensorfold", "openai"]
    model: str
    context: int | None
    decode_tps: float | None
    prefill_tps: float | None
    running: int | None
    queued: int | None
    slots_total: int | None


@dataclass(frozen=True)
class Memory:
    """What one sample leaves behind so the next one can compute rates."""

    t: float
    counters: dict[str, float]
    prefill_hold: dict[int, tuple[float, float]] = field(default_factory=dict)  # port -> (tok/s, sample time)


@dataclass(frozen=True)
class Reading:
    t: float
    hw: Hw
    llms: tuple[Llm, ...]


class Rates:
    """The one place for the counter-rate rule.

    The first sight of a counter only seeds it. A negative delta (engine restart) or a gap
    outside (0, max_dt) gives no rate. Every call stores the current value, which reseeds.
    """

    def __init__(self, prev: Memory | None, t: float, max_dt: float):
        self.prev, self.t, self.max_dt = prev, t, max_dt
        self.seen: dict[str, float] = {}

    def delta(self, key: str, value: float, clamp: bool = False) -> tuple[float, float] | None:
        self.seen[key] = value
        if self.prev is None or key not in self.prev.counters:
            return None
        dt = self.t - self.prev.t
        dv = value - self.prev.counters[key]
        if not 0 < dt < self.max_dt:
            return None
        if dv < 0:
            if not clamp:
                return None
            dv = 0.0
        return dv, dt

    def rate(self, key: str, value: float | None) -> float | None:
        d = None if value is None else self.delta(key, value)
        return None if d is None else d[0] / d[1]


def parse_sample(text: str, prev: Memory | None, interval: float) -> tuple[Reading, Memory]:
    """Parse one sample (the text between two __END__ lines). Raises ValueError on a broken sample."""
    sections, llm_bodies = _split(text)
    try:
        t = float(sections["TIME"][0])
    except (KeyError, IndexError, ValueError):
        raise ValueError("sample has no timestamp") from None
    rates = Rates(prev, t, max(10.0, 3 * interval))
    hw = _hw(sections, rates)
    llms, hold = _llm(llm_bodies, rates, prev.prefill_hold if prev else {})
    return Reading(t, hw, llms), Memory(t, rates.seen, hold)


def _split(text: str) -> tuple[dict[str, list[str]], dict[int, dict[str, str]]]:
    sections: dict[str, list[str]] = {}
    llm: dict[int, dict[str, str]] = {}
    current: list[str] = []
    for line in text.splitlines():
        m = MARKER.match(line)
        if not m:
            current.append(line)
            continue
        current = []
        if m[1] == "LLM" and m[2]:
            llm.setdefault(int(m[2]), {})[m[3]] = current  # type: ignore[assignment]
        else:
            sections[m[1]] = current
    bodies = {port: {ep: "\n".join(lines) for ep, lines in eps.items()} for port, eps in llm.items()}
    return sections, bodies


def _num(s: str) -> float | None:
    s = s.strip()
    if not s or s.startswith("["):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _hw(s: dict[str, list[str]], rates: Rates) -> Hw:
    try:
        return Hw(
            uptime_s=float(s["UPTIME"][0].split()[0]),
            gpu=_gpu(s.get("GPU", []), s.get("APPS", [])),
            mem=_mem(s["MEM"], s.get("APPS", [])),
            swap=_swap(s["MEM"]),
            cpu=_cpu(s["CPU"], s.get("THERMAL", []), rates),
            disk=Disk(*(int(v) for v in s["DISK"][0].split()[:3])),
        )
    except (KeyError, IndexError, ValueError) as e:
        raise ValueError(f"bad sample: {type(e).__name__} {e}") from None


def _gpu(gpu: list[str], apps: list[str]) -> Gpu:
    lines = [l for l in gpu if l.strip()]
    fields = lines[0].rsplit(",", 4) if lines else []
    if len(fields) != 5:  # no output, or an nvidia-smi error sentence
        return Gpu("unavailable", None, None, None, None, _procs(apps))
    name, util, temp, power, clock = fields
    return Gpu(name.strip(), _num(util), _num(temp), _num(power), _num(clock), _procs(apps))


def _procs(apps: list[str]) -> list[Proc]:
    procs = []
    for line in apps:
        fields = line.split(",")
        if len(fields) >= 3 and fields[0].strip().isdigit():
            procs.append(Proc(int(fields[0]), ",".join(fields[1:-1]).strip(), _num(fields[-1])))
    return procs


def _meminfo(lines: list[str]) -> dict[str, int]:
    return {l.split(":")[0]: int(l.split()[1]) // 1024 for l in lines if ":" in l}


def _mem(lines: list[str], apps: list[str]) -> Mem:
    m = _meminfo(lines)
    total, avail = m["MemTotal"], m["MemAvailable"]
    used = total - avail
    app_mem = [p.mem_mb for p in _procs(apps)]
    gpu_mb = None if None in app_mem else float(sum(app_mem))  # type: ignore[arg-type]
    system_mb = None if gpu_mb is None else max(0.0, used - gpu_mb)
    return Mem(total, avail, used, gpu_mb, system_mb)


def _swap(lines: list[str]) -> Swap:
    m = _meminfo(lines)
    return Swap(m["SwapTotal"], m["SwapTotal"] - m["SwapFree"])


def _cpu(lines: list[str], thermal: list[str], rates: Rates) -> Cpu:
    by_key = {l.split()[0]: l.split()[1:] for l in lines if l.strip()}
    ticks = [int(v) for v in by_key["cpu"]]
    total = sum(ticks[:8])  # guest time is already counted inside user and nice
    busy = total - ticks[3] - ticks[4]
    d_busy, d_total = rates.delta("cpu.busy", busy), rates.delta("cpu.total", total)
    util = None
    if d_busy and d_total and d_total[0] > 0:
        util = round(100 * d_busy[0] / d_total[0], 1)
    temps = [int(l.split()[-1]) for l in thermal if l.strip()]
    plausible = [v for v in temps if 0 < v < 150000]
    temp = round(max(plausible) / 1000, 1) if plausible else None
    return Cpu(util, temp, int(by_key["cores"][0]), float(by_key["load"][0]))


def _model_name(raw: str) -> str:
    m = HF_CACHE_PATH.search(raw)
    return f"{m[1]}/{m[2]}" if m else raw


def _prometheus(text: str) -> dict[str, float]:
    """Sum each series over all label sets. Local-compute prompt tokens get their own key."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = PROM_LINE.match(line)
        if not m:
            continue
        name, labels, value = m[1], m[2] or "", _num(m[3])
        if value is None:
            continue
        if name == "vllm:prompt_tokens_by_source_total":
            if 'source="local_compute"' not in labels:
                continue
            name += "{local_compute}"
        out[name] = out.get(name, 0.0) + value
    return out


Hold = tuple[float, float] | None


def _prefill_by_time(rates: Rates, key: str, tokens: float, secs: float, count: float, hold: Hold) -> tuple[float | None, Hold]:
    """Tokens per second of prefill time, over the requests that finished since the last sample.

    These counters move only when a request finishes, so the value is kept for PREFILL_HOLD_S.
    """
    d_tok, d_secs, d_count = rates.delta(f"{key}.tok", tokens), rates.delta(f"{key}.secs", secs), rates.delta(f"{key}.n", count)
    if d_tok and d_secs and d_count and d_count[0] > 0 and d_secs[0] > 0 and d_tok[0] > 0:
        rate = d_tok[0] / d_secs[0]
        return rate, (rate, rates.t)
    if hold and rates.t - hold[1] <= PREFILL_HOLD_S:
        return hold[0], hold
    return None, None


def _vllm(port: int, eps: dict[str, str], rates: Rates, hold: Hold) -> tuple[Llm, Hold]:
    first = json.loads(eps["/v1/models"])["data"][0]
    c = _prometheus(eps["/metrics"])
    k = lambda name: f"{port}:{name}"
    decode = rates.rate(k("gen"), c.get("vllm:generation_tokens_total"))

    prefill: float | None = None
    kv, secs = c.get("vllm:request_prefill_kv_computed_tokens_sum"), c.get("vllm:request_prefill_time_seconds_sum")
    count = c.get("vllm:request_prefill_time_seconds_count")
    if kv is not None and secs is not None and count is not None:
        prefill, hold = _prefill_by_time(rates, k("prefill"), kv, secs, count, hold)
    elif "vllm:prompt_tokens_by_source_total{local_compute}" in c:
        prefill = rates.rate(k("local"), c["vllm:prompt_tokens_by_source_total{local_compute}"])
    elif "vllm:prompt_tokens_total" in c:
        computed = c["vllm:prompt_tokens_total"] - c.get("vllm:prefix_cache_hits_total", 0.0)
        prefill = rates.rate(k("prompt"), computed)

    running, queued = c.get("vllm:num_requests_running"), c.get("vllm:num_requests_waiting")
    llm = Llm(
        port=port,
        backend="vllm",
        model=_model_name(str(first["id"])),
        context=first.get("max_model_len"),
        decode_tps=_round(decode),
        prefill_tps=_round(prefill),
        running=None if running is None else int(running),
        queued=None if queued is None else int(queued),
        slots_total=None,
    )
    return llm, hold


def _llamacpp(port: int, eps: dict[str, str], rates: Rates, hold: Hold) -> tuple[Llm, Hold]:
    slots = json.loads(eps["/slots"])
    props = json.loads(eps.get("/props") or "{}")

    def summed(field_name: str) -> float | None:
        deltas = []
        for slot in slots:
            nt = (slot.get("next_token") or [{}])[0]
            value = slot.get(field_name, nt.get(field_name))
            if value is not None:
                deltas.append(rates.delta(f"{port}:slot{slot['id']}.{field_name}", value, clamp=True))
        measured = [d for d in deltas if d]
        return sum(d[0] for d in measured) / measured[0][1] if measured else None

    settings = props.get("default_generation_settings") or {}
    context = settings.get("n_ctx") or props.get("total_context_length") or props.get("context_length")
    model = props.get("model_alias") or (props.get("model_path") or "").rsplit("/", 1)[-1]
    if not model:
        model = str(json.loads(eps["/v1/models"])["data"][0]["id"])
    llm = Llm(
        port=port,
        backend="llama.cpp",
        model=_model_name(model),
        context=context,
        decode_tps=_round(summed("n_decoded")),
        prefill_tps=_round(summed("n_prompt_tokens_processed")),
        running=sum(1 for s in slots if s.get("is_processing")),
        queued=None,
        slots_total=len(slots),
    )
    return llm, hold


def _tensorfold(port: int, eps: dict[str, str], rates: Rates, hold: Hold) -> tuple[Llm, Hold]:
    first = json.loads(eps["/v1/models"])["data"][0]
    c = _prometheus(eps["/metrics"])
    k = lambda name: f"{port}:{name}"
    # `generation_tokens_total` only moves when a request finishes, so it reads 0 while the engine
    # decodes and then spikes. The live gauge is `generation_tokens_running`; the total is the fallback.
    gauge = c.get("tensorfold:generation_tokens_running")
    if gauge is not None:
        decode = _gauge_rate(rates, k("gen_running"), gauge)
    else:
        decode = rates.rate(k("gen"), c.get("tensorfold:generation_tokens_total"))

    prefill: float | None = None
    prompt, secs = c.get("tensorfold:prompt_tokens_total"), c.get("tensorfold:request_prefill_time_seconds_sum")
    count = c.get("tensorfold:request_prefill_time_seconds_count")
    if prompt is not None and secs is not None and count is not None:
        computed = prompt - c.get("tensorfold:prompt_tokens_cached_total", 0.0)
        prefill, hold = _prefill_by_time(rates, k("prefill"), computed, secs, count, hold)

    running, queued = c.get("tensorfold:requests_running"), c.get("tensorfold:requests_waiting")
    llm = Llm(
        port=port,
        backend="tensorfold",
        model=_model_name(str(first["id"])),
        context=first.get("max_model_len"),
        decode_tps=_round(decode),
        prefill_tps=_round(prefill),
        running=None if running is None else int(running),
        queued=None if queued is None else int(queued),
        slots_total=None,
    )
    return llm, hold


def _openai(port: int, eps: dict[str, str], rates: Rates, hold: Hold) -> tuple[Llm, Hold]:
    first = json.loads(eps["/v1/models"])["data"][0]
    model = _model_name(str(first["id"]))
    return Llm(port, "openai", model, first.get("max_model_len"), None, None, None, None, None), hold


@dataclass(frozen=True)
class Backend:
    name: str
    detect: Callable[[dict[str, str]], bool]
    parse: Callable[[int, dict[str, str], Rates, Hold], tuple[Llm, Hold]]


BACKENDS = (
    Backend("vllm", lambda eps: "vllm:" in eps.get("/metrics", ""), _vllm),
    Backend("tensorfold", lambda eps: "tensorfold:" in eps.get("/metrics", ""), _tensorfold),
    Backend("llama.cpp", lambda eps: eps.get("/slots", "").lstrip().startswith("["), _llamacpp),
    # Any other OpenAI-compatible server: the model name is known, the rates are not measured.
    Backend("openai", lambda eps: "/v1/models" in eps, _openai),
)


def _llm(bodies: dict[int, dict[str, str]], rates: Rates, holds: dict[int, Hold]) -> tuple[tuple[Llm, ...], dict[int, Hold]]:
    llms: list[Llm] = []
    out: dict[int, Hold] = {}
    for port, eps in bodies.items():
        for backend in BACKENDS:
            if not backend.detect(eps):
                continue
            try:
                llm, hold = backend.parse(port, eps, rates, holds.get(port))
            except Exception:  # the body comes from a model server and can have any shape
                break
            llms.append(llm)
            if hold is not None:
                out[port] = hold
            break
    return tuple(llms), out


def _gauge_rate(rates: Rates, key: str, value: float) -> float | None:
    """Live tokens/s from a counter of in-flight work.

    The gauge falls back to zero when a request ends, so a drop means "nothing running now", not a
    counter reset: clamp it to 0 and keep the value as the new seed.
    """
    d = rates.delta(key, value, clamp=True)
    return None if d is None else d[0] / d[1]


def _round(v: float | None) -> float | None:
    return round(v, 1) if v is not None and math.isfinite(v) else None
