# Sparkwatch

A lightweight dashboard for NVIDIA DGX Spark machines. It shows one card per Spark with memory, GPU, CPU, disk, uptime, and the LLM it serves.

![Sparkwatch showing two Sparks](docs/screenshot.png)

## What you need

- One or more DGX Sparks that you can log into with `ssh`.
- A computer to run Sparkwatch on. Linux and macOS work; on Windows, use [WSL](https://learn.microsoft.com/windows/wsl/install). This can be your laptop or one of the Sparks. Nothing is installed on the Sparks themselves.
- Either [uv](https://docs.astral.sh/uv/getting-started/installation/) or [Docker](https://docs.docker.com/get-started/get-docker/). Pick whichever you already have. uv downloads the right Python version for you.

## Setup

Run every command below on the computer that will run Sparkwatch.

### 1. Let your computer log into each Spark without a password

Sparkwatch connects to your Sparks in the background, so it cannot type a password. It needs an ssh key.

Create a key, unless `ls ~/.ssh/*.pub` already lists one. Press Enter at each question:

```sh
ssh-keygen -t ed25519
```

Copy the key to each Spark. Use the user name and address you normally log in with, for example `alice@spark-1.local` or `alice@192.168.1.50`. This asks for your Spark password one last time:

```sh
ssh-copy-id alice@192.168.1.50
```

Check that it worked. This must print `ok` without asking for anything:

```sh
ssh -o BatchMode=yes alice@192.168.1.50 echo ok
```

### 2. Download Sparkwatch

```sh
git clone <repo-url> sparkwatch
cd sparkwatch
```

### 3. List your Sparks

Make your own copy of the example settings file:

```sh
cp config.example.toml config.toml                 # if you use uv
cp config.docker.example.toml config.docker.toml   # if you use Docker
```

Open the copy in a text editor. Each block that starts with `[[spark]]` is one Spark. Set `host` to the same user name and address you used in step 1:

```toml
[[spark]]
name = "spark-1"                 # any label you like; it is shown on the card
host = "alice@192.168.1.50"
llm_ports = [8000, 8888]         # where your model server listens; leave as is if unsure
```

If you have one Spark, delete the second `[[spark]]` block. If you have more, copy a block and change `name` and `host`. Remove the `worker_of` line unless two Sparks serve one model together (see [Config](#config)).

### 4. Start it

With uv:

```sh
uv run src/server.py
```

Then open <http://127.0.0.1:5555/>. Press Ctrl-C in the terminal to stop.

With Docker:

```sh
docker compose up -d
```

Then open <http://127.0.0.1:3000/>. Run `docker compose down` to stop.

The page is reachable only from the computer that runs Sparkwatch, not from the rest of your network.

## If a card shows an error

A Spark that cannot be reached shows "Offline" with one of these messages. Sparkwatch keeps retrying, so the card recovers on its own once the cause is fixed.

| Message | What it means | What to do |
| --- | --- | --- |
| ssh authentication failed | The Spark did not accept your key. | Repeat step 1 for this Spark, and check the user name in `host`. If your key has a passphrase, see the note below. |
| host name does not resolve | The address in `host` is not known. | Check for typos, or use the Spark's IP address instead of its name. With Docker, see [Docker notes](#docker-notes). |
| host unreachable | The Spark is off, asleep, or on another network. | Check that `ssh` to the Spark works from a terminal. |
| host key not trusted | Your computer has never connected to this Spark before. | Run `ssh alice@192.168.1.50` once in a terminal and answer `yes`. |
| no sample for … s | The connection works but the Spark stopped answering. | Usually temporary. If it stays, check that the Spark is not frozen. |
| ssh failed | Something else went wrong. | The full ssh message is in the terminal (uv) or in `docker compose logs` (Docker). |

A model shows "no model" when no model server answers on any port in `llm_ports`.

**Keys with a passphrase.** Sparkwatch cannot type a passphrase either. With uv, unlock the key first in the same terminal: `eval "$(ssh-agent -s)" && ssh-add`. With Docker, use a key that has no passphrase.

## Config

```toml
bind = "127.0.0.1"   # keep loopback unless you need remote access
port = 5555
interval = 2         # seconds between samples, 1 to 30

[[spark]]
name = "spark-1"
host = "spark-1.example.ts.net"   # an ssh destination, or "local"
llm_ports = [8000, 8888]          # every port is probed; each answering model server is shown

[[spark]]
name = "spark-2"
host = "spark-2.example.ts.net"
llm_ports = [8000, 8888]
worker_of = "spark-1"             # optional: this Spark is a worker of that head
```

`worker_of` is for two Sparks that are linked to serve one model together. The Spark that runs the model server is the head; give the other one `worker_of = "<head's name>"` and its card shows the head's models.

`host` accepts a host name, `user@host`, or an alias from `~/.ssh/config`. Use `"local"` to sample the machine running the server. The server validates the config on start and tells you which value is wrong.

`config.toml` and `config.docker.toml` are ignored by git, so your host names stay local. The Docker file takes the same values; only `bind` differs.

## What the dashboard shows

Each card covers one Spark:

- **Memory**, split into the model's GPU memory and the rest of the system.
- **GPU** use, temperature, power, and clock.
- **CPU** use and temperature, load, disk, and uptime.
- **The LLMs**, when any are running: each model's name, context window, and running/queued requests. Decode is how fast a model writes its answer; prefill is how fast it reads the prompt. Both are in tokens per second. A Spark can serve several models at once; every port in `llm_ports` is probed, and each model gets its own row with its own decode rate and established TCP client connections.

A worker card shows its head's models. A row of fleet totals adds up decode rate across all models, GPU power, and memory across all Sparks, each with a sparkline.

**Generated tokens** shows fleet output for today, this week, and this month in UTC. Weeks start on Monday. Each percentage compares the period so far with the same elapsed time in the previous period. If the previous month was shorter, the comparison stops at its end. A dash means the percentage is undefined.

The chart defaults to 30 daily totals. You can also select 24 hours, 12 weeks, or 12 months. Hover over a time interval to see the exact count. A gap means no data, not zero.

Sparkwatch counts increases in `generation_tokens_total` from vLLM and TensorFold. It includes llama.cpp only when `tokens_predicted_total` is available. Prompt tokens do not count. Sparkwatch does not backfill totals from earlier rate samples.

Each counter keeps its baseline across short Sparkwatch restarts. The gap limit is the larger of 10 seconds or three sample intervals, plus 5 seconds for client lookup. If the gap reaches this limit or the counter decreases, the next reading sets a new baseline. Totals exclude tokens generated during the gap.

The **Connected clients** panel lists established TCP connections to serving model ports across the fleet (skipping workers so head models are not double-counted).

The History section shows charts of fleet decode, fleet GPU power draw, memory in use, and GPU temperature over ranges from one hour to all stored samples. Hover a chart to see the exact local date and time. This shows when the model was active and how the fleet behaved at that time.

If a Spark stops answering, its card dims and reconnects on its own, backing off 2, 5, 15, then 30 seconds.

## Connected clients

When a configured `llm_ports` entry answers with a validated model payload (non-empty `/v1/models` `data[0].id`, or valid llama.cpp `/slots` + `/props` model metadata), the sampler optionally inspects established TCP sockets on those validated ports only. Ports returning empty or non-model HTTP responses are excluded before `ss` or `tailscale` runs. Any non-loopback remote peer IP is included (both Tailscale IPs in `100.64.0.0/10` / `fd7a:115c:a1e0::/48` and non-Tailscale socket IPs such as LAN peers). Tailscale peer IPs are optionally enriched with device name (first DNS label), OS, and non-email owner display name; non-Tailscale IPs appear by IP address only.

- **Requirements on the Spark.** `python3` (standard library only) and `ss` (from `iproute2`) on `PATH` are needed to list established TCP connections; `tailscale` CLI access to `tailscale status --json` is optional for Tailscale peer metadata. Missing commands, denied access, timeouts, or unrecognizable `ss` output mark client data as unavailable (never `0`) without affecting hardware or model metrics. If `tailscale` is unavailable, connected peers still appear by IP address.
- **Privacy (client metadata scope).** Filtering runs on the Spark before output is sent. For client metadata, Sparkwatch never emits raw `tailscale status --json`, unconnected tailnet peers, `LoginName`, email-like host or owner strings, owner display names matching `LoginName`, node keys, or tailnet DNS suffixes. Client connection data is live-only in `/api/snapshot` and `/events`; nothing is written to SQLite history or disk. Sparkwatch has no authentication: anyone who can reach the dashboard, `/api/snapshot`, or `/events` can see connected peer IPs, device names, OS, and owner display names alongside the rest of the dashboard (keep `bind = "127.0.0.1"` unless you intend to expose it).
- **Caps, partial totals, and fleet merging.** Each port is capped at the top 64 connected peers (by TCP connection count) and 8 IPs per peer. When a port exceeds 64 peers, a truncation flag is returned and both the model card and fleet panel label peer and TCP counts as capped lower bounds (`+`). The fleet panel skips `worker_of` Sparks and merges peers across Sparks by overlapping IP address (so a peer resolved by Tailscale on one Spark and shown by IP fallback on another appears once, while separate non-overlapping IPs remain separate).
- **Limitations.** This shows **established TCP connections**, not active prompts, request counts, client agents, or geographic locations. HTTP keepalive connections can stay open while idle, and short requests can open and close between samples. Loopback connections (including Sparkwatch's own local probes) are excluded. Idle Sparks with no serving models skip socket and Tailscale inspection completely.

## Model servers

The server picks a backend for each port from the endpoints that answer, in this order:

| Backend | Found by | Rates |
| --- | --- | --- |
| vLLM | `vllm:` in `/metrics` | decode, prefill, queue |
| tensorfold | `tensorfold:` in `/metrics` | decode, prefill, queue |
| llama.cpp | `/slots` returns a JSON array | decode, prefill, slots |
| Any other OpenAI-compatible | `/v1/models` answers | model name only |

A rate needs two samples. After a model server restarts, the rate is empty for one sample. A dash means no measured value; the page never shows a missing value as 0.

TensorFold adds its counters only when a request finishes, so `generation_tokens_total` stays flat while the engine decodes. Decode therefore comes from `generation_tokens_running`, the gauge of tokens produced by requests that are running right now; the total is only a fallback for builds that do not publish the gauge. Prefill on TensorFold is still measured per finished request and held for 20 seconds, so it can lag the live decode rate on a long prefill.

## How it works

For each Spark the server runs `ssh <host> bash -s` and sends `src/sample.sh` on stdin. The script prints one sample per interval. It reads model servers on the Spark's own loopback, so a server bound to `127.0.0.1` is still found.

The server uses only the Python standard library. It installs nothing on the Sparks, needs no root access there, and writes no files there. It stores fleet history in SQLite at `data/sparkwatch.db` next to the config file. Each interval adds one fleet row and one row per Spark. Values that are not available stay empty (`NULL`), never `0`. The database has no automatic pruning.

## HTTP API

- `GET /` — the page.
- `GET /api/snapshot` — all Sparks as JSON.
- `GET /api/history?from=<unix>&to=<unix>&buckets=<n>` — averaged fleet history buckets as JSON. `from` and `to` are Unix seconds; `from=0` starts at the oldest stored sample. `buckets` is optional and capped at 2000.
- `GET /api/tokens?group=daily` returns `group`, `summary`, and `points`. Use `hourly`, `daily`, `weekly`, or `monthly` for `group`. The daily, weekly, and monthly summaries each contain `total`, `previous`, and `change_pct`. Each point contains the bucket start `t` in Unix seconds and its `total`. Empty buckets remain in the series. Missing totals and undefined changes are `null`.
- `GET /events` — the same JSON as Server-Sent Events, once per interval. At most 8 streams at a time.

## Docker notes

Most people can skip this section.

`config.docker.toml` sets `bind = "0.0.0.0"`; keep it that way. A server that listens on `127.0.0.1` inside a container cannot be reached through the published port. This does not expose the dashboard to your network: `docker-compose.yml` maps the port as `127.0.0.1:3000:5555`, so the host accepts only loopback connections.

The container mounts your `~/.ssh` read-only at `/home/sparkwatch/.ssh` and runs `ssh` as the uid that owns it, so the keys are readable whatever your host uid is. `docker-compose.yml` mounts `./data` at `/app/data`, so the history database survives container rebuilds. Back up `data/sparkwatch.db` to keep the history.

Two things trip people up:

- **Keys outside `~/.ssh`.** If your `~/.ssh/config` sets an `IdentityFile` elsewhere, mount that directory too.
- **Name resolution.** Docker uses its own resolver. If a Tailscale MagicDNS name does not resolve in the container, point the service at the Tailscale resolver.

Put either fix in a `docker-compose.override.yml` next to `docker-compose.yml`. Compose merges it in, and git ignores it:

```yaml
services:
  sparkwatch:
    volumes:
      - ~/.config/mykeys:/home/sparkwatch/.config/mykeys:ro
    dns:
      - 100.100.100.100
```

## Tests

```sh
uv run python3 -m unittest discover -s tests
```

The tests use a real sample from a Spark (`tests/fixtures/spark-idle.txt`) and a fake vLLM server (`tests/fake_vllm.py`).

## Not included

Benchmarks, alerts, energy totals, a model launcher, a settings page, authentication, and detail pages.

## License

[MIT](LICENSE).

Inspired by [sparkDash](https://github.com/MiaAI-Lab/sparkDash) (Apache-2.0). This is new code, not a copy.
