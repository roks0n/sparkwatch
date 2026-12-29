# Usage: bash -s -- <interval> <port>... < sample.sh
# Prints one sample every <interval> seconds. Needs no root and writes no files.
export LC_ALL=C

VLLM_SERIES='^(vllm|tensorfold):(generation_tokens_total|generation_tokens_running|filling_prompt_tokens_left|num_requests_running|num_requests_waiting|requests_running|requests_waiting|request_prefill_kv_computed_tokens_(sum|count)|request_prefill_time_seconds_(sum|count)|prompt_tokens_by_source_total|prompt_tokens_total|prompt_tokens_cached_total|prefix_cache_hits_total)[{ ]'

CLIENTS_PY='
import ipaddress, json, subprocess, sys, unicodedata

TS_V4 = ipaddress.ip_network("100.64.0.0/10")
TS_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")
MAX_PEERS = 64
MAX_IPS = 8
MAX_FIELD_LEN = 80
MAX_STDIN = 2 * 1024 * 1024

def emit(obj):
    print(json.dumps(obj, separators=(",", ":"), ensure_ascii=True))

def parse_port(raw):
    if not isinstance(raw, str) or not (1 <= len(raw) <= 5) or not raw.isascii() or not raw.isdigit():
        return None
    port = int(raw)
    return port if 1 <= port <= 65535 else None

def raw_clean(val):
    if not isinstance(val, str):
        return None
    chars = []
    for ch in val:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        chars.append(" " if cat == "Cc" else ch)
    s = " ".join("".join(chars).split())
    return s or None

def clean_text(val, limit=MAX_FIELD_LEN):
    s = raw_clean(val)
    return s[:limit] if s else None

def clean_host(val, limit=MAX_FIELD_LEN):
    s = raw_clean(val)
    if not s or "@" in s:
        return None
    s = s.rstrip(".")
    if "." in s:
        s = s.split(".", 1)[0].strip()
    return s[:limit] if s else None

def split_ep(ep):
    if ep.startswith("["):
        host, sep, port_s = ep[1:].rpartition("]:")
    else:
        host, sep, port_s = ep.rpartition(":")
    if not sep:
        return None
    port = parse_port(port_s)
    if port is None:
        return None
    return host.split("%", 1)[0], port

def norm_ip(raw):
    ip = ipaddress.ip_address(raw)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip

def is_ts(ip):
    return (ip.version == 4 and ip in TS_V4) or (ip.version == 6 and ip in TS_V6)

def valid_models_body(raw):
    if not raw:
        return False
    try:
        doc = json.loads(raw)
    except ValueError:
        return False
    if not isinstance(doc, dict):
        return False
    data = doc.get("data")
    if not isinstance(data, list) or not data:
        return False
    first = data[0]
    if not isinstance(first, dict):
        return False
    mid = first.get("id")
    return isinstance(mid, str) and bool(mid.strip())

def valid_port_probe(models_raw, slots_raw, props_raw):
    if slots_raw and slots_raw.lstrip().startswith("["):
        try:
            slots = json.loads(slots_raw)
            props = json.loads(props_raw) if props_raw else {}
        except ValueError:
            return False
        if not isinstance(slots, list) or not isinstance(props, dict):
            return False
        if any(not isinstance(s, dict) for s in slots):
            return False
        alias = props.get("model_alias")
        if isinstance(alias, str) and alias.strip():
            return True
        path = props.get("model_path")
        if isinstance(path, str) and path.rsplit("/", 1)[-1].strip():
            return True
        return valid_models_body(models_raw)
    return valid_models_body(models_raw)

raw_args = sys.argv[1:]
raw_parts = sys.stdin.buffer.read(MAX_STDIN).split(b"\x00")
valid_ports = set()
for i, arg in enumerate(raw_args):
    p = parse_port(arg)
    if p is None:
        continue
    base = 3 * i
    if base + 2 >= len(raw_parts):
        continue
    models_raw = raw_parts[base].decode("utf-8", errors="replace")
    slots_raw = raw_parts[base + 1].decode("utf-8", errors="replace")
    props_raw = raw_parts[base + 2].decode("utf-8", errors="replace")
    if valid_port_probe(models_raw, slots_raw, props_raw):
        valid_ports.add(p)

ports = sorted(valid_ports)
if not ports:
    raise SystemExit(0)
port_set = set(ports)

if len(ports) == 1:
    filt = ["sport", "=", f":{ports[0]}"]
else:
    filt = ["("]
    for i, p in enumerate(ports):
        if i:
            filt.append("or")
        filt.extend(["sport", "=", f":{p}"])
    filt.append(")")

try:
    r = subprocess.run(["ss", "-Htn", "state", "established", *filt], capture_output=True, text=True, timeout=1.5)
except (OSError, subprocess.SubprocessError):
    emit({"status": "unavailable", "reason": "ss"})
    raise SystemExit(0)
if r.returncode != 0:
    emit({"status": "unavailable", "reason": "ss"})
    raise SystemExit(0)

counts = {p: {} for p in ports}
ip_objs = {}
non_empty_lines = 0
parsed_lines = 0
for line in r.stdout.splitlines():
    if not line.strip():
        continue
    non_empty_lines += 1
    cols = line.split()
    if len(cols) >= 4 and cols[0].isascii() and cols[0].isdigit() and cols[1].isascii() and cols[1].isdigit():
        loc_ep, peer_ep = cols[2], cols[3]
    elif len(cols) >= 5 and cols[0].upper() in ("ESTAB", "ESTABLISHED") and cols[1].isascii() and cols[1].isdigit() and cols[2].isascii() and cols[2].isdigit():
        loc_ep, peer_ep = cols[3], cols[4]
    else:
        continue
    loc = split_ep(loc_ep)
    peer = split_ep(peer_ep)
    if not loc or not peer:
        continue
    try:
        if loc[0] != "*":
            norm_ip(loc[0])
        pip = norm_ip(peer[0])
    except ValueError:
        continue
    parsed_lines += 1
    if loc[1] not in port_set or pip.is_loopback or pip.is_unspecified:
        continue
    s = str(pip)
    counts[loc[1]][s] = counts[loc[1]].get(s, 0) + 1
    ip_objs[s] = pip

if non_empty_lines > 0 and parsed_lines == 0:
    emit({"status": "unavailable", "reason": "ss"})
    raise SystemExit(0)

ts_ips = {s for s, obj in ip_objs.items() if is_ts(obj)}
ts_status = "skipped"
ts_meta = {}

if ts_ips:
    try:
        tr = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=1.5)
        data = json.loads(tr.stdout) if tr.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        data = None
    state = data.get("BackendState") if isinstance(data, dict) else None
    if isinstance(data, dict) and (state is None or state == "Running"):
        ts_status = "ok"
        users = data.get("User") if isinstance(data.get("User"), dict) else {}
        nodes = []
        if isinstance(data.get("Self"), dict):
            nodes.append(data["Self"])
        peers_map = data.get("Peer")
        if isinstance(peers_map, dict):
            nodes.extend(v for v in peers_map.values() if isinstance(v, dict))
        for idx, node in enumerate(nodes):
            raw_ips = node.get("TailscaleIPs")
            if not isinstance(raw_ips, list):
                continue
            matched = []
            for raw_ip in raw_ips:
                if not isinstance(raw_ip, str):
                    continue
                try:
                    nip = str(norm_ip(raw_ip.strip()))
                except ValueError:
                    continue
                if nip in ts_ips:
                    matched.append(nip)
            if not matched:
                continue
            raw_hn = raw_clean(node.get("HostName"))
            if raw_hn is not None:
                dev = clean_host(raw_hn)
            else:
                dev = clean_host(node.get("DNSName"))
            os_name = clean_text(node.get("OS"))
            owner = None
            uid = node.get("UserID")
            if uid is not None and not isinstance(uid, bool):
                u = users.get(str(uid))
                if isinstance(u, dict):
                    dn = raw_clean(u.get("DisplayName"))
                    ln = raw_clean(u.get("LoginName"))
                    if dn and "@" not in dn and (ln is None or dn.casefold() != ln.casefold()):
                        owner = dn[:MAX_FIELD_LEN]
            info = (idx, dev, os_name, owner)
            for nip in matched:
                if nip not in ts_meta:
                    ts_meta[nip] = info
    else:
        ts_status = "unavailable"

out_ports = {}
truncated_ports = []
for p in ports:
    groups = {}
    for ip_s, cnt in counts[p].items():
        meta = ts_meta.get(ip_s)
        key = ("ts", meta[0]) if meta is not None else ("ip", ip_s)
        g = groups.get(key)
        if g is None:
            g = {
                "ips": [],
                "connections": 0,
                "device": meta[1] if meta else None,
                "os": meta[2] if meta else None,
                "owner": meta[3] if meta else None,
                "tailscale": False,
            }
            groups[key] = g
        g["ips"].append(ip_s)
        g["connections"] += cnt
        if ip_s in ts_ips:
            g["tailscale"] = True
    entries = []
    for g in groups.values():
        g["ips"].sort(key=lambda s: (ip_objs[s].version, s))
        if len(g["ips"]) > MAX_IPS:
            g["ips"] = g["ips"][:MAX_IPS]
            g["ips_truncated"] = True
        entries.append(g)
    entries.sort(key=lambda g: (-g["connections"], g["device"] or "", g["ips"][0]))
    if len(entries) > MAX_PEERS:
        truncated_ports.append(str(p))
    out_ports[str(p)] = entries[:MAX_PEERS]

emit({"status": "ok", "tailscale": ts_status, "ports": out_ports, "truncated_ports": truncated_ports})
'

collect_clients() {
  local out rc i n=${#active_ports[@]}
  if ! command -v python3 >/dev/null 2>&1; then
    printf '{"status":"unavailable","reason":"python3"}\n'
    return 0
  fi
  out=$(
    for ((i = 0; i < n; i++)); do
      printf '%s\0%s\0%s\0' "${active_models[i]}" "${active_slots[i]}" "${active_props[i]}"
    done | timeout 4 python3 -I -c "$CLIENTS_PY" "${active_ports[@]}"
  )
  rc=$?
  if [ "$rc" -ne 0 ]; then
    printf '{"status":"unavailable","reason":"helper"}\n'
  elif [ -n "$out" ]; then
    printf '%s\n' "$out"
  fi
}

probe() {
  local base="http://127.0.0.1:$1" body
  PROBE_MODELS=""
  PROBE_SLOTS=""
  PROBE_PROPS=""
  body=$(curl -s -f -m 2 "$base/v1/models") || return 1
  PROBE_MODELS=$body
  printf '__LLM %s /v1/models__\n%s\n' "$1" "$body"
  body=$(curl -s -f -m 2 "$base/metrics" | grep -E "$VLLM_SERIES|^llamacpp:tokens_predicted_total[{ ]")
  if [ -n "$body" ]; then
    printf '__LLM %s /metrics__\n%s\n' "$1" "$body"
    # llama.cpp still needs /slots and /props for the live model card.
    [[ $body == llamacpp:* ]] || return 0
  fi
  body=$(curl -s -f -m 2 "$base/slots") && {
    PROBE_SLOTS=$body
    printf '__LLM %s /slots__\n%s\n' "$1" "$body"
  }
  body=$(curl -s -f -m 2 "$base/props") && {
    PROBE_PROPS=$body
    printf '__LLM %s /props__\n%s\n' "$1" "$body"
  }
  return 0
}

sample() {
  local z ty te line port clients_out
  local PROBE_MODELS="" PROBE_SLOTS="" PROBE_PROPS=""
  local active_ports=() active_models=() active_slots=() active_props=()
  echo __TIME__
  date +%s.%N
  echo __GPU__
  timeout 5 nvidia-smi --query-gpu=name,utilization.gpu,temperature.gpu,power.draw,clocks.gr --format=csv,noheader,nounits
  echo __APPS__
  timeout 5 nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits
  echo __MEM__
  grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo
  echo __CPU__
  read -r line < /proc/stat && echo "$line"
  echo "cores $CORES"
  read -r line < /proc/loadavg && echo "load $line"
  echo __THERMAL__
  for z in /sys/class/thermal/thermal_zone*; do
    read -r ty < "$z/type" && read -r te < "$z/temp" && echo "$ty $te"
  done
  echo __DISK__
  df -B1 --output=size,used,avail / | tail -n 1
  echo __UPTIME__
  read -r line < /proc/uptime && echo "$line"
  # Probe every configured port: one Spark can serve several models at once.
  for port in "$@"; do
    if probe "$port"; then
      active_ports+=("$port")
      active_models+=("$PROBE_MODELS")
      active_slots+=("$PROBE_SLOTS")
      active_props+=("$PROBE_PROPS")
    fi
  done
  if [ "${#active_ports[@]}" -gt 0 ]; then
    clients_out=$(collect_clients)
    if [ -n "$clients_out" ]; then
      printf '__CLIENTS__\n%s\n' "$clients_out"
    fi
  fi
}

main() {
  local interval=$1 s
  shift
  CORES=$(nproc)
  while :; do
    s=$(sample "$@" 2>/dev/null)
    # When the ssh link drops, this write fails and the loop ends, so no loop is left behind.
    printf '%s\n__END__\n' "$s" || exit 0
    sleep "$interval"
  done
}

# The whole script is parsed before main runs, and main reads /dev/null, so no command eats the script from stdin.
main "$@" < /dev/null
