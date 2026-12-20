# Usage: bash -s -- <interval> <port>... < sample.sh
# Prints one sample every <interval> seconds. Needs no root and writes no files.
export LC_ALL=C

VLLM_SERIES='^(vllm|tensorfold):(generation_tokens_total|generation_tokens_running|filling_prompt_tokens_left|num_requests_running|num_requests_waiting|requests_running|requests_waiting|request_prefill_kv_computed_tokens_(sum|count)|request_prefill_time_seconds_(sum|count)|prompt_tokens_by_source_total|prompt_tokens_total|prompt_tokens_cached_total|prefix_cache_hits_total)[{ ]'

probe() {
  local base="http://127.0.0.1:$1" body
  body=$(curl -s -f -m 2 "$base/v1/models") || return 1
  printf '__LLM %s /v1/models__\n%s\n' "$1" "$body"
  body=$(curl -s -f -m 2 "$base/metrics" | grep -E "$VLLM_SERIES")
  if [ -n "$body" ]; then
    printf '__LLM %s /metrics__\n%s\n' "$1" "$body"
    return 0
  fi
  for ep in /slots /props; do
    body=$(curl -s -f -m 2 "$base$ep") && printf '__LLM %s %s__\n%s\n' "$1" "$ep" "$body"
  done
  return 0
}

sample() {
  local z ty te line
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
    probe "$port"
  done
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
