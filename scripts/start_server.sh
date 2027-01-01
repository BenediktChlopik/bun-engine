#!/usr/bin/env bash
# bun-engine one-click server for Linux: start / stop / status of bun-engine-server (OpenAI-compatible API).
# Counterpart of start_server.ps1 (same option names as environment variables, see below).
#
#   scripts/start_server.sh            start in the background (no-op when it already runs)
#   scripts/start_server.sh status     GET /stats
#   scripts/start_server.sh stop       graceful stop (parks the conversation in the disk cache)
#   scripts/start_server.sh fg         run in this terminal (Ctrl+C stops it)
#
# CARDS=N uses N boards (images in $FPGA_IMAGES/card0..cardN-1, see docs/multicard.md)
# BACKEND=mock: a simulated board, to try the settings without one (slow; needs about 5 GB more RAM)
# BACKEND=gpu: host + NVIDIA GPU without boards (GPU_SHARE=auto (default) measures host and GPU at start-up, or a fixed row share such as 0.8); build with -DBUN_ENGINE_CUDA=ON
# API_KEY reaches the server as BUN_ENGINE_API_KEY, not as an argument (patches/tritfabric/07)
# Environment: PORT HOST API_KEY ALIAS CTX THREADS PREFILL_THREADS BACKEND(auto|fpga|host) EFFORT SPEC_K CACHE_GB
#              MODEL FPGA_IMAGES BIN EXTRA_ARGS NUMA(auto|off) PRIORITY(high|normal)
# Backend auto = FPGA when a 1172:E003 card is bound to vfio-pci and FPGA_IMAGES exists, else host only.
# NUMA auto: threads and memory are bound to the CPU socket the card hangs on (host-only: no binding).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$ROOT/runs/server"; STATE="$RUN/server.pid"
PORT="${PORT:-8080}"; HOST="${HOST:-127.0.0.1}"; API_KEY="${API_KEY:-${BUN_ENGINE_API_KEY:-}}"; ALIAS="${ALIAS:-aitherzeal-35b}"
CTX="${CTX:-65536}"; BACKEND="${BACKEND:-auto}"; EFFORT="${EFFORT:-high}"; SPEC_K="${SPEC_K:-3}"; CACHE_GB="${CACHE_GB:-8}"
MODEL="${MODEL:-${BUN_ENGINE_MODEL:-$ROOT/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf}}"
FPGA_IMAGES="${FPGA_IMAGES:-$ROOT/runs/fpga-images-rebal}"
CARDS="${CARDS:-1}"
GPU="${GPU:-0}"            # GPU=1 adds the NVIDIA GPU to the pool (build with -DBUN_ENGINE_CUDA=ON, docs/gpu-pool.md)
GPU_WEIGHT="${GPU_WEIGHT:-5}"
BIN="${BIN:-$ROOT/build-linux/bun-engine-server}"
PRIORITY="${PRIORITY:-high}"; NUMA="${NUMA:-auto}"; EXTRA_ARGS="${EXTRA_ARGS:-}"
phys_cores() { lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l; }
PREFILL_THREADS="${PREFILL_THREADS:-$(nproc)}"
# bin/bun-engine fpga tune notes there whether all logical CPUs are faster than one thread per core
if [[ -z "${THREADS:-}" ]] && grep -q '"all_threads": true' "$FPGA_IMAGES/board.json" 2>/dev/null; then THREADS="$PREFILL_THREADS"; fi
THREADS="${THREADS:-$(phys_cores)}"

cmd="${1:-start}"
mkdir -p "$RUN" "$ROOT/runs/server-cache"

running() { [[ -f "$STATE" ]] && kill -0 "$(cat "$STATE")" 2>/dev/null; }

card_bdf() { for d in /sys/bus/pci/devices/*; do
    [[ "$(cat "$d/vendor" 2>/dev/null)" == 0x1172 && "$(cat "$d/device" 2>/dev/null)" == 0xe003 ]] && { basename "$d"; return; }
  done; return 1; }

# the server wants its key here too; as a file, so that the key is not in curl's command line
key_header() { local k="${API_KEY//\\/\\\\}"; [[ -z "$API_KEY" ]] || printf 'header = "Authorization: Bearer %s"\n' "${k//\"/\\\"}"; }

case "$cmd" in
  status) curl -fsS -K <(key_header) "http://127.0.0.1:$PORT/stats" || { echo "not running"; exit 1; }; echo; exit 0 ;;
  stop)
    if running; then
      curl -fsS -K <(key_header) -X POST "http://127.0.0.1:$PORT/admin/shutdown" >/dev/null 2>&1 || kill -TERM "$(cat "$STATE")"
      for _ in $(seq 1 90); do running || break; sleep 1; done
      running && { echo "still running"; exit 1; }
    fi
    rm -f "$STATE"; echo "stopped"; exit 0 ;;
  start|fg) ;;
  *) echo "usage: $0 [start|stop|status|fg]"; exit 2 ;;
esac

running && { echo "already running (pid $(cat "$STATE"))"; exit 0; }
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL (set MODEL=...)"; exit 2; }
[[ -x "$BIN" ]] || { echo "binary not found: $BIN (build it with: bin/bun-engine fpga build)"; exit 2; }

use_fpga=0; BDF=""; live=--fpga
if [[ "$BACKEND" == mock ]]; then use_fpga=1; BDF=simulated; live=--fpga-mock
elif [[ "$BACKEND" != host && "$BACKEND" != gpu ]] && BDF="$(card_bdf)"; then
  drv="$(basename "$(readlink -f "/sys/bus/pci/devices/$BDF/driver" 2>/dev/null)" 2>/dev/null || true)"
  if [[ "$drv" == vfio-pci && -d "$FPGA_IMAGES" ]]; then use_fpga=1
  elif [[ "$BACKEND" == fpga ]]; then echo "FPGA requested but $BDF is bound to '${drv:-nothing}' (run scripts/setup_linux_fpga.sh) or $FPGA_IMAGES is missing"; exit 2; fi
elif [[ "$BACKEND" == fpga ]]; then echo "FPGA requested but no 1172:E003 device found"; exit 2; fi
use_gpu_only=0
# BACKEND=gpu: host + GPU, boards ignored (test the GPU first, add the boards later with BACKEND=auto GPU=1 / CARDS=N)
if (( ! use_fpga )) && { [[ "$BACKEND" == gpu ]] || (( GPU )); }; then use_gpu_only=1; fi

args=(--model "$MODEL" --host "$HOST" --port "$PORT" --alias "$ALIAS" --n-ctx "$CTX" --threads "$THREADS"
      --threads-prefill "$PREFILL_THREADS" --spec-ngram "$SPEC_K" --reasoning-effort "$EFFORT"
      --cache-dir "$ROOT/runs/server-cache" --cache-max-gb "$CACHE_GB" --priority "$PRIORITY")
help="$("$BIN" --help 2>&1 || true)"
# the key goes to the server in the environment: arguments are in the process list for every user of the PC
if [[ -n "$API_KEY" ]]; then
  if [[ "$help" == *BUN_ENGINE_API_KEY* ]]; then export BUN_ENGINE_API_KEY="$API_KEY"
  else
    echo "note: $BIN is older and takes the key as an argument only, which the process list shows. Rebuild: bin/bun-engine fpga build"
    args+=(--api-key "$API_KEY")
  fi
fi
# which experts are used on this PC: "bin/bun-engine fpga pack" puts those on the board
if [[ "$help" == *--expert-counts* ]]; then args+=(--expert-counts "${EXPERT_COUNTS:-$ROOT/runs/oracle/hotness_own.json}"); fi
export GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.malloc.hugetlb=1}"  # large tables in 2 MB pages (glibc 2.35 or newer, ignored before)
if (( use_fpga )); then
  if (( GPU )); then args+=(--gpu --gpu-weight "$GPU_WEIGHT"); fi
  if (( CARDS > 1 || GPU )); then args+=("$live" --fpga-cards "$CARDS" --fpga-images "$FPGA_IMAGES" --fpga-moe-host-share 0 --fpga-chunks 32 --fpga-prefill off)
  else args+=("$live" --fpga-images "$FPGA_IMAGES" --fpga-moe-host-share 4 --fpga-chunks 32 --fpga-prefill auto); fi
  # what "bin/bun-engine fpga pack / tune" found for this PC, one argument per line; later options win
  if [[ -f "$FPGA_IMAGES/server.args" ]]; then mapfile -t fitted < "$FPGA_IMAGES/server.args"; args+=("${fitted[@]/#@/$FPGA_IMAGES}"); fi
fi
(( use_gpu_only )) && args+=(--gpu --gpu-share "${GPU_SHARE:-auto}")
# shellcheck disable=SC2206
[[ -n "$EXTRA_ARGS" ]] && args+=($EXTRA_ARGS)

pre=()
if [[ "$NUMA" == auto && $use_fpga == 1 ]] && command -v numactl >/dev/null; then
  node="$(cat "/sys/bus/pci/devices/$BDF/numa_node" 2>/dev/null || echo -1)"
  (( node >= 0 )) && pre=(numactl --cpunodebind="$node" --membind="$node") && echo "NUMA: bound to node $node (card $BDF)"
fi
# engine threads spin: keep them out of deep C-states / frequency scaling (needs root, ignored otherwise)
command -v cpupower >/dev/null && cpupower frequency-set -g performance >/dev/null 2>&1 || true
ulimit -l unlimited 2>/dev/null || echo "note: RLIMIT_MEMLOCK not raised, hot weights will not be pinned (see --no-lock-weights)"

echo "backend: $([[ $use_fpga == 1 ]] && echo "FPGA 1768 ($BDF)" || { [[ $use_gpu_only == 1 ]] && echo "host + GPU (share ${GPU_SHARE:-auto})" || echo host-only; })"
if [[ "$cmd" == fg ]]; then exec "${pre[@]}" "$BIN" "${args[@]}"; fi
LOG="$RUN/server-$(date +%Y%m%d-%H%M%S).log"
nohup "${pre[@]}" "$BIN" "${args[@]}" --log-file "$LOG" >/dev/null 2>&1 &
echo $! > "$STATE"
for _ in $(seq 1 600); do
  curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { echo "up: http://$HOST:$PORT/v1 (log $LOG)"; exit 0; }
  running || { echo "server exited; see $LOG"; exit 1; }
  sleep 1
done
echo "timeout waiting for /health; see $LOG"; exit 1
