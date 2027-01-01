#!/usr/bin/env bash
# benchmarks/gtx1660-strata/run.sh — reproduzierbarer tok/s-Benchmark fuer die Strata-Profile 'balanced'/'compact'
# auf der Unraid-Karte (GTX 1660, 6 GB), 256K-Fenster, PLE-Q4, MTP an (Standard).
#
# Aufruf (auf dem Server, im Repo-Wurzelverzeichnis):
#   ./benchmarks/gtx1660-strata/run.sh --profile balanced --tokens 256
#   ./benchmarks/gtx1660-strata/run.sh --profile compact  --tokens 256 [--reps 2] [--port 8992] [--mtp off] [--keep]
#
# Ablauf: Pack-Dateien bei Bedarf von /mnt/usb-drive/strata-backup zurueckholen ->
#         Strata-Server (Container strata-qwen4) mit Preset bench-<profile> starten ->
#         Key holen, /v1/models abwarten -> bench_strata.py laufen lassen ->
#         Ergebnis auf stdout + benchmarks/gtx1660-strata/qwen4-slow-gtx1660.log (ohne --keep: Server stoppen,
#         Packs wieder zuruecklegen).
#
# Voraussetzung: Container 'strata-qwen4' laeuft (nvidia/cuda:12.4.1-devel-ubuntu22.04,
# --gpus all, Volumes /mnt/cache/strata->/strata und /mnt/cache/models->/models),
# Strata-Terminal unter /strata/bin installiert (STRATA_DATA_DIR=/strata/data).
set -euo pipefail

PROFILE="" TOKENS=256 REPS=2 PORT=8992 MTP=on KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --tokens)  TOKENS="$2"; shift 2 ;;
    --reps)    REPS="$2"; shift 2 ;;
    --port)    PORT="$2"; shift 2 ;;
    --mtp)     MTP="$2"; shift 2 ;;
    --keep)    KEEP=1; shift ;;
    -h|--help) grep '^#' "$0" | head -20; exit 0 ;;
    *) echo "unbekannte Option: $1" >&2; exit 2 ;;
  esac
done
[ -n "$PROFILE" ] || { echo "--profile balanced|compact noetig" >&2; exit 2; }

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
LOG="$REPO/benchmarks/gtx1660-strata/qwen4-slow-gtx1660.log"
CONTAINER=strata-qwen4
MODELS=/mnt/cache/strata/models
BACKUP=/mnt/usb-drive/strata-backup
CTX=262144

case "$PROFILE" in
  balanced) PACK=Qwen4-35B-A3B-Balanced.strata; MODEL_ID=qwen4-35b-a3b-balanced ;;
  compact)  PACK=Qwen4-35B-A3B-Compact.strata;  MODEL_ID=qwen4-35b-a3b-compact ;;
  *) echo "Unbekanntes Profil: $PROFILE" >&2; exit 2 ;;
esac
PRESET="bench-$PROFILE"
KEYFILE=/strata/logs/.apikey-bench

say() { echo "[bench-run $PROFILE] $*"; }

# 1) noetige Dateien lokal haben (von USB zurueckholen, wenn sie dort liegen)
for f in "$PACK" Qwen4-35B-A3B-PLE-Q4.gguf Qwen4-35B-A3B-MTP.strata; do
  if [ ! -f "$MODELS/$f" ] && [ -f "$BACKUP/$f" ]; then
    say "hole $f von USB zurueck ..."
    mv "$BACKUP/$f" "$MODELS/$f"
  fi
done
[ -f "$MODELS/$PACK" ] || { echo "Pack $PACK weder in $MODELS noch in $BACKUP" >&2; exit 1; }

# 2) Strata-Server starten (laeuft im Container; Preset bench-<profile>)
# Vorab stoppen: ein bereits lauschender Server causes transienten Daemon-Fehler beim
# docker exec -d Launch (beobachtet 27.12.); --stop ist idempotent.
docker exec -e STRATA_DATA_DIR=/strata/data -e STRATA_BIN_DIR=/strata/bin "$CONTAINER" bash -c \
  "export PATH=/strata/bin:\$PATH; strata launch --stop --preset $PRESET" >/dev/null 2>&1 || true
sleep 3
say "starte Strata-Server (Port $PORT, ctx $CTX, mtp $MTP, ple q4) ..."
LAUNCH_CMD="export PATH=/strata/bin:\$PATH; strata launch --model-path /strata/models/$PACK --context $CTX --mtp $MTP --ple q4 --vision off --access lan --port $PORT --no-tui --yes --restart --save-preset $PRESET > /strata/logs/bench_launch_$PROFILE.log 2>&1"
for attempt in 1 2 3; do
  if docker exec -d -e STRATA_DATA_DIR=/strata/data -e STRATA_BIN_DIR=/strata/bin "$CONTAINER" bash -c "$LAUNCH_CMD"; then
    break
  fi
  say "Launch-Versuch $attempt fehlgeschlagen (transienter Daemon-Fehler?) — neuer Versuch in 10 s"
  sleep 10
  [ "$attempt" = "3" ] && { echo "Launch nach 3 Versuchen fehlgeschlagen" >&2; exit 1; }
done

# 3) Key holen + auf Listener warten (max ~30 min; kaltes Laden von 34 GB dauert)
say "warte auf Key + Listener ..."
KEY=""
for i in $(seq 1 180); do
  sleep 10
  KEY="$(docker exec -e STRATA_DATA_DIR=/strata/data -e STRATA_BIN_DIR=/strata/bin "$CONTAINER" bash -c \
    "export PATH=/strata/bin:\$PATH; strata launch --show-key --preset $PRESET 2>/dev/null" | grep -oE 'sk-strata-[A-Za-z0-9_-]+' | head -1 || true)"
  if [ -n "$KEY" ]; then
    printf '%s' "$KEY" | docker exec -i "$CONTAINER" bash -c "cat > $KEYFILE; chmod 600 $KEYFILE"
    CODE="$(docker exec "$CONTAINER" bash -c "curl -s -o /dev/null -w '%{http_code}' --max-time 10 -H \"Authorization: Bearer \$(cat $KEYFILE)\" http://127.0.0.1:$PORT/v1/models" || true)"
    if [ "$CODE" = "200" ]; then say "Listener bereit (Versuch $i)"; break; fi
  fi
  [ "$i" = "180" ] && { echo "Server nicht bereit nach 30 min" >&2; exit 1; }
done

# 4) Benchmark (stdout goes in den Output-Log des Aufrufers)
say "messe $TOKENS Tokens, $REPS Wiederholungen ..."
docker exec "$CONTAINER" bash -c "python3 /strata/bench_strata.py --url http://127.0.0.1:$PORT --model $MODEL_ID --api-key-file $KEYFILE --tokens $TOKENS --warmup --reps $REPS --json /strata/logs/bench_artifact_$PROFILE.json" 2>&1 | tee -a "$LOG"

# 5) Zusammenfassung aus dem JSON ziehen
say "Ergebnis:"
docker exec -i "$CONTAINER" bash -c "python3 - $PROFILE $TOKENS /strata/logs/bench_artifact_$PROFILE.json" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
profile, tokens, path = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.load(open(path))
runs = data if isinstance(data, list) else data.get("runs", [data])
for i, r in enumerate(runs, 1):
    dec = r.get("decode_tok_s") or r.get("tok_s") or r.get("dec_tok_s")
    print(f"PROFILE={profile} TOKENS={tokens} RUN={i} DECODE_TOK_S={dec} TTFT_S={r.get('ttft_s')} WALL_S={r.get('wall_s')}")
PY

# 6) Opraeumen (ohne --keep)
if [ "$KEEP" = "0" ]; then
  say "stoppe Server + lege $PACK zurueck ..."
  docker exec -e STRATA_DATA_DIR=/strata/data -e STRATA_BIN_DIR=/strata/bin "$CONTAINER" bash -c \
    "export PATH=/strata/bin:\$PATH; strata launch --stop --preset $PRESET" || true
  if [ -d "$BACKUP" ]; then mv "$MODELS/$PACK" "$BACKUP/$PACK" || true; fi
fi
say "fertig."