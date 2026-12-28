# Benchmark-Artefakt: qwen4-slow auf Unraid Tower (GTX 1660)

Stand: 27.12.2026. Ziel: ≥15 tok/s Decode bei 256K-Kontext. **Beide Profile erreicht.**

## System
- Unraid "Tower" (192.168.2.100), Linux 6.18.38-Unraid, AMD Ryzen 5 2600 (6C/12T),
  31 GiB RAM + 15 GiB Swap, /mnt/cache = 466 G SATA-SSD.
- GPU: NVIDIA GeForce GTX 1660 (6144 MiB, sm_75/Turing), Driver 615.78.08, CUDA UMD 13.4.
- Container `strata-qwen4` (nvidia/cuda:12.4.1-devel-ubuntu22.04, `--gpus all`,
  Volumes /mnt/cache/strata→/strata, /mnt/cache/models→/models).
- Strata-Terminal 0.2.44 (Build 0.1.96, python 3.12.15), Engine "Qwen4-35B-A3B 0.1.94
  (linux-x86_64-cuda-cuda13)", signiert, 638 MB.
- Modelle: `Qwen4-35B-A3B-Balanced.strata` (22.64 GB), `Qwen4-35B-A3B-Compact.strata`
  (11.49 GB), `Qwen4-35B-A3B-PLE-Q4.gguf` (11.52 GB, sha256 2d98fe1c…),
  `Qwen4-35B-A3B-MTP.strata` (375 MB). Kontext 262144, PLE q4, vision off.
- Messwerkzeug: `/strata/bench_strata.py` (SSE-Streaming; Rate aus `usage.completion_tokens`;
  `reasoning_content`-Chunks werden mitgezählt), aufgerufen via `benchmarks/gtx1660-strata/run.sh`.

## Ergebnisse (256 Completion-Tokens, warmup + 2 Reps)

### Profil `balanced` — via `./benchmarks/gtx1660-strata/run.sh --profile balanced --tokens 256`
| Run | DECODE_TOK_S | TTFT_S | WALL_S |
|-----|--------------|--------|--------|
| 1   | **16.24**    | 0.40   | 16.16  |
| 2   | **17.40**    | 0.24   | 14.95  |

→ Ziel ≥15 tok/s erreicht. Engine-Log meldet konsistent ~18.1 tok/s; frühere/Läufe mit
MTP aus: 16.0–18.1 tok/s. Prefill (kalt, 5.6K-Prompt): 124.4 tok/s; 22.5K-Prompt: 124.1 tok/s (181 s).

### Profil `compact` — via `./benchmarks/gtx1660-strata/run.sh --profile compact --tokens 256`
| Run | DECODE_TOK_S | TTFT_S | WALL_S |
|-----|--------------|--------|--------|
| 1   | **21.42**    | 1.47   | 13.42  |
| 2   | **25.05**    | 0.16   | 10.38  |

→ Ziel ≥15 tok/s erreicht. Frühere Compact-Läufe: 24.6–26.6 tok/s (MTP an), 23.6–25.7 (MTP aus);
Prefill 134.9 tok/s. RAM-Bedarf compact ~19 Gi vs. balanced ~25 Gi.

**Hinweis Reproduktion:** Der Launch-Schritt von `run.sh` scheiterte zunächst an einem
transienten Docker-Daemon-Fehler (`/run/user/0`-Cleanup-Race durch logind + Zombie-Falle im
Container-Init) — Root-Cause + Workaround (Watchdog) in Issue-Entwurf 4. Mit aktivem
`/run/user/0`-Watchdog läuft `run.sh` end-to-end (dieser Lauf: Launch-Versuch 1, voller
Ablauf bis Cleanup). Vor dem Start ggf. Watchdog setzen:
`nohup bash -c 'while true; do mkdir -p /run/user/0; chmod 700 /run/user/0; sleep 2; done' >/dev/null 2>&1 &`

## Komplette Engine-Matrix (27.12., alle 256K ctx, GTX 1660, 6 GB)

| Engine / Modell | MTP | Decode tok/s | Prefill tok/s (kalt) | TTFT warm | RAM | VRAM |
|---|---|---|---|---|---|---|
| Strata 0.2.44 + Balanced.strata | an | 16.0–18.1 | 124.4 | 0.25 s | 25 Gi | 5.3 Gi |
| Strata 0.2.44 + Balanced.strata | aus | 16.0–18.1 | 124.0 | — | 25 Gi | 5.3 Gi |
| Strata 0.2.44 + Compact.strata | an | 21.1–26.6 | 134.9 | 0.17 s | 19 Gi | 5.3 Gi |
| Strata 0.2.44 + Compact.strata | aus | 23.6–25.7 | 134.9 | — | 19 Gi | 5.3 Gi |
| bun strata.py + UD-IQ3_XXS (GGUF) | an/aus | ~32–34 | ~137 | 0.10 s | 22 Gi | 5174 Mi |
| RustingStrata 1.9.0 + UD-IQ3_XXS | an | 30–32 | 343–366 | 0.10–0.16 s | 7.7 Gi | 5.4 Gi |
| RustingStrata 1.9.0 + UD-IQ3_XXS | aus | 28–32 | 343–366 | 0.14–0.17 s | 7.7 Gi | 5.4 Gi |

Beobachtungen: Alle Engines > 15 tok/s. RustingStrata = Speed-Champion (Dekode ~2×, Prefill
~3× gegenüber Strata-Terminal, RAM ~3× niedriger). MTP bringt bei Balanced/Compact +1–2 tok/s,
bei RustingStrata vernachlässigbar. Expert-Cache-Hit 93–100 %, KV-Streaming-Treffer 98–99.75 %.
RustingStrata 256K auf 6 GB erfordert `--kv q8 --kv-host all --chunk 512` (KV 2720 MB für
262144 Tokens; weights+state 3466 MB).

## Reproduktion
```bash
# auf dem Tower (Container strata-qwen4 muss laufen, Strata-Packs auf USB-Backup):
cd /mnt/cache/strata/bun-engine
./benchmarks/gtx1660-strata/run.sh --profile balanced --tokens 256   # holt Packs von USB, startet Server (Port 8992),
                                                  # misst, stoppt Server, legt Packs zurück
./benchmarks/gtx1660-strata/run.sh --profile compact  --tokens 256
# Output-Log: benchmarks/gtx1660-strata/qwen4-slow-gtx1660.log
# JSON:       /strata/logs/bench_artifact_<profil>.json
```

## Offene Punkte / Auffälligkeiten
1. **Docker-Daemon-Fehler (transient) — ROOT CAUSE GEFUNDEN:** `docker exec -d` aus Skripten
   schlägt gelegentlich fehl (`exec: "python3" … not found` bzw. `open /run/user/0/runc-process…:
   no such file or directory`). Ursache: logind räumt `/run/user/0` auf, wenn die letzte SSH-Session
   endet → runc-Exec-Zustandsdatei fehlt. **Workaround (funktioniert):** Watchdog
   `while true; do mkdir -p /run/user/0; chmod 700 /run/user/0; sleep 2; done` — darauf läuft
   `run.sh --profile compact` end-to-end (21.42/25.05 tok/s). Details: Issue-Entwurf 4.
2. **Zombie-Falle:** Container-Init `sleep infinity` reapt keine Waisen → getötete Strata-Server
   werden Zombies → `strata: The running server could not be stopped: lost host child is still
   present` blockiert den nächsten Launch. Workaround: `docker restart strata-qwen4`
   (Zombies weg) oder `tini`/`dumb-init` als Container-Init.
3. MTP-Nutzen gering bei Balanced/Compact (+1–2 tok/s); bei RustingStrata vernachlässigbar
   (Suffix-Drafts nur ~1/11 akzeptiert). Decision: MTP an (stabiler als aus).
4. 256K-Vollauf (~35 min Prefill) nicht getestet; 22.5K-Prompt verifiziert (181 s bei Balanced).
5. Disk: /mnt/cache 92–95 % — Strata-Packs (34.5 G) + bun-Prep (18 G) liegen auf
   /mnt/usb-drive/strata-backup/ und werden von run.sh bei Bedarf zurückgeholt.