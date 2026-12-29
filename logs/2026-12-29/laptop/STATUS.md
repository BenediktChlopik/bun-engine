# STATUS — bun-engine auf Debian-Laptop (RTX 2060)

Stand: 28.12.2026 ~15:5x

## Fakten
- Host: Debian-Laptop 192.168.2.218 (Nutzer-Host), RTX 2060 6GB, 15,4 GB RAM, User gredo11.
- Repo: ~/src/bun-engine @ 2fcb32f (origin/main), Submodule initialisiert (strata v0.2.44, llama.cpp a730967, bantam 5e0d78b, rustingstrata 5090dc5, tritfabric 226e6eb).
- Rust 1.101 (~/.cargo/bin, rustup), CUDA 13.1 (/usr/local/cuda), nvcc da.
- Modell: ~/bantam/models/unsloth/UD-IQ3_XXS (Shard1 16,4 GB + Shard2-Symlink auf engram-IQ4_NL).
- Q4_MODELS=/home/gredo11/bantam/models/unsloth MUSS gesetzt sein (Default zeigt ins Repo-Submodul!).

## Erledigt 28.12.
1. Repo auf 2fcb32f gebracht (lokal + Clone + Tower via Bundle; Tower-SSH zu GitHub defekt).
2. `rusting build` ERFOLGREICH: 4m48s, `built : runs/rusting/target/release/rustingstrata` (Log ~/bun-laptop/rusting-build.log).
3. llama-server Qwen4-fast :8899 (User-Modell auf diesem Laptop) Gestoppt — GPU frei (6/6144 MiB), Port frei.
4. `rusting tune --main 0` GESTARTET (PID via proc_c559934f2a04, Log ~/bun-laptop/rusting-tune.log):
   ~105 Versuche, jeder lädt Modell neu; Lauf 1 = File-Cache-Warmup.
   ⚠️ 3,9 GiB Swap belegt → Messwerte schwanken (swapoff/swapon braucht sudo-Passwort des Nutzers).

## Tune-Zwischenstand 28.12. ~16:1x (Versuch 6/105, ~193 min rest, Noise 8,3%)
- [2/105] as set up: writes 34.3, reads 218 tok/s <- best
- [4/105] prompts: up to 1024 tokens at once: writes 35.7, reads 314 tok/s <- best
- [5/105] prompts: up to 4096 tokens at once: writes 33.8, reads 360 tok/s
- ⚠️ 4,9 GiB Swap belegt (sudo braucht Passwort → kann nicht selbst leeren; Nutzer fragen, ob swapoff/swapon).

## Issue #43 (28.12.2026, GitHub BenediktChlopik/bun-engine)
https://github.com/BenediktChlopik/bun-engine/issues/43
- "~30s Verzögerung beim Prompt-Read (cached bleibt stuck)": Log
  `[strata] reading the prompt: cached 16,896 of 47,912 (fresh 31,016), t = 11/21/31 s`
  — Quelle: Bun-Build auf UNRAID (Strata), NICHT Rusting/Debian. Nutzer: Claude des Kollegen bearbeitet das Issue; keine Forks anfassen (nur bun-engine).

## Tune-Zwischenstand 28.12. ~16:2x (Versuch 19/105, ~157 min rest)
- best bisher: [12/105] SpecFit drafts: writes 43.0, reads 248 tok/s; [6/105] 512-Chunk-Puffer: 36.4/271.
- CPU-Varianten (7/16 Threads, Pinning) bisher schlechter als Default.

## ✅ TUNE FERTIG 28.12.2026 ~20:1x (105 Versuche, 4h 07m, Exit 0)
- **goal: 30 tok/s schreiben und 300 lesen: ERREICHT**
- best: writes 36.0, reads 275; hinter langem Prompt writes 30.8, liest Prompt mit 416 tok/s
  (Basis "as set up": writes 34.3, reads 218)
- Patches bleiben an: 02 12 14 16; immer an: 13 18; langsamer sonst: 20 21; kein Gewinn: 01 03 04-11 15 19 22-24
- Single-User-Start: `bin/bun-engine start rusting` → runs/rusting/start-tuned.sh
- Multi-User (8 Chats): `start rusting --users 8` → start-tuned-users.sh; alle Chats zusammen 129.1 tok/s
- Server-Modus (Versuch 84): 16,355-Token-Prompt @ 447 tok/s, erstes Wort 37 s; Folgeturn 2782 @ 349 tok/s, Cache 16,611
- `rusting check` läuft (proc_29e900241cdf, PID 636232)
- tune.json: runs/rusting/tune.json

## ✅ ALLE AUFGABEN ERLEDIGT (28.12. ~21:4x)
- Issues im Repo: #43 (Prompt-Read-Stall, Unraid), **#45** (RTX-2060 Tune+Measure-Ergebnisse), **#46** (Doku: Q4_HOST allein reicht nicht fürs LAN, 403)
- Server läuft: rustingstrata auf 0.0.0.0:8080, LAN-Test ✓ (192.168.2.218:8080, qwen4)
- Hermes: provider debian → :8080/qwen4, default qwen4, fast→debian/qwen4

## ✅ HERMES-INTEGRATION (final, 28.12. ~21:2x)
- Provider `debian` → http://127.0.0.1:8080/v1, Modell `qwen4` (Rusting/RTX 2060); `model.default=qwen4`, `model.base_url` umgestellt
- Delegation: fast→debian/qwen4, deep→unraid/qwen4-slow
- Provider `rusting` (127.0.0.1:8080/qwen4) zusätzlich vorhanden
- Endpoint-Test lokal ✓ (qwen4), LAN ✓ (192.168.2.218:8080)
- Hinweis: Qwen4-fast :8899 (llama-server) bleibt abgeschaltet; alter Provider-Eintrag ersetzt.

## ✅ FERTIG 28.12.2026 ~21:1x — Rusting auf Debian läuft + in Hermes integriert
- **Report 9/9** (runs/measure/rusting.md): tuned 35.4 | plain 35.9 | kv q4 28.2 | **mtp 1: 40.2 (best)** | ctx drafts 31.3 | fast 37.3 | fast+bridge 38.0 | mtp 4: 35.3 | mtp4+specfit 37.2 tok/s
- **Hermes-Integration:** Provider `rusting` (http://127.0.0.1:8080/v1, Modell `qwen4`) + Delegation `fast`→rusting/qwen4 (via `hermes config set`, Backup config.yaml.bak_20261228_204055). Haupt-Session bleibt debian/Qwen4-fast:8899 (alter Pfad, Modell abgeschaltet → Fallback unraid/qwen4-slow greift).
- **LAN-Zugriff:** Server mit `Q4_HOST=0.0.0.0` + `--allowed-hosts 192.168.2.218,localhost,127.0.0.1` (DNS-Rebinding-Schutz sonst 403). Getestet: /v1/models + chat/completions über 192.168.2.218:8080 ✓
- Start: `Q4_HOST=0.0.0.0 bin/bun-engine start rusting -- --allowed-hosts 192.168.2.218,localhost,127.0.0.1`
- Stop: `bin/bun-engine stop rusting`

## Nächste Schritte
- Tune abwarten; Zwischenstände aus ~/bun-laptop/rusting-tune.log ("best :", "goal :" Zeilen).
- Danach: `rusting check` (Gleichheit der Antworten) + `start rusting` (tuned Settings).
- Ergebnisse ggf. als Git-Issue/Kommentar (Repo-Konvention: Issues DE, Commits/PR EN; Token greedo11dev).
- Prüfer (a2a pruefer) war zuletzt nicht erreichbar (OFFEN ~/bun-neu/OFFEN.md #6) — bei Bedarf erneut.
