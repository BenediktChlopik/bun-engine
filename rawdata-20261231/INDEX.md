# Rohdaten-Bundle 2026-12-31

Snapshot: 2026-12-31 13:15 CET — alle bun-engine-Logs und Messergebnisse der Cluster-Läufe vom 30./31.12.2026.
Vorgänger: logs/rawdata-20261229 (Issue #48, 27.–29.12.) und logs/rawdata-20261230 (Snapshot 30.12. ~04:05). Dieses Bundle enthält nur NEUES bzw. seitdem Verändertes.

| Ordner | Maschine | Inhalt |
|---|---|---|
| laptop-repo/ | Debian-Laptop 192.168.2.218 (RTX 2060) | runs/ ab 30.12.: Cluster-/Tune-/Build-Logs, pools.json + Backups, cli/, nighttests-20261230 (Nachttests), fieldtest, oracle, pool-tune, rusting-Tune-States |
| laptop-journal/ | Debian-Laptop | journalctl --user: bun-engine-cluster (30.–31.12.), bun-engine-pool (29.–30.12.) |
| nixos/ | NixOS-PC 192.168.2.133 (RTX 3060) | cluster-3card.log, runs/cli, runs/rusting (Tune-States), runs/fieldtest, build-3060-*.log, pool-pcs.json |
| tower/ | Unraid-Tower 192.168.2.100 (GTX 1660, Docker) | /mnt/cache/strata/bun-neu: qwen-abliterated.log, serve-8991-restart.log, tune-1660.log, qwen4-8991.log |
| tower-repo/ | Unraid-Tower | Pool-Repo runs/: rusting-Tune-States, serve-8991.log, build-1660-*.log, cli/ |
| laptop-HANDOVER.md / laptop-CHANGELOG.md / laptop-OFFEN.md | Debian-Laptop | Projekt-State zum Stand 30./31.12. |

## Dateitabelle

| Datei | Größe | Geändert |
|---|---|---|
| laptop-CHANGELOG.md | 1467 B | 2026-12-31 13:15 |
| laptop-HANDOVER.md | 1989 B | 2026-12-31 13:15 |
| laptop-journal/bun-engine-cluster.log | 111036 B | 2026-12-31 13:15 |
| laptop-journal/bun-engine-pool.log | 820700 B | 2026-12-31 13:15 |
| Datei | Größe | Geändert |
|---|---|---|
| laptop-CHANGELOG.md | 1467 B | 2026-12-31 13:15 |
| laptop-HANDOVER.md | 1989 B | 2026-12-31 13:15 |
| laptop-journal/bun-engine-cluster.log | 111036 B | 2026-12-31 13:15 |
| laptop-journal/bun-engine-pool.log | 820700 B | 2026-12-31 13:15 |
| laptop-OFFEN.md | 939 B | 2026-12-31 13:15 |
| laptop-repo/build-2060-1205.log | 515 B | 2026-12-31 13:15 |
| laptop-repo/build-2060-1412.log | 453 B | 2026-12-31 13:15 |
| laptop-repo/build-2060-1423.log | 295 B | 2026-12-31 13:15 |
| laptop-repo/build-2060-1427.log | 295 B | 2026-12-31 13:15 |
| laptop-repo/build-2060-u2.log | 507 B | 2026-12-31 13:15 |
| laptop-repo/cli/autostart.json | 97 B | 2026-12-31 13:15 |
| laptop-repo/cli/door.log | 3742 B | 2026-12-31 13:15 |
| laptop-repo/cli/job-download.log | 12955 B | 2026-12-31 13:15 |
| laptop-repo/cli/job-night.log | 1183 B | 2026-12-31 13:15 |
| laptop-repo/cli/job-work.log | 1016 B | 2026-12-31 13:15 |
| laptop-repo/cli/models-elsewhere.json | 117 B | 2026-12-31 13:15 |
| laptop-repo/cli/night.log | 12648 B | 2026-12-31 13:15 |
| laptop-repo/cli/pool.json | 328 B | 2026-12-31 13:15 |
| laptop-repo/cli/pool.log | 11112 B | 2026-12-31 13:15 |
| laptop-repo/cli/pool-qwen4-2060.log | 207 B | 2026-12-31 13:15 |
| laptop-repo/cli/pool.state.json | 380 B | 2026-12-31 13:15 |
| laptop-repo/cli/pool.state.json.speed | 109 B | 2026-12-31 13:15 |
| laptop-repo/cli/qwen.json | 524 B | 2026-12-31 13:15 |
| laptop-repo/cli/qwen.log | 1534 B | 2026-12-31 13:15 |
| laptop-repo/cli/terminal-3503599.json | 136 B | 2026-12-31 13:15 |
| laptop-repo/cli/web.json | 390 B | 2026-12-31 13:15 |
| laptop-repo/cluster-2060-3060.log | 5975 B | 2026-12-31 13:15 |
| laptop-repo/cluster-docker.json | 61 B | 2026-12-31 13:15 |
| laptop-repo/cluster-tune3.log | 729 B | 2026-12-31 13:15 |
| laptop-repo/cluster-tune.log | 13973 B | 2026-12-31 13:15 |
| laptop-repo/fieldtest/REPORT.md | 3355 B | 2026-12-31 13:15 |
| laptop-repo/fieldtest/state.json | 2444 B | 2026-12-31 13:15 |
| laptop-repo/nighttests-20261230/results.jsonl | 74950 B | 2026-12-31 13:15 |
| laptop-repo/nighttests-20261230/test.log | 1465673 B | 2026-12-31 13:15 |
| laptop-repo/oracle/hotness_even.json | 256430 B | 2026-12-31 13:15 |
| laptop-repo/pool-pcs.json | 154 B | 2026-12-31 13:15 |
| laptop-repo/pools.json | 2579 B | 2026-12-31 13:15 |
| laptop-repo/pools.json.bak-20261230 | 438 B | 2026-12-31 13:15 |
| laptop-repo/pools.json.bak-20261230-b | 960 B | 2026-12-31 13:15 |
| laptop-repo/pools.json.bak-20261231-120501 | 2583 B | 2026-12-31 13:15 |
| laptop-repo/pools.json.bak-before-2pc-test | 2624 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/1660.log | 4716 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/3060.log | 3989 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/best.json | 487 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/docker.json | 51 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/pcs.json | 63 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/qwen.log | 4203 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/run-0833.log | 346 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/run-300844.log | 402 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/run-301212.log | 341 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/run-301213.log | 4398 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/run-301238.log | 13396 B | 2026-12-31 13:15 |
| laptop-repo/pool-tune/state.json | 961 B | 2026-12-31 13:15 |
| laptop-repo/rusting/placed.json | 253 B | 2026-12-31 13:15 |
| laptop-repo/rusting/pool-tune.pid | 17 B | 2026-12-31 13:15 |
| laptop-repo/rusting/start-tuned-rtx-2060.sh | 301 B | 2026-12-31 13:15 |
| laptop-repo/rusting/start-tuned.sh | 301 B | 2026-12-31 13:15 |
| laptop-repo/rusting/start-tuned.sh.before | 398 B | 2026-12-31 13:15 |
| laptop-repo/rusting/tune.json | 11207 B | 2026-12-31 13:15 |
| laptop-repo/rusting/tune.log | 13783 B | 2026-12-31 13:15 |
| laptop-repo/rusting/tune-state.json | 8251 B | 2026-12-31 13:15 |
| laptop-repo/rusting/tune-told.json | 872 B | 2026-12-31 13:15 |
| laptop-repo/tune-2060-300837.log | 1513 B | 2026-12-31 13:15 |
| laptop-repo/tune-2060-p8-300918.log | 15355 B | 2026-12-31 13:15 |
| laptop-repo/tune-2060-resume-300853.log | 3350 B | 2026-12-31 13:15 |
| nixos/build-3060-1205.log | 301 B | 2026-12-31 13:15 |
| nixos/build-3060.log | 301 B | 2026-12-31 13:15 |
| nixos/build-3060-u2.log | 297 B | 2026-12-31 13:15 |
| nixos/cli/qwen.json | 521 B | 2026-12-31 13:15 |
| nixos/cli/qwen.log | 5862 B | 2026-12-31 13:15 |
| nixos/cli/terminal-101115.json | 133 B | 2026-12-31 13:15 |
| nixos/cli/terminal-101919.json | 133 B | 2026-12-31 13:15 |
| nixos/cli/terminal-105588.json | 133 B | 2026-12-31 13:15 |
| nixos/cli/terminal-11235.json | 131 B | 2026-12-31 13:15 |
| nixos/cli/terminal-39345.json | 131 B | 2026-12-31 13:15 |
| nixos/cli/terminal-39437.json | 132 B | 2026-12-31 13:15 |
| nixos/cli/terminal-39928.json | 131 B | 2026-12-31 13:15 |
| nixos/cli/terminal-39982.json | 132 B | 2026-12-31 13:15 |
| nixos/cli/terminal-40218.json | 132 B | 2026-12-31 13:15 |
| nixos/cli/terminal-41846.json | 132 B | 2026-12-31 13:15 |
| nixos/cli/terminal-5774.json | 129 B | 2026-12-31 13:15 |
| nixos/cli/terminal-60472.json | 134 B | 2026-12-31 13:15 |
| nixos/cli/terminal-65091.json | 132 B | 2026-12-31 13:15 |
| nixos/cli/terminal-69530.json | 133 B | 2026-12-31 13:15 |
| nixos/cli/terminal-82074.json | 134 B | 2026-12-31 13:15 |
| nixos/cli/terminal-86027.json | 132 B | 2026-12-31 13:15 |
| nixos/cli/terminal-89868.json | 132 B | 2026-12-31 13:15 |
| nixos/cli/terminal-92099.json | 132 B | 2026-12-31 13:15 |
| nixos/cli/terminal-92944.json | 132 B | 2026-12-31 13:15 |
| nixos/cli/terminal-93817.json | 134 B | 2026-12-31 13:15 |
| nixos/cli/terminal-94283.json | 134 B | 2026-12-31 13:15 |
| nixos/cli/terminal-98252.json | 131 B | 2026-12-31 13:15 |
| nixos/cluster-3card.log | 5109 B | 2026-12-31 13:15 |
| nixos/fieldtest/REPORT.md | 4016 B | 2026-12-31 13:15 |
| nixos/fieldtest/state.json | 2992 B | 2026-12-31 13:15 |
| nixos/pool-pcs.json | 40 B | 2026-12-31 13:15 |
| nixos/rusting/engine-start2.log | 3368 B | 2026-12-31 13:15 |
| nixos/rusting/engine-start.log | 3617 B | 2026-12-31 13:15 |
| nixos/rusting/placed.json | 173 B | 2026-12-31 13:15 |
| nixos/rusting/pool-tune.pid | 12 B | 2026-12-31 13:15 |
| nixos/rusting/serve-8080.log | 7905 B | 2026-12-31 13:15 |
| nixos/rusting/serve-restart.log | 4482 B | 2026-12-31 13:15 |
| nixos/rusting/start-tuned-rtx-3060.sh | 436 B | 2026-12-31 13:15 |
| nixos/rusting/start-tuned.sh | 436 B | 2026-12-31 13:15 |
| nixos/rusting/start-tuned.sh.bak_par2_20261229 | 439 B | 2026-12-31 13:15 |
| nixos/rusting/start-tuned.sh.before | 356 B | 2026-12-31 13:15 |
| nixos/rusting/tune-cache/rusting_strata/profile-qwen4exp-40x256-912.f32 | 41984 B | 2026-12-31 13:15 |
| nixos/rusting/tune.json | 13765 B | 2026-12-31 13:15 |
| nixos/rusting/tune.log | 15383 B | 2026-12-31 13:15 |
| nixos/rusting/tune-state.json | 10654 B | 2026-12-31 13:15 |
| nixos/rusting/tune-told.json | 860 B | 2026-12-31 13:15 |
| tower/qwen4-8991.log | 2575 B | 2026-12-31 13:15 |
| tower/qwen-abliterated.log | 263579 B | 2026-12-31 13:15 |
| tower-repo/build-1660.log | 265 B | 2026-12-31 13:15 |
| tower-repo/build-1660-u2.log | 265 B | 2026-12-31 13:15 |
| tower-repo/cli/qwen.json | 258 B | 2026-12-31 13:15 |
| tower-repo/cli/qwen.log | 42622 B | 2026-12-31 13:15 |
| tower-repo/cli/terminal-169146.json | 135 B | 2026-12-31 13:15 |
| tower-repo/cli/terminal-169312.json | 135 B | 2026-12-31 13:15 |
| tower-repo/cli/terminal-171169.json | 135 B | 2026-12-31 13:15 |
| tower-repo/cli/terminal-178136.json | 137 B | 2026-12-31 13:15 |
| tower-repo/cli/terminal-178619.json | 135 B | 2026-12-31 13:15 |
| tower-repo/cli/terminal-179043.json | 136 B | 2026-12-31 13:15 |
| tower-repo/cli/terminal-182545.json | 136 B | 2026-12-31 13:15 |
| tower-repo/cli/terminal-190557.json | 134 B | 2026-12-31 13:15 |
| tower-repo/fieldtest/REPORT.md | 3993 B | 2026-12-31 13:35 |
| tower-repo/fieldtest/state.json | 2944 B | 2026-12-31 13:35 |
| tower-repo/rusting/pool-tune.pid | 16 B | 2026-12-31 13:15 |
| tower-repo/rusting/serve-8991.log | 57893 B | 2026-12-31 13:15 |
| tower-repo/rusting/start-tuned-gtx-1660.sh | 351 B | 2026-12-31 13:15 |
| tower-repo/rusting/start-tuned.sh | 351 B | 2026-12-31 13:15 |
| tower-repo/rusting/start-tuned.sh.before | 310 B | 2026-12-31 13:15 |
| tower-repo/rusting/tune.json | 11427 B | 2026-12-31 13:15 |
| tower-repo/rusting/tune.log | 13790 B | 2026-12-31 13:15 |
| tower-repo/rusting/tune-state.json | 8597 B | 2026-12-31 13:15 |
| tower-repo/rusting/tune-told.json | 783 B | 2026-12-31 13:15 |
| tower/serve-8991-restart.log | 15518 B | 2026-12-31 13:15 |
| tower/tune-1660.log | 7393 B | 2026-12-31 13:15 |

## Nachtrag: nach dem Snapshot (31.12., bis 17:11 CET)

Aus dem ZIP-Export des 2060-Rechners. LAN-IP-Adressen und der Hostname im Journal sind maskiert.

| Datei | Größe | Inhalt |
|---|---|---|
| laptop-repo/idletest/REPORT-pool.md | 3960 B | Idle-Test 3-Karten-Pool, Report |
| laptop-repo/idletest/REPORT-pool.json | 419560 B | Idle-Test, Messreihe |
| laptop-journal/bun-engine-pool-20261231-pm.log | 264533 B | journalctl --user -u bun-engine-pool ab 16:00 (Start und erste Anfragen des 3-Karten-Pools) |
