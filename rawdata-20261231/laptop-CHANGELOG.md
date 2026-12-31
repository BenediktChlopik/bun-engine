# CHANGELOG

## 30.12.2026 — bun-engine Update
- Debian `~/src/bun-engine`: d738a5c → 88553c8 (fetch + ff-only).
- Unraid 100 (`/mnt/user/strata/bun-engine` + Pool-Repo `/mnt/cache/strata/bun-neu/repo`): c15f388 → 88553c8 per git bundle über SSH (GitHub-Key dort noch nicht bei GitHub hinterlegt).
- `rustingstrata 1.9.1` gebaut (Key 2844e6d0…, SHA 4a2315d4…) und automatisch per binaries.py an Unraid verteilt; SHA + --version verifiziert.
- PLAN.md/HANDOVER.md neu, OFFEN.md ergänzt (Prüfer nicht erreichbar, GitHub-Key ausstehend).

## 30.12.2026 — bun-engine Update #2
- Skill `bun-engine-update`: Build-Schritt (Abschnitt 2) + Unraid-Bundle-Pitfall + Maschinen-Stand aktualisiert.
- Debian `~/src/bun-engine`: d9fb2ef → 6e491d8 (fetch + ff-only).
- Unraid 100 beide Repos (88553c8 bzw. d9fb2ef → 6e491d8) per git bundle über SSH.
- `rustingstrata build` Exit 0; Key/SHA unverändert (2844e6d0… / 4a2315d4…) → keine Neuveteilung; remote SHA + --version (1.9.1) verifiziert.

## 30.12.2026 — bun-engine Update #3
- Debian `~/src/bun-engine`: 6e491d8 → 8b1387e (fetch + ff-only, "web page dark by default #82").
- Unraid 100 beide Repos: 6e491d8 → 8b1387e per git bundle über SSH.
- Build Exit 0; Key/SHA unverändert (2844e6d0… / 4a2315d4…) → keine Neuveteilung; remote SHA + `rustingstrata --version` 1.9.1 verifiziert.
- Harmlose Build-Warnung: `me@laptop` Selbstreferenz in pool-pcs.json (SSH refused) — Eintrag bleibt.
