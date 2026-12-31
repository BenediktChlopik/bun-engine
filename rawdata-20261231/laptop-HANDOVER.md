# HANDOVER — bun-engine Updates (30.12.2026)

## Status: ERLEDIGT (Update #3; GitHub-Key auf Unraid offen, s. OFFEN)

## Update #1 (heute früh)
- Debian d738a5c → 88553c8; Unraid c15f388 → 88553c8 (bundle); `rustingstrata 1.9.1` gebaut + per binaries.py verteilt.

## Update #2
- Skill `bun-engine-update`: Build-Schritt (Abschnitt 2) + Bundle-Pitfall + Maschinen-Stand ergänzt.
- Debian d9fb2ef → 6e491d8; Unraid beide Repos → 6e491d8 (bundle). Build Exit 0, Key/SHA unverändert.

## Update #3 (aktuell)
1. **Debian** `~/src/bun-engine`: 6e491d8 → **8b1387e** (fetch + ff-only, Commit "web page dark by default #82"). Submodul-Pins unverändert.
2. **Unraid 100** beide Repos (`/mnt/user/strata/bun-engine`, `/mnt/cache/strata/bun-neu/repo`): 6e491d8 → **8b1387e** per git bundle über SSH. Bundles gelöscht.
3. **Build**: `bin/bun-engine rusting build` Exit 0. Key `2844e6d0…`/SHA `4a2315d4fa297994…` unverändert (keine Pin-Änderung, nur web/scripts) → Unraid besitzt Version bereits, keine Neuveteilung nötig.
4. Hinweis: Build-Meldung "me@laptop:bun-engine does not answer through SSH" — `pool-pcs.json` enthält Selbstreferenz `me@laptop` (Tailscale-Host 100.84.44.49, sshd lokal aktiv, aber SSH-Verbindung refused). Harmlos; Eintrag nicht entfernt (Löschen nur nach Rückfrage/Prüfer).

## Belege
- Alle drei Repos `git log -1` = 8b1387e.
- Unraid: SHA256 `4a2315d4fa297994` == lokal; `rustingstrata --version` = 1.9.1.

## Offene Punkte
- Unraid-GitHub-Key `/root/.ssh/id_ed25519` muss Nutzer bei GitHub hinterlegen (dann direktes `git pull`).
- Prüfer-Urteil ausstehend (a2a_call 'pruefer' in Session nicht verfügbar; OFFEN.md).
- Unraid-Pool-Repo lokale Modifikationen (llama.cpp-Submodule `M`, Untracked `bench/`) nicht angefasst.
- `~/src/bun-neu-clone` (Duplikat) + `me@laptop`-Eintrag in pool-pcs.json — Aufräumen nur nach Rückfrage.

## Nächster Schritt
Kein technischer Schritt offen. Optional: Nutzer hinterlegt Unraid-Key bei GitHub.
