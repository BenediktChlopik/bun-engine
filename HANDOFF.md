# Knowledge Handoff

Stand: 29. Dezember 2026, 01:00 Uhr, `main` bei `6c8fd0a`. Für die nächste Sitzung oder Person, die hier weiterarbeitet. Regeln und Aufbau stehen in [AGENTS.md](AGENTS.md),
Bedienung und Messwerte in [README.md](README.md). Hier steht, was man daraus nicht sofort sieht.

**Seit diesem Stand dazugekommen (09:30 Uhr):** die RustingStrata-Patches 37 bis 48, darunter Chats über das Fenster hinaus (`--endless`), die Kontext-Diät (`start diet`) und Bilder auf zwei PCs. Keiner davon lief auf einer echten Karte. Es sind also 48 Patches, nicht 36. Was geprüft ist, steht in [RUSTING_PATCHES.md](RUSTING_PATCHES.md), neue Rohdaten liegen in [logs/2026-12-29](logs/2026-12-29/INDEX.md).

## In fünf Sätzen

- **Ziel:** Qwen4-35B-A3B (UD-IQ3_XXS) mit 256K-Fenster auf einer 6-GB-Karte (GTX 1660, RTX 2060) und 16 GB RAM: 30 tok/s schreiben, 300 lesen.
- **Standard-Engine ist RustingStrata 1.9.1** mit unseren 36 Patches, danach llama.cpp (`--llama`) und Strata (`--engine strata`).
- **RTX 2060:** Ziel laut einem Nutzer hinter einem langen Prompt erreicht (31 / 416 tok/s). **GTX 1660:** Schreiben ja (33-34), Lesen neuer Prompts nein (154, mit Strata).
- Wir selbst haben nie auf einer Karte gemessen. Alle echten Zahlen kommen von gredo11dev.
- Es ist kein Issue offen. Als Nächstes fehlen vor allem Messungen, nicht Code.

## Was gemessen ist

| Karte | Engine | schreibt | liest | Quelle |
|---|---|---:|---:|---|
| RTX 2060, 15,4 GB RAM | RustingStrata 1.9.1, Patches 01-24, getunt | 36 (31 hinter langem Prompt) | 275 (langer Prompt 416) | [#45](https://github.com/BenediktChlopik/bun-engine/issues/45) |
| GTX 1660, 31 GiB RAM | Strata, eigener Build, getunt | 33-34 | 154 | [#39](https://github.com/BenediktChlopik/bun-engine/issues/39) |
| GTX 1660, 31 GiB RAM | RustingStrata 1.9.0, ohne unsere Patches | 28-32 | 343-366, vielleicht teils aus dem Cache | #23, #30, #31 |

- Dieselbe Einstellung zweimal streut auf der RTX 2060 um 6 bis 8 %, mit 4 bis 5 GiB Swap in Gebrauch. Kleinere Gewinne sind nicht belegt.
- Patches 02, 12, 14 und 16 blieben dort an. „Kein Gewinn“ bei den anderen heißt nur: nicht über der Streuung.
- Die Karten-Vergleiche sind nicht 1:1: andere PCs, RAM-Mengen und Engine-Versionen.

## Was nie gelaufen ist

- **RustingStrata-Patches 25 bis 36** auf einer Karte. 30 bis 34 sind ohne Karte geprüft ([wie](RUSTING_PATCHES.md#what-was-checked)). 35, 36 und `cluster --rusting` kamen parallel aus einer anderen Sitzung und sind hier nicht nachgeprüft.
- **Muse auf RustingStrata**, laut README auch nicht mit einem kleinen Modell.
- **Der geänderte `rusting tune`** (`drafts_again`, `last_word` in `scripts/rusting_tune.py`): nur gelesen und auf Syntax geprüft.
- **llama.cpp `fb89eb95f8`:** 14 CUDA-Dateien kompilieren mit CUDA 13.1 (sm_75, sm_80), der IQ3-Kernel rechnet bitgleich. Der ganze Build wurde bei 183 von 219 Schritten abgebrochen, ohne Fehler bis dahin. Nicht gelinkt, nicht gestartet.
- **Strata-Patches 07 bis 09** (GTX 16): Wirkung auf der Karte nicht gemessen. Ebenso alles mit FPGA-Boards.

## Zuletzt erledigt (PR #47)

| Issue | Ergebnis | Wo |
|---|---|---|
| #46, 403 im LAN | Launcher gibt der Engine die eigenen Namen und Adressen mit. Am Server geprüft: vorher 403, nachher 200, fremder Name weiter 403 | `own_names`, `network` in `scripts/rusting.py` |
| #45, RTX 2060 | Zahlen im README. `measure rusting` nimmt das getunte Fenster statt 16.384 Tokens; das war wohl der Grund, warum `mtp 1` (40,2) schneller aussah als getunt (35,4) | `benchmarks/measure.py` |
| #43, Lesen „hängt“ | Kein Hänger: Die Engine meldet nur ganze Stücke. Die Anzeige läuft jetzt weiter, das Lesen ist gleich schnell | `patches/strata/10-reading-progress.patch` |
| #42, llama.cpp-Update | 03, 04 und 12 bis 15 von Hand angepasst, 16 automatisch | `patches/llama.cpp/` |

## Nächste Schritte, nach Nutzen

1. **`bin/bun-engine llama build`** auf einem PC mit CUDA: der erste ganze Build des neuen llama.cpp. Zurück geht es mit README, „Recorded versions“.
2. **RTX 2060, nach Leeren des Swaps:** `measure rusting --only tuned` und `measure rusting --only "mtp 1"`. Klärt, ob ein Entwurf wirklich schneller ist.
3. **GTX 1660 mit RustingStrata und unseren Patches:** `rusting build`, `rusting tune`, `rusting check`. Das ist die größte Lücke, denn diese Karte ist das Hauptziel.
4. **Patches 30 bis 34 auf einer Karte**, zuerst 34 (Denken wird nicht neu gelesen) mit einem Coding-Agenten.
5. **Laptop (2060) und Server (1660) zusammen:** `cluster --rusting` gegen „ein Server je PC, eine Adresse“ vergleichen.

## Wünsche des Besitzers

- Antworten auf Deutsch, kurz, Ergebnis zuerst (er liest am Handy).
- README bei jeder Änderung sofort mitziehen, committen und pushen. Erst danach testen oder bauen.
- Auf einem Branch arbeiten. Nach `main` erst, wenn er es sagt.
- Issues nur schließen, wenn sie bearbeitet sind. Kommentare auf Deutsch, mit klarer Angabe, was nicht geprüft ist.
- Am 29. Dezember sagte er während der Arbeit: Tuner nicht laufen lassen, keinen simulierten Server starten, nicht kompilieren. Vor solchen Läufen also fragen.
- RAM: je 16 GB auf Laptop (RTX 2060) und Server (GTX 1660), zusammen 32 GB.

## Fallen

- **Mehrere Sitzungen schreiben gleichzeitig nach `main`.** Vor jedem Commit und Merge `git fetch origin main`. Patchnummern stoßen zusammen, dann umnummerieren und bei Konflikten beide Seiten behalten.
- **Zahlen nur bei gleichem Fenster vergleichen.** Einstellungen für 256K legen das Fenster in den RAM und wirken bei 16K langsamer.
- **RustingStrata bleibt auf 1.9.1.** Der tägliche Job rührt es absichtlich nicht an.
- **llama.cpp blockiert beim Update?** `python3 scripts/update_engine.py llama.cpp --no-build` nennt den ersten Patch, der klemmt. Danach können weitere klemmen: Bei #42 waren es sechs, gemeldet war einer.
- **CUDA 12.0 aus Ubuntu reicht nicht:** `hc-fused.cu` bricht dort ab (`__bfloat1622float2`). Mit 13.1 geht es.
- **`tests/bantam/rusting_check.py` startet den Tuner** mit einer Ersatz-Engine. Wer das nicht will: `rusting run --dry-run` startet nichts.
- **`Q4_HOST=0.0.0.0` hat keinen Schlüssel und keine Verschlüsselung,** nur für vertraute Netze. Im Container kennt der Launcher deinen Namen nicht: `STRATA_ALLOWED_HOSTS=NAME`.
- **README ist rund 400 KB groß;** GitHub zeigt es nur bis 500 KB an.
- Lizenz: Die Zeile „Uses RustingStrata by Vasyl Trefilov.“ und `LICENSE-RustingStrata` bleiben in jeder Kopie.

## Aufräumen, wenn Zeit ist

Diese Branches stecken vollständig in `main` (geprüft am 29. Dezember) und können weg. Das Löschen auf GitHub scheiterte hier mit 403: `rustingstrata-engine`, `rustingstrata-1.9.1`, `rusting-three-cards`,
`rusting-keep-thinking`, `rusting-several-users`, `docs-readme-28-dec`, `docs-rusting-2060`, `docs-rusting-research`, `docs-papers-several-users`, `fix-issues-42-43-45-46`.

Recherche dazu: [drei kleine Karten](<reports/Qwen4 in RustingStrata on three small cards.md>), [1660 und 2060](<reports/RustingStrata schneller auf 1660 und 2060.md>).
