# Der größte Gewinn steckt im eigenen Code

Am meisten bringen Änderungen im eigenen Code und in den Voreinstellungen, nicht neue Paper oder andere Engines. Der einzige gemessene Gewinn kostet keinen Code: Auf dem Laptop bremst vermutlich eine alte Tuning-Datei das Lesen langer Prompts (416 statt 605 tok/s). Rechnerisch am größten ist ein fester Satz häufig genutzter Experten im RAM. Er hilft nur, wenn die SSD während eines Prompts wirklich gelesen wird. Das hat auf beiden PCs noch niemand gemessen.

**Wie sicher ist das?** Keiner der vorgeschlagenen Umbauten lief auf einer Karte. „Am Code geprüft“ heißt: am Quelltext nachgesehen. Alles andere hat nur ein Leser gelesen. Die Gewinne darf man nicht addieren.

## Zehn Änderungen, nach erwartetem Nutzen

**SSD** = Gewinn nur, wenn beim Prompt von der SSD gelesen wird. Engine-Dateien liegen in `third_party/rustingstrata/src/`.

| # | Was | Wo | Gewinn | Gleiche Antworten | Aufwand | Ohne Karte testbar |
|---|---|---|---|---|---|---|
| 1 | Alte Tuning-Datei erkennen und warnen. Heute gilt sie, egal wie alt sie ist; neue Vorgaben kommen nicht an (**am Code geprüft**) | `bin/bun-engine:1161`, `scripts/launchers/rusting_tune.py:210` | Lesen 416 → 605 tok/s, Schreiben dahinter 30,8 → 27,9; gemessen von gredo11dev, RTX 2060, je ein Start | ja, bis auf Rundung | klein | ja |
| 2 | **SSD:** Fester Satz häufiger Experten bleibt im RAM, der Rest wird wirklich freigegeben. `cold` ruft `MADV_DONTNEED` auf; das leert den Dateicache nicht, obwohl der Kommentar es sagt (**am Code geprüft**) | `weights.rs:1096`, `gpu_model/prefill.rs:1239` | schlimmster Fall mit SATA: 80 → 350 tok/s (geschätzt); sonst 0 | ja | mittel | ja, mit RAM-Grenze |
| 3 | **SSD:** Die richtigen Experten vorauslesen. Heute nur die 16 meistgenutzten der nächsten Schicht, während die frühe Kopie nach Nummer geht (**am Code geprüft**) | `gpu_model/prefill.rs:1212`, `:1723` | bis +35 % beim Lesen mit SATA, wenn je Stück 1 GB fehlt (geschätzt) | ja | klein | ja |
| 4 | RAM-Plan: das volle Fenster einrechnen und die RAM-Grenze eines Containers beachten | `scripts/launchers/rusting.py:624`, `:855` | verplant heute 0,4–1,5 GiB zu viel (geschätzt); tok/s offen | ja | klein | ja |
| 5 | Kleine Nebenanfragen sollen lange Chats nicht aus dem RAM drängen | `gpu_model.rs:5183` | etwa 4 Minuten je gerettetem Chat mit 100.000 Token (geschätzt) | ja | klein | ja |
| 6 | Auch den ersten Entwurf nur prüfen, wenn er wahrscheinlich stimmt | `gpu_model.rs:6821` | +3–5 % beim Schreiben (geschätzt) | ja | keiner zum Testen | nur die Antworten |
| 7 | Erstes Token vor dem Aufräumen senden. Heute kommt es erst, wenn der Puffer geschrumpft ist und die Experten zurück sind (**am Code geprüft**) | `gpu_model/prefill.rs:899` | 0,1–0,15 s je Anfrage, **mit SSD** 1–1,5 s (geschätzt) | ja | mittel | ja |
| 8 | Expertenstatistik je Chat führen und in Token statt in Tauschrunden zählen | `expert_cache.rs:1005`, `:1073` | +1–4 % beim Schreiben (geschätzt), kann auch schaden | ja | mittel | ja, mit aufgezeichneten Chats |
| 9 | Kartenplatz nach CPU-Kosten der Schichten verteilen, nicht gleichmäßig | `expert_cache.rs:318` | 0–2 % beim Schreiben (geschätzt) | ja | klein | teilweise |
| 10 | Messung und Warnung reparieren: Der Tuner urteilt am kurzen Prompt (15 % Streuung, langer: 1,2 %). Die Warnung „Platte fast voll“ erscheint mit Karte nie, weil `speed` überschrieben wird (**am Code geprüft**) | `scripts/launchers/tries.py`, `scripts/tools/hardware.py:134` | keine tok/s, aber kleine Gewinne werden sichtbar | ja | klein | ja |

**Zu Nr. 2:** Nur den Aufruf zu ersetzen reicht nicht. In einem kleinen Test ohne Engine und Karte wurde die ganze Datei jedes Mal neu gelesen (1.279 MB), ob mit `MADV_DONTNEED` oder ohne. Mit 80 % festem Satz waren es 255 MB. Die Idee steht schon in der README, ist aber nicht gebaut. PolyStrata schrieb damit [2 bis 48 % schneller](https://github.com/vecszn/polystrata/blob/87afe1f70f117a9c64854f31dcf02edc441970ec/docs/BACKENDS.md), allerdings mit anderem Modell und viel schnellerer Karte. Risiko: Ein ähnlicher RAM-Speicher in RustingStrata machte Prompts 1,4- bis 4-mal langsamer und wurde entfernt. Er nahm, was gerade kam, nicht die häufigsten Experten.

**Nur für `--model abliterated`:** Liegen dessen Hyper-Connections als BF16 vor, schriebe die GTX 1660 mit Q8_0 etwa 5–9 % schneller (geschätzt). Die Antworten ändern sich leicht. Erst den Dateikopf prüfen.

## Zuerst messen: Liest die SSD mit?

Davon hängen Nr. 2 und 3 ganz ab, Nr. 7 zum größten Teil. Auf beiden PCs im zweiten Terminal:

```bash
vmstat 1
```

Im ersten Terminal, bei laufendem Server:

```bash
bin/bun-engine bench rusting --fill 60000
```

Nur die zweite Hälfte des Lesens zählt, denn am Anfang füllt sich noch der RAM. Richtwerte für die Spalte `bi` (geschätzt):

- **Bis etwa 30.000:** wohl nur die n-Gramm-Tabelle; Nr. 2 und 3 entfallen.
- **Dauerhaft über 100.000** (100 MB/s): erst Nr. 3, dann Nr. 2 bauen.
- **`si` oder `so` nicht 0:** Der PC lagert aus. Programme schließen, neu messen.

Der Server muss dabei auf 16 GB begrenzt sein; seine alten Werte entstanden mit 31 GiB.

Dieser Start zeigt, wohin die Lesezeit geht. Er bremst selbst, also nur Anteile vergleichen:

```bash
bin/bun-engine stop rusting
bin/bun-engine start rusting --set STRATA_PF_PROF=1
bin/bun-engine logs rusting -f
```

## Heute ohne Code ausprobieren

Vor jedem Versuch `bin/bun-engine stop rusting`, danach `bin/bun-engine bench rusting --fill 22500`. Der Laptop schwankt um 6–8 %, also jeden Versuch mehrmals starten.

```bash
# Laptop: größere Stücke trotz alter Tuning-Datei
bin/bun-engine start rusting --set STRATA_CHUNK_MAX=4096

# Beide: auch den ersten Entwurf nur bei guter Aussicht prüfen
bin/bun-engine start rusting --mtp 1 --set STRATA_SPECFIT=1 --set STRATA_MTP_ADAPT=0

# Beide: Chats auf der SSD behalten (unverschlüsselt, bis 20 GB)
bin/bun-engine start rusting --shelf 20
```

- **Größere Stücke** lohnen sich bei langen Prompts. Kurze Texte schrieb derselbe Start mit 29,0 statt 36,0 tok/s; deshalb verwarf ihn der Tuner. Die GTX 1660 bleibt bei 2.048.
- **`--shelf`** ist gebaut, lief aber noch nie auf einer Karte.

## Andere Engines und Paper: wenig Neues

Einen Versuch wert ist nur llama.cpp: [`--moe-cache-fit` und `--moe-cache-host-mib`](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/docs/moe-cache.md) sind für zu wenig RAM gedacht, unser Starter nutzt sie nicht. Zahlen für 6 GB fehlen.

Angesehen und nicht lohnend:

- **[EStream](https://arxiv.org/pdf/2609.06551):** Die Kernideen hat RustingStrata schon; Rest 0–5 % beim Lesen (geschätzt).
- **[MoE-Prefill](https://arxiv.org/html/2605.02960v2):** für Server mit acht großen Karten.
- **[MoEpic](https://arxiv.org/html/2509.08342v1) und [PreScope](https://arxiv.org/html/2509.23638v1):** laden fehlende Experten über PCIe; hier rechnet die CPU sie schneller. PreScope braucht zudem Training.
- **[SGLang-Expertenpaket](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/):** 5–10 % weniger Zeit je SSD-Zugriff (geschätzt), kostet 14 GB Platte.
- **[Vec-LUT](https://arxiv.org/html/2512.06443v2) und [Intels Kernel](https://arxiv.org/html/2508.06753v2):** passen nicht zum Format IQ3.
- **[Neuer Prompt-Kernel in llama.cpp](https://github.com/ggml-org/llama.cpp/pull/34310):** nur für RTX 50.
- **[RustingStrata nach 1.9.1](https://github.com/RustingStudio/RustingStrata/compare/5090dc56...6204c2ed):** Der neue Expertenspeicher hat keine Messwerte, und 39 unserer 48 Patches berühren geänderte Dateien. Auf das nächste Release warten.
- **[Strata, `STRATA_IO_PF_STAGE`](https://github.com/Niko1221/strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/DETAILS.md):** mit 16 GB RAM 32,6 % langsamer (gemessen von Strata, RTX 3060).
- **IQ3-Experten als 4 Bit im RAM:** etwa +5 % auf dem Ryzen 5 2600 (geschätzt), braucht aber rund 2,4 GB RAM.

## Empfehlung

Erst `vmstat`, dann auf dem Laptop die größeren Stücke. Nr. 1, 4 und 10 kann man sofort bauen: Sie sind klein und ohne Karte prüfbar.

## Quellen

- **Notizen** in `research_notes/Neue Optimierungen für bun engine/`: `code_reading_ram_ssd.md` (Nr. 2, 3, 5, 7), `code_writing.md` (Nr. 6, 8, 9, BF16, IQ3 als 4 Bit), `launcher_defaults_logs.md` (Nr. 1, 4, 10), `engine_news.md` (andere Engines), `new_papers.md` (Paper).
- **Messwerte des Laptops:** `logs/2026-12-29/laptop/rusting-tune.log`, Zeilen 70 und 72.
- **Fester Satz im RAM (PolyStrata, RustingStrata):** `research_notes/rustingstrata_three_cards/02-gtx1660-rtx2060.md`, Einträge 28 und 31.
- **Lücken:** Paper und Webseiten wurden nur in Auszügen gelesen, PreScope, Vec-LUT und Intel nur im ersten Teil. Offene Pull Requests von RustingStrata nach dem 28. Dezember fehlen.
