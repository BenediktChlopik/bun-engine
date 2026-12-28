# 100 Aufgaben für mehr Token/s

> **Priorität: 3 Bit zuerst** ([Entscheidung 0008](decisions/0008-three-bit-first.md)). Aufgaben für Qwen4 als UD-IQ3_XXS und Muse (ternäres Hybrid) kommen vor Aufgaben für das ternäre Modell.

Ziel: Qwen4-35B-A3B auf RTX 2060 + GTX 1660 + bis zu 4 FPGA 1768 so schnell wie möglich, zuerst für **einen Chat**.

## Wo ist noch Luft?

Alle Werte sind Rechnungen aus `benchmarks/estimate_tps.py` und Bantams Profil einer GTX 1660 SUPER, keine Messungen auf diesem Aufbau.

| Grenze für eine RTX 2060, ein Token nach dem anderen | Token/s |
|---|---:|
| Heute mit Boards, Experten kostenlos, Übergaben bleiben | 36-42 |
| Auch die Übergaben kostenlos | 50 |
| Nur noch durch die Speicherbandbreite der GPU begrenzt (2,1 GB je Token bei 336 GB/s) | ca. 160 (theoretisch, nie ganz erreichbar) |

Der Abstand zwischen 50 und 160 kommt vor allem von rund 2.550 einzelnen Kernel-Starts je Token. **Die größte Reserve liegt also in der GPU-Software (Gruppe D), danach im Vorausraten (Gruppe C).** Die FPGAs sorgen dafür, dass Experten dabei nicht zum neuen Engpass werden.

## Regeln für jeden Agenten

1. Zuerst `AGENTS.md`, `docs/bantam.md` und `docs/muse.md` lesen. Eine Aufgabe, ein Branch `task/NNN-kurzname`. Nicht nach `main` pushen.
2. Nur die genannten Dateien ändern. Braucht es mehr, melden statt ausweiten.
3. „Gemessen“, „simuliert“ und „geschätzt“ immer trennen. Keine Zahl ohne Befehl oder Quelle, der oder die sie erzeugt.
4. Gleiche Token wie llama.cpp allein, bis auf fast gleich wahrscheinliche. Tempo durch schlechtere Antworten zählt nicht.
5. Ein negatives Ergebnis ist ein Ergebnis: Zahl, Grund, Empfehlung, fertig.
6. Keine Boards programmieren, keine Treiber installieren, nichts Großes herunterladen, ohne den Besitzer zu fragen.
7. Abgabe: höchstens 15 Zeilen mit Ergebnis, Beleg, geänderten Dateien und offenen Punkten.

**[HW]** = braucht den echten Rechner mit GPU oder Board. In der Cloud nicht lösbar.
**[Q]** = braucht Quartus Prime Pro (kostenpflichtig, 30 Tage Test).

## Reihenfolge und Abbruchpunkte

| Welle | Aufgaben | Weiter nur, wenn |
|---|---|---|
| 1 | 001-024 | 012 echte GPU-Zahlen liefert und 024 grün ist |
| 2 | 025-070 | je Gruppe: 030 (C), 044 (D) und 062 (E) zeigen, dass sich der Weg lohnt |
| 3 | 071-084 | 071 mindestens 10 % Gewinn für das ganze System erwartet |
| jederzeit | 085-100 | unabhängig, 097-100 am Ende jeder Welle |

Höchstens 8 bis 10 Agenten gleichzeitig: Viele Aufgaben berühren dieselben Dateien. Je Datei arbeitet immer nur einer.

## A. Messen und Grundlagen

- **001** Messprotokoll festlegen: Prompts, Kontextlängen (2K, 16K, 200K), Wiederholungen, Aufwärmen. Fertig, wenn `docs/benchmarking.md` steht und jeder Lauf mit einem Befehl wiederholbar ist. Nach: -
- **002** `benchmarks/bench_tps.py`: JSON-Ausgabe mit Commit, Optionen, GPU, Treiber, Median und Streuung. Fertig, wenn `dual_check.py` und `tune_check.py` weiter bestehen. Nach: 001
- **003** `bench_tps.py`: Annahmequote und Token je Schritt beim Vorausraten je Textart ausgeben. Fertig, wenn ein Test mit Ersatzserver die Zahlen prüft. Nach: 002
- **004** Zeit je Token zerlegen (GPU, Übergabe, Boards, Upload, Sampling), abschaltbar. Fertig, wenn die Summe höchstens 5 % von der Gesamtzeit abweicht. Nach: 002
- **005** `ggml_bun_engine.cpp`: Zeitstempel je Schicht für Kopieren, Warten, Rechnen als CSV. Fertig, wenn der Aufwand ausgeschaltet null ist. Nach: -
- **006** Skript, das Mainboard, PCIe-Breite und -Generation, NUMA, RAM-Takt und Kühlung prüft und Engpässe nennt. Fertig, wenn es ohne Root läuft. Nach: -
- **007** **[HW]** RTX 2060 allein messen, beide Engines, 16K und 256K. Fertig, wenn die JSON-Dateien vorliegen. Nach: 002
- **008** **[HW]** GTX 1660 allein messen, sonst wie 007. Nach: 002
- **009** **[HW]** Beide GPUs mit `tune` messen. Fertig, wenn `tune.json` vorliegt. Nach: 002
- **010** **[HW]** PCIe-Durchsatz und Latenz GPU↔RAM bei 8 KB, 72 KB und 1,2 MB messen. Nach: 006
- **011** **[HW]** Übergabezeit GPU→CPU→GPU je Schicht messen (im Modell 0,1-0,2 ms angenommen). Nach: 004
- **012** `estimate_tps.py` mit 007-011 neu eichen. Fertig, wenn das Modell die Messungen auf 10 % trifft oder die Lücke erklärt ist. Nach: 007-011

## B. UD-IQ3-Fehler beheben

- **013** Unabhängig prüfen, ob der Bitstream Zeilen mit 512 Spalten ablehnt (`tf_matrix_core.sv`, `row_bytes`). Fertig, wenn mit Zeilennummern bestätigt oder widerlegt. Nach: -
- **014** Drei Lösungen rechnen: vier Experten je Matrix, Auffüllen mit Nullen, `down` auf der CPU. Fertig, wenn Zeit und Speicher für 1-4 Boards verglichen sind. Nach: 013
- **015** Neues Speicherlayout festlegen: vier `down`-Matrizen nebeneinander zu 2048 Spalten. Fertig, wenn Adressformel und Beispiel in `docs/bantam.md` stehen. Nach: 014
- **016** `kquant_experts.cpp`: Upload auf das Layout aus 015 umbauen, mit Rücklesen. Nach: 015
- **017** `kquant_experts.cpp`: Rechnen auf das Layout umbauen; gewählte Experten derselben Vierergruppe in einen Auftrag mit bis zu 4 Zeilen legen. Nach: 016
- **018** Gruppen so bilden, dass oft gemeinsam gewählte Experten zusammenliegen. Fertig, wenn der Gewinn gegen zufällige Gruppen aus Router-Statistiken berechnet ist. Nach: 017
- **019** CPU-Anteil der Zeilen (`cpu_rows`) an das Layout anpassen. Fertig, wenn alle Aufteilungen bitgleich sind. Nach: 017
- **020** `strict_act_rows` überall einschalten und den Schalter entfernen. Fertig, wenn `test_kquant_experts` grün ist. Nach: 019
- **021** Alle übrigen Regeln aus `S_DEC4` mit dem Simulator vergleichen und fehlende ergänzen. Fertig, wenn jede Regel einen Test hat, der abgelehnt wird. Nach: 013
- **022** `bantam_layers.py`, `cluster.py`: Kapazität prüfen und an das Layout anpassen. Fertig, wenn Python- und C++-Formel für 1-8 Boards gleich sind. Nach: 017
- **023** Warnungen und „Known issue“ aus Code und Doku entfernen, neue Schätzwerte eintragen. Nach: 020, 022
- **024** `cluster_check.py` in allen Modi laufen lassen. Fertig, wenn alle bestehen und die Logs abgelegt sind. Nach: 020, 022

## C. Vorausraten mit FPGAs

- **025** Ist-Stand dokumentieren: Welche Kombinationen aus Engine, `--dflash`, `--mtp`, `--experts misses` und Boards sind erlaubt, welche scheitern? Nach: -
- **026** Aus Router-Protokollen berechnen, wie viele verschiedene Experten 1, 2, 4 und 8 Token je Schicht brauchen. Nach: -
- **027** **[HW]** DFlash2-Annahmequote für Deutsch, Code und Bearbeiten bei `DFLASH_N` 1-7 messen, ohne Boards. Nach: 003
- **028** Dasselbe für MTP und `ngram-mod`, soweit ohne GPU möglich; sonst Messplan für 027 ergänzen. Nach: 003
- **029** Zeitmodell für Schritte mit 1-8 Token in `estimate_tps.py` aufnehmen (026-028). Nach: 012, 026, 027
- **030** Entscheidung: Lohnen sich Boards beim Vorausraten? Fertig, wenn eine Seite mit Ja/Nein je Aufbau vorliegt. Nach: 029
- **031** `patches/llama.cpp` am aktuellen Pin prüfen und den Boards-Weg im Simulator zum Laufen bringen. Nach: 024
- **032** `cluster.py`, `bin/bun-engine`: `--dflash` zusammen mit `--experts misses` erlauben und planen. Nach: 030, 031
- **033** Speicherplanung für DFlash2 plus Expertencache prüfen. Fertig, wenn der Plan bei 4 Kontextgrößen aufgeht. Nach: 032
- **034** Plugin: fehlende Experten mehrerer Token zu einem Auftrag je Experte sammeln (bis 4 Token kosten auf dem Board gleich viel). Nach: 017
- **035** Plugin: Boards sofort starten, sobald die Expertennummern feststehen, nicht erst beim Einsammeln. Nach: 031
- **036** `--miss-share` automatisch wählen: Boards rechnen, was sonst länger lädt. Nach: 034
- **037** Länge des Vorausratens laufend an die Annahmequote anpassen. Erst prüfen, was llama.cpp schon kann. Nach: 030
- **038** `ngram-mod` vor DFlash2 schalten und den Nutzen je Textart simulieren. Nach: 030
- **039** Test: Vorausraten mit 1, 2 und 4 simulierten Boards liefert dieselben Token wie ohne. Nach: 032, 034
- **040** `tune.py`: Kombinationen aus 032, 036-038 aufnehmen, mit Test. Nach: 039

## D. Weniger Kernel-Starts auf der GPU (größte Reserve)

- **041** Rechengraph eines Tokens ausgeben und alle Operationen je Schicht nach Art zählen. Fertig, wenn die rund 2.550 Starts zugeordnet sind. Nach: -
- **042** **[HW]** Zeit je Operationsart auf der RTX 2060 profilieren. Nach: 041
- **043** Prüfen, welche Zusammenfassungen llama.cpp für CUDA schon hat und welche hier nicht greifen. Mit Quellen und Commits. Nach: 041
- **044** Rangliste der zehn besten Zusammenfassungen nach erwarteter Ersparnis und Aufwand. Entscheidung über 045-054. Nach: 042, 043
- **045** Hyper-Connections (`hc_*`): Norm, `down`, `up` zu einem Kernel. Nach: 044
- **046** RMS-Norm plus Skalierung zu einem Kernel. Nach: 044
- **047** Delta-Net-Block: kleine Zwischenschritte zusammenfassen. Nach: 044
- **048** Router: Matrix, Top-8 und Softmax zu einem Kernel. Nach: 044
- **049** Shared Expert: Gate, Up, SwiGLU, Down zu einem Kernel. Nach: 044
- **050** Attention-Vorbereitung: Q/K-Norm und RoPE zusammenfassen. Nach: 044
- **051** Acht Experten einer Schicht in einem Kernel statt in mehreren rechnen. Nach: 044
- **052** Reine Umform- und Kopieroperationen finden und vermeiden. Nach: 041
- **053** Prüfen, ob CUDA-Graphen oder gebündelte Starts die Startkosten senken. Kleiner Einzeltest genügt. Nach: 042
- **054** **[HW]** Jede Zusammenfassung einzeln messen, nur behalten ab 1 % Gewinn. Nach: 045-053
- **055** Korrektheitstest: jeder neue Kernel gegen die Einzeloperationen, relative Abweichung unter 1e-5. Nach: 044
- **056** Änderungen als kleine, getrennte Patches gegen den festgelegten llama.cpp-Commit ablegen. Nach: 054, 055
- **057** Prüfen, welche Patches sich für llama.cpp selbst eignen. Nur Entwürfe, nichts einreichen. Nach: 056
- **058** ~~Andere Engines (Strata) vergleichen: Lizenz, Starts je Token, Messwerte auf 6-GB-Karten, Anschluss für das Plugin.~~ Erledigt: `bin/bun-engine strata` (MIT, unverändert, ohne Plugin). Offen: Messwerte auf RTX 2060 + GTX 1660.

## E. Expertencache und Verteilung

- **059** Router-Protokolle für Deutsch, Code und Chat sammeln: Format und Aufzeichnung. Nach: -
- **060** Trefferquote bei fester Rangliste, LRU, LFU und idealer Strategie simulieren. Nach: 059
- **061** Vorhersage: Welche Experten der nächsten Schicht folgen aus der jetzigen? Trefferquote angeben. Nach: 059
- **062** Entscheidung: Welche Strategie spart am meisten Nachladen? Nach: 060, 061
- **063** Beste Strategie aus 062 in der neueren Engine umsetzen, abschaltbar. Nach: 062
- **064** Vorausladen anhand von 061, nur wenn PCIe gerade frei ist. Nach: 062
- **065** Aufteilung der Schichten auf 2060 und 1660 nach Zeit statt nach Speicher planen (`cluster.py`). Nach: 012
- **066** Kontextspeicher: Kosten von `q4_0`, `q8_0`, `f16` in Tempo und Qualität bei 64K und 256K. Nach: 001
- **067** Prüfen, ob ein Teil des Kontextspeichers im RAM bei 256K lohnt, weil dann mehr Experten auf die GPU passen. Nach: 029
- **068** Gemischte Genauigkeit: häufige Experten IQ3, seltene kleiner. Nur Wirkung auf Cache und Qualität bewerten. Nach: 060
- **069** CPU-Rechnung von IQ3-Experten beschleunigen (AVX2, NUMA, Threads) und gegen llama.cpp messen. Nach: 002
- **070** CPU und Boards teilen sich fehlende Experten nach gemessener Zeit statt fester Quote. Nach: 036, 069

## F. Neuer Bitstream (nur nach Freigabe durch 071)

- **071** Rechnen, was 2-facher Q4_K-Durchsatz, höherer Takt oder ein 3-Bit-Rechenwerk für das ganze System bringt. Fertig mit Ja/Nein. Nach: 012, 030
- **072** Engpass des Q4_K-Rechenwerks bestimmen (heute 1 Speicherwort je Takt). Nach: 071
- **073** Entwurf: IQ3 direkt rechnen, dadurch rund 30 % weniger Speicherverkehr als mit Q4_K. Nach: 071. Für den neuen Kern erledigt, nur simuliert: `third_party/tritfabric/fpga/rtl/nc/nc_dec.sv`.
- **074** Platzbedarf für 072 und 073 gegen die freien Logikzellen abschätzen (66 % belegt). Nach: 072, 073
- **075** Entwurf: SwiGLU und `down` auf dem Board verketten, spart einen Weg über PCIe. Nach: 071
- **076** Entwurf: Regel der 32-Byte-Zeilen im Lader aufheben. Nach: 013
- **077** Rechenwerk aus 072 oder 073 in SystemVerilog mit Testbench. Nach: 074
- **078** Verkettung aus 075 mit Testbench. Nach: 074
- **079** Exaktes Rechenmodell in C++ für 077 und 078, Zufallstests bitgleich. Nach: 077, 078
- **080** **[Q]** Synthese und Zeitprüfung, Ziel mindestens 175 MHz. Nach: 079
- **081** **[Q]** Taktsteigerung: längste Pfade finden und aufteilen. Nach: 080
- **082** Plugin und Simulator um die neuen Befehle erweitern; alter Bitstream muss weiter laufen. Nach: 079
- **083** Notfallplan: Laden über JTAG, Rückkehr zum alten Bitstream, Temperaturgrenzen. Nach: 080
- **084** **[HW]** Neuen Bitstream auf einem Board prüfen, nur mit Zustimmung des Besitzers. Nach: 080, 082, 083

## G. Muse und große Modelle

- **085** **[HW]** Muse mit echter Datei auf zwei GPUs ohne Boards messen. Nach: 002
- **086** `dense_ffn.cpp`: CPU rechnet einen Teil der Zeilen parallel zu den Boards. Nach: -
- **087** `dense_ffn.cpp`: Restspalten auf der CPU statt mit Nullen aufgefüllt (spart bis zu 16 % Boardzeit). Nach: -
- **088** `muse.py`: `--dflash` planen und Nutzen rechnen, da 1-4 Token je Auftrag gleich lang dauern. Nach: 029
- **089** Kleinere Muse-Quants vergleichen, die ganz auf beide GPUs passen: Tempo gegen Qualität aus veröffentlichten Tests. Nach: -
- **090** Weitere MoE-Modelle suchen, die auf 2 GPUs + 4 Boards passen und besser oder schneller sind. Mit Quellen. Nach: -
- **091** Prüfen, was für das beste Modell aus 090 am Plugin geändert werden müsste. Nach: 090
- **092** **[HW]** Muse mit 1, 2 und 4 Boards messen. Nach: 085, 094

## H. Boards in Betrieb nehmen, prüfen, abschließen

- **093** **[HW]** Ein Board: Bitstream, VFIO, `fpga_gate_g4_verify --live`, Temperatur. Nach: 006
- **094** **[HW]** UD-IQ3 und Muse-Rechenweg auf einem echten Board gegen die Host-Rechnung prüfen. Nach: 024, 093
- **095** **[HW]** Schrittweise auf 2 und 4 Boards erweitern, Strom und Temperatur protokollieren. Nach: 094
- **096** Betriebsschutz: Bei Boardfehler oder Überhitzung sauber abbrechen, keine falschen Antworten. Test mit simuliertem Fehler. Nach: 024
- **097** Unabhängige Prüfung: Ergebnisse jeder Welle nachrechnen, ohne die Berichte vorher zu lesen. Nach: jede Welle
- **098** Qualitätsprüfung: Original gegen schnellste Einstellung, KL-Divergenz und echte Aufgaben. Nach: 040, 056
- **099** Alle Branches einer Welle zusammenführen, Konflikte lösen, vollständige Tests. Nach: 097
- **100** README und `estimate_tps.py` auf Messwerte umstellen und den Abstand zum Ziel neu bewerten: weitermachen, umplanen oder aufhören? Nach: 098, 099

## Wenn nur fünf Aufgaben gehen

1. **009** Messen, wie schnell die GPUs heute wirklich sind.
2. **027** Messen, wie oft DFlash2 richtig rät.
3. **013** Den UD-IQ3-Fehler unabhängig bestätigen.
4. **042** Messen, wo die GPU ihre Zeit verliert.
5. **058** Prüfen, ob eine andere Engine das Problem schon gelöst hat.
