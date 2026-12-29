# Den Chat vorlesen, bevor jemand fragt

Am einfachsten vermeidet man den Stillstand, indem man das Denken behält (`preserve_thinking=true`, Vorgabe des Herstellers); dann füllt sich aber das Fenster schneller. Fällt das Denken weg, fanden wir weder in Strata noch in RustingStrata eine fertige Lösung. Für RustingStrata empfehlen wir drei Schritte. **Erstens** bleibt der Zustand am Ende der letzten echten Nutzernachricht fest gespeichert. **Zweitens** liest die Engine den gekürzten Chat vor, solange niemand fragt. Beides wird gerade gebaut und ist auf keiner Karte gemessen. **Drittens**, für später: das alte Denken nur verstecken, wie es das Paper PORTAL tut. Diese Näherung wurde auf Qwen4 für alte Werkzeugausgaben gemessen, nicht für Denken.

So sind die Belege gekennzeichnet: *gemessen* (von wem, worauf), *im Code gelesen*, *gefolgert* (von uns).

## Eine neue Nachricht ändert den Text weit vorne

Mit `preserve_thinking=False` druckt die Vorlage das Denken nur hinter der letzten Nutzernachricht. Werkzeugergebnisse zählen nicht als Nutzernachricht. Kommt eine neue, verschwindet also das Denken der ganzen Runde auf einmal (*im Code gelesen*, [Strata](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/terminal/tests/data/qwen4/encoding_qwen4.py#L198-L250)). Der laufende Zustand von Qwen4 hat es aber schon eingemischt. Deshalb muss die Engine ab der ersten geänderten Stelle neu lesen (*gefolgert*).

Der passende Speicherpunkt fehlt dann oft. Strata hält normalerweise sechs Punkte ([Code](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/program/generate.cpp#L1400)). Nach mehr als etwa fünf Werkzeugschritten ist der Punkt an der Nutzernachricht vermutlich verdrängt. In RustingStrata mit unserem Patch 31 passiert das nach etwa drei Schritten (beides *aus dem Code gefolgert*).

**Das Log aus Issue #48 beweist diese Ursache nicht.** *Gemessen* hat es gredo11dev mit Strata auf einer GTX 1660 mit 31 GiB RAM. Elfmal fiel ein Chat auf die ersten 16.896 Token zurück; das Lesen dauerte 115 bis 644 Sekunden, manchmal brach das Programm vorher ab. Alle elf Fälle stehen hinter der Zeile, die `preserve_thinking=False` meldet, keiner davor. Diese Zählung zeigt aber nicht, ob jeweils eine neue Nutzernachricht kam oder was wegfiel. Ein Programm, das seinen Chat selbst kürzt, sähe genauso aus. Davor lief zudem meist ein wiederholter Testprompt (`log_issue48.md`). Auf 16 GB RAM lassen sich die Zeiten nicht übertragen.

## Was andere schon haben

| Quelle | Was sie tut | Beleg |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/tools/server/server-context.cpp#L4880-L4910) | Speichert am Beginn der letzten Nutzernachricht und [unterscheidet sie von Werkzeugergebnissen](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/common/parsers/qwen3-coder.cpp#L61-L69) | im Code gelesen; Wirkung allein nicht gemessen |
| [Strata, `strata_prefix`](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/docs/RESEARCH_RUNS.md#L24-L45) | Hält einen gewählten Punkt fest | laut Strata-Doku auf einer P100 mit 64K-Dokument: 48,6 s → 0,35–0,53 s; nicht für unseren Fall |
| [Speculative Pre-Positioning](https://arxiv.org/html/2606.29565) | Liest den vorhersehbaren Teil der nächsten Anfrage in der Pause | von den Autoren gemessen, aber nur mit kurzen Einträgen |
| [StateTier](https://arxiv.org/html/2612.07603) | Fand: Zustände vom Ende einer Antwort wurden nie wiederverwendet, die vom Ende eines Prompts schon | von den Autoren gemessen (Qwen3.5, Nemotron) |
| [PORTAL](https://arxiv.org/html/2612.19499) | Versteckt alte Stellen, statt neu zu lesen | von den Autoren auf Qwen4-35B-A3B-FP8 gemessen |

Für das Vorlesen eines Chats ohne Denken fanden wir keine Engine. Offene Änderungen und Forks konnten wir nicht durchsuchen.

## Zuerst festhalten, dann vorlesen

**Schritt 1: der feste Punkt.** Endet eine Anfrage mit einer Nutzernachricht, speichert RustingStrata dort ohnehin den Zustand ([im Code gelesen](https://github.com/RustingStudio/RustingStrata/blob/5090dc56fc3c2c7c2618be8ec08003255ce6c7ca/src/gpu_model/prefill.rs#L618-L632)). Er darf nur nicht mehr verdrängt werden, bis die nächste echte Nutzernachricht kommt. Das kostet etwa 66 MB, passt also zu 16 GB RAM. Neu gelesen wird dann nur, was nach dieser Nachricht kam. War das ein langer Werkzeuglauf, bleibt trotzdem viel übrig (*gefolgert*).

**Schritt 2: das Vorlesen.** Nach einer Antwort ohne Werkzeugaufruf steht der gekürzte Chat schon fest, bis auf die Worte der nächsten Nachricht. Die Engine liest ihn vom festen Punkt aus. Kommt eine Anfrage, hört sie hinter dem laufenden Stück auf und behält das Gelesene. Dieses Anhalten gibt es schon als Patch 39, bisher nur auf einer simulierten Karte erprobt.

25.000 bis 95.000 Token dauern bei 150 bis 450 Token/s rund 1 bis 10,5 Minuten (*gerechnet*). Menschen warten bei Coding-Agenten im Mittel (Median) nur 1,4 Minuten bis zur nächsten Nachricht ([TraceLab, gemessen](https://arxiv.org/pdf/2606.30560)). Oft wird das Vorlesen also nicht fertig. Darum muss das Gelesene erhalten bleiben.

Der Preis:

- **Anhalten:** Ein Stück von 2.048 Token braucht auf der GTX 1660 etwa 6 bis 13 Sekunden (*gerechnet*). So lange wartet schlimmstenfalls eine Anfrage aus einem anderen Chat. Im selben Chat wäre das Stück ohnehin zu lesen.
- **Strom:** Kommt keine Nachricht oder wird der Chat geändert, war das Lesen umsonst.
- **Tempo der nächsten Antwort:** Das Vorlesen kann deren Experten von der Karte verdrängen (*gefolgert, nicht gemessen*).

Gelesen werden dieselben Token wie sonst auch. Andere Stückgrenzen können kleine Rechenunterschiede bringen; das muss ein Vergleich zeigen.

## Verstecken spart mehr, bleibt aber eine Näherung

**Schritt 3, nicht gebaut.** PORTAL lässt die KV-Zeilen alter Stellen liegen und nimmt sie nur aus der Aufmerksamkeit. Der laufende Zustand kennt sie weiterhin. Auf Qwen4 löste das Modell bei SWE-bench Verified mit versteckten alten Werkzeugausgaben **56,0 %** der Aufgaben, nach echtem Kürzen und Neulesen 55,0 %, mit vollem Verlauf 61,4 % ([PORTAL, Tabelle 6](https://arxiv.org/html/2612.19499)). Verstecken war dort also etwa so gut wie Neulesen, aber schlechter als Behalten.

Bei Denken kann es anders sein. Bei GPT-OSS-120B fiel SWE-bench ohne altes Denken von 41,0 auf 36,5, ohne alte Werkzeugausgaben gar nicht ([AKV, gemessen, 100 Aufgaben](https://arxiv.org/abs/2610.28577)). Für unsere 3-Bit-Datei fanden wir keine Messung.

## Behalten bleibt die einfachste Lösung

Qwen4 liefert `preserve_thinking` eingeschaltet aus ([Modellkarte](https://huggingface.co/Qwen/Qwen4-35B-A3B)), RustingStrata ebenso ([Code](https://github.com/RustingStudio/RustingStrata/blob/5090dc56fc3c2c7c2618be8ec08003255ce6c7ca/src/main.rs#L283-L289)). Dann ändert sich alter Text nicht, solange das Programm ihn nicht selbst kürzt. Auch die Qualität spricht eher dafür: Ohne früheres Denken sanken richtige HotpotQA-Antworten auf vier Modellen um 9 bis 23 Punkte ([Think or Remember, gemessen; nur Zusammenfassung gelesen](https://arxiv.org/abs/2611.10982)). Der Preis ist ein schneller gefülltes 256K-Fenster und mehr KV im RAM.

## Fazit

Wem das Fenster reicht, der lässt das Denken an. Sonst sind Schritt 1 und 2 der richtige Weg. Schritt 3 lohnt erst, wenn die Pausen in der Praxis zu kurz sind.

Zwei Messungen fehlen: je ein Lauf mit und ohne `preserve_thinking`, bei dem jede neue Nutzernachricht im Log steht (Ursache), und ein Lauf auf der GTX 1660 mit 16 GB RAM (Nutzen und Tempo der nächsten Antwort).

## Quellen

- Notizen: `research_notes/Erhaltenes Denken ohne Neulesen/` (`engines_code.md`, `idle_prefill_and_checkpoints.md`, `papers_dropped_thinking.md`, `log_issue48.md`)
- Log: `tower/run.log`, Zweig `logs/rawdata-20261229` (gredo11dev)
- Code: Strata `464a7bde`, RustingStrata 1.9.1 `5090dc56`, llama.cpp `fb89eb95`; eigene Patches in `RUSTING_PATCHES.md`
- In Auszügen gelesene Paper: PORTAL (2612.19499), AKV (2610.28577), StateTier (2612.07603), Speculative Pre-Positioning (2606.29565), TraceLab (2606.30560)
- Nur als Zusammenfassung gelesen: Think or Remember (2611.10982)
