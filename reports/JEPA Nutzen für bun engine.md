# JEPA hilft hier beim Sehen, nicht beim Tempo

Stand: 29. Dezember 2026. StepJEPA ist ausgeschlossen.

**Kurz gesagt:** Wir haben keinen Beitrag von JEPA zu tok/s gefunden. Die Engine bremst beim Lesen langer Prompts und beim Rechnen und Laden der Experten. JEPA lernt dagegen Merkmale aus Bildern und Videos. Das ist das größte echte Hindernis. Fehlende Gewichte oder fehlende Software sind es nicht mehr. Zwei kleine JEPA-Tests lohnen sich: gespeicherte V-JEPA-2-Merkmale für die Roboter-Spur und ein Vergleich von Weckern für Kamerabilder. Kein JEPA-Punkt verdient heute ein klares „machen“. Für den Alltag der Engine sind vier Wege ohne JEPA besser.

**Zur Beweislage:** Nichts wurde auf einer GTX 1660, RTX 2060 oder RTX 3060 gemessen. „Gemessen“ heißt hier: von den Autoren gemessen. „Nur Abstract“ heißt: behauptet, von uns nicht im Text geprüft. „Repository“ heißt: hier gelesen. „Schätzung“ heißt: unsere eigene Rechnung.

## Was uns wirklich hindert, nach Gewicht

**1. JEPA trifft unseren Engpass nicht.** Nur 1.722 von 10.496 Experten passen auf die Karte (Repository, simuliert). Text-JEPAs ändern das Training eines Modells. Ein fertiges, eingefrorenes Qwen4 machen sie nicht schneller. Auch die Qualität ist unsicher:
- LLM-JEPA stieg bei einer künstlichen Regex-Aufgabe von 57,3 auf 70,4 % (gemessen, [LLM-JEPA](https://arxiv.org/abs/2509.14252)).
- Eine spätere Prüfung von 22 Zusatzverlusten fand keinen gesicherten Gewinn (nur Abstract, [JEPA-Audit](https://arxiv.org/abs/2605.15394)). Sie ist keine exakte Wiederholung.

**2. Die Brücke zu Qwen4 fehlt.** V-JEPA-LM verbindet V-JEPA mit Qwen3. Dafür wurde aber das ganze Sprachmodell trainiert, mit 229 bis 648 H100-Stunden (gemessen, [V-JEPA-LM](https://arxiv.org/abs/2611.17831)). Einen fertigen Adapter für Qwen4-35B fanden wir nicht, haben aber nicht gezielt danach gesucht. Ihn selbst zu trainieren passt nicht auf 6 oder 12 GB (Schätzung).

**3. Der Speicher ist schon belegt.** Ein ViT-L braucht in fp16 etwa 0,6 GB. Neben Qwen4 bleiben bei 256K Kontext rund 570 MB frei, davon sind 512 MB Sicherheitsabstand (Schätzung und Simulation). Wirklich übrig sind also nur etwa 60 MB; jedes JEPA auf der Karte verdrängt Experten. Allein auf der Karte wäre die Größe kein Problem.

**4. Freier Text ist schwer vorherzusagen.** Auf eine Nachricht passen viele Antworten. Der Mittelwert passt zu keiner. Ein Text-JEPA fiel so auf Zufallsniveau (gemessen, [JEPA Paradox](https://arxiv.org/abs/2607.23531)). Getestet wurden maskierte Wörter, nicht ganze Nachrichten wie bei `pool talk`.

**5. Echte Roboterdaten fehlen.** Wir haben keinen Roboter und keine eigenen Vorführungen (Repository). Öffentliche Daten wie [LIBERO](https://huggingface.co/docs/lerobot/en/libero) mildern das.

### Unser eigener Test konnte keinen Nutzen zeigen

Mit 1.000 Vorführungen je Farbe schafften beide Encoder 100 %. Mit 100 schafften sie 12 und 14 % (Repository). Einmal war die Aufgabe zu leicht, einmal zu schwer. Das spricht also nicht gegen JEPA.

Dazu wich unser Training von den Rezepten ab. Wir nutzten SIGReg mit 32 Beispielen je Schritt; [LeJEPA](https://arxiv.org/abs/2511.08544) empfiehlt mindestens 128. Auch sehr einfache Umgebungen gelten als Schwachstelle, so die Vermutung der [LeWorldModel-Autoren](https://arxiv.org/abs/2603.19312). Beides sind plausible Gründe. Bewiesen ist keiner.

### Das hat nur noch niemand ausprobiert

| Frage | Stand |
|---|---|
| Laufzeit ohne Python | Vorhanden: [jepa.cpp](https://github.com/aselimc/jepa.cpp), mit CPU, CUDA und C-Schnittstelle |
| Tempo auf unseren Karten | Keine Messung gefunden |
| Echte V-JEPA-2-Gewichte in `jepa_vla` | Nie geladen |
| Engine mit Patch 17 (`pool talk`) | Nie gelaufen |
| JEPA gegen Pixelvergleich als Wecker | Kein direkter Vergleich gefunden |

Ein echtes Risiko bleibt: Halbe Genauigkeit lieferte auf GTX-1660-Karten in PyTorch ungültige Werte ([PyTorch-Issue](https://github.com/pytorch/pytorch/issues/58123)). Mit float32 umgeht man das.

## Was JEPA beitragen könnte, nach Rang

Aufwand und Stoppregeln sind unsere Vorschläge.

### 1. Gespeicherte V-JEPA-2-Merkmale auf LIBERO: klein testen

- **Bringt:** eine klare Antwort, ob die Spur `jepa_vla` weiterleben soll. Der Engine selbst bringt es nichts.
- **Beleg:** Mit einem Zehntel der Daten stieg LIBERO-Long von 25,8 auf 41,0 %. DINOv2 kam an gleicher Stelle auf 26,0 und 31,2 %. Bei LIBERO-Goal gab es keinen Gewinn (gemessen, [JEPA-VLA](https://arxiv.org/abs/2602.11832)).
- **Aufwand:** 2 bis 4 Tage Rechenzeit. Dazu kommt Programmierarbeit: Datenumwandlung und ein geschlossener Test fehlen noch.
- **PC:** RTX 3060, mit Sicherungspunkten, weil Spiele Vorrang haben. Mit einem Aufgabenpaket und einer Kamera beginnen (etwa 9 GB).
- **Stopp:** wenn V-JEPA 2 bei 5 und 10 Vorführungen und in veränderten Szenen weniger als 5 Punkte vor DINOv2 liegt. Ein Zufalls-Encoder und „ohne Bilder“ müssen mitlaufen.

### 2. Wecker für Kameravideo: klein testen

- **Bringt:** Qwen4 liest nur, wenn etwas Wichtiges geschieht. Das spart Prompts, erhöht aber nicht tok/s.
- **Beleg:** V-JEPA erkennt die Zeitrichtung besser als SigLIP, 80,8 gegen 65,3 % (gemessen, [V-JEPA-LM](https://arxiv.org/abs/2611.17831)). Aber: Der reine Vorhersagefehler von V-JEPA 2 ist ein schlechtes Gütemaß (nur Abstract, [Studie](https://arxiv.org/abs/2612.35131)).
- **Aufwand:** einige Stunden eigener Aufnahmen, von Hand markiert. Verglichen werden Pixelvergleich, SigLIP oder DINOv3, [V-JEPA 2.1 ViT-B](https://huggingface.co/apiantonio/vjepa2.1-vit-base-384) und Zufallsgewichte.
- **PC:** Pixelvergleich auf der CPU, Encoder auf der RTX 3060.
- **Stopp:** wenn JEPA bei gleicher Trefferzahl nicht weniger Fehlalarme liefert als der beste einfache Weg.

### 3. V-JEPA-LM als Bewegungsmelder in Worten: später klein testen

- **Bringt:** Ein kleines Modell beschreibt eine Bewegung. Qwen4 liest dann nur eine Zeile.
- **Beleg:** Im gleichen Aufbau 61,5 gegen 58,5 Punkte für SigLIP. Beim Wissen gab es kaum einen Unterschied (gemessen, [V-JEPA-LM](https://arxiv.org/abs/2611.17831)). Text in Bildern, Dokumente und Einzelbilder sind [ausdrücklich ausgenommen](https://github.com/kkt94/Llama-V-JEPA-LM).
- **Aufwand:** mittel. Die 1,7B-Fassung braucht etwa 4 GB (Schätzung). Eine GGUF-Datei wird nicht erwähnt.
- **PC:** RTX 3060, solange niemand spielt.
- **Stopp:** wenn es eigene Bewegungsfragen nicht besser beantwortet als Qwen4 mit wenigen Einzelbildern. Vorher die Lizenz klären.

### 4. Kleines Weltmodell (TC-LeWM): nur nach Erfolg von Punkt 1

- **Bringt:** Planen mit einem kleinen Modell für die Roboter-Spur.
- **Beleg:** Im Mittel 83,8 statt 63,6 % auf LIBERO gegenüber dem rohen LeWorldModel (gemessen, [TC-LeWM](https://arxiv.org/abs/2607.26924)). Unser eigener Vorhersager zeigte ebenfalls ein gutes Signal: 86 % richtige Aktionsfolgen aus 16 (Repository).
- **Aufwand:** 1 bis 2 Tage je Durchlauf (Schätzung).
- **PC:** RTX 3060.
- **Stopp:** wenn der Vorsprung vor dem rohen Modell über drei Startwerte nicht klar ist. Der Erfolg im Test zählt, nicht der Vorhersagefehler.

### 5. Vorhersager in `pool talk`: lassen, nicht ausbauen

- **Bringt:** Er soll Wiederholungen stoppen. Er wurde nur mit Attrappen erprobt. Die Schwelle 0,9 ist geraten (Repository).
- **Beleg:** Wir fanden keine Arbeit, in der ein JEPA die einfache Schleifenerkennung schlägt. Auch latenter Austausch zwischen Modellen verlor gegen Text, 69,45 gegen 81,27 (gemessen, [LatentCommBench](https://arxiv.org/abs/2612.03355)). Geprüft wurden nur kleine Qwen3-Modelle.
- **Aufwand und PC:** Minuten auf der CPU, dazu etwa 50 markierte Gespräche.
- **Stopp:** wenn er die echte nächste Nachricht nicht besser findet als einfache Regeln.

### 6. Ganz lassen

- **JEPA-Verluste für Qwen4:** doppelter Trainingsaufwand, unsicherer Nutzen.
- **VL-JEPA:** Wir fanden keine offiziellen Gewichte. Die 2,85-fache Ersparnis zählt nur Textausgaben, nicht die Videoarbeit ([VL-JEPA](https://arxiv.org/abs/2512.10942)).
- **JEPA für Bildschirm und Dokumente:** V-JEPA 2.1 passt laut Autoren schlecht zu Webseiten (nur Abstract, [UX-JEPA](https://arxiv.org/abs/2612.28897)).
- **JEPA für Serverlast:** Gewinne und Verluste hängen stark vom Netz ab (gemessen, [Zeitreihen-Studie](https://arxiv.org/abs/2609.31680)).

## Was besser ist: kein JEPA

| Aufgabe | Weg (kein JEPA) | Beleg | Urteil |
|---|---|---|---|
| Änderung im Bild | Pixelvergleich auf der CPU | [StreamDelta](https://arxiv.org/abs/2612.28013): 3,2-facher Durchsatz auf einer H100, nur Abstract | machen |
| Schleifen in Gesprächen | Erst Struktur, dann Kosinus | [Zyklen-Studie](https://arxiv.org/abs/2511.10650): F1 0,72; Kosinus allein 0,28 | machen |
| Schneller schreiben | DFlash2 gegen neues MTP | [Messung auf DGX Spark](https://ai-muninn.com/en/blog/dgx-spark-qwen4-35b-a3b-vllm-dflash2): Code 171,8 gegen 111,2 tok/s, Englisch gleich | klein testen |
| Warten auf die SSD | Kleiner Vorhersager für Experten, nur zum Vorausladen | [Edge0](https://arxiv.org/abs/2609.18063): 1,8 auf 3,3 tok/s, MacBook mit 16 GB | klein testen |

Bei **DFlash2** lag alles im schnellen Speicher. Bei uns kostet jeder Entwurf zusätzliche Expertenarbeit. Stopp, wenn diese den Gewinn auffrisst.

Bei **Edge0** ersetzt die Vorhersage den Router und verändert die Ausgabe. Unsere Variante gäbe nur Lesehinweise und ließe die Ausgabe gleich. Sie ist ungemessen. Stopp, wenn das Warten auf die SSD wenig Zeit kostet oder reine Häufigkeit gleich gut vorhersagt. Vorausladen über PCIe schadete in einer Messung auf einer RTX 3090: 38 bis 60 % weniger Tempo ([WiSP](https://arxiv.org/abs/2606.21868)).

## Lizenzen und Lücken

**Lizenzen sind teils unklar:**
- V-JEPA 2: [jepa.cpp](https://github.com/aselimc/jepa.cpp) nennt für ViT-g Apache-2.0, für ViT-L MIT. Das ist zweite Hand. Eine gespeicherte Kopie der [offiziellen README](https://raw.githubusercontent.com/facebookresearch/vjepa2/main/README.md) nennt überwiegend MIT.
- V-JEPA-LM: Teile stehen unter Apache-2.0 und MIT. Die [Projektseite](https://github.com/kkt94/Llama-V-JEPA-LM) spricht trotzdem von Forschung und nicht kommerzieller Nutzung.
- I-JEPA ViT-H und [LeVJEPA](https://huggingface.co/jepacpp/levjepa-vitl16-GGUF): nicht kommerziell, laut Drittquelle.
- LIBERO: Auf der gelesenen Seite steht keine Lizenz.

**Nicht zu öffnen waren:**
- die GitHub-Seite von V-JEPA 2 und die Dokumentation von jepa.cpp
- das Edge0-Repository
- die Volltexte von V-JEPA 2, StreamDelta, UX-JEPA, HiLP, LCLM und Bevy
- die PDFs von LeWorldModel, TC-LeWM, JEPA-VLA, der LeWorldModel-Nachprüfung und der Zeitreihen-Studie; hiervon lasen wir nur Auszüge

[HiLP](https://arxiv.org/abs/2608.05806) ist die einzige gefundene JEPA-ähnliche Textarbeit, die schnelleres Schreiben verspricht. Der Abstract nennt keine Zahl, und die Methode braucht Vortraining. „Nicht gefunden“ ist deshalb kein Beweis, dass es nichts gibt.

## Nächster Schritt

Zuerst die zwei Wege ohne JEPA bauen: Pixelvergleich und bessere Schleifenerkennung. Danach entscheidet der LIBERO-Test, ob JEPA hier weitergeht. Fällt er durch, sollte die Roboter-Spur ruhen.
