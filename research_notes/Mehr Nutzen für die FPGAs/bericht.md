# Vier FPGAs beschleunigen keinen GPU-Tokenstrom drastisch

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

Die Boards bringen so wenig, weil sie nur den kleinsten Teil jedes Tokens rechnen und die GPU dabei meist auf sie wartet oder sie auf die GPU: Im Modell des Repos entfallen auf die Experten rund 5 bis 9 ms, auf GPU und Übergabe der weitaus größere Rest. **Für einen einzelnen Chat ist mit keinem gefundenen Board-Umbau ein drastischer Sprung drin**; selbst kostenlose Experten ergäben geschätzt nur etwa 37 bis 43 tok/s (ohne neuere Engine und ohne Entwurfsmodell MTP). Am meisten versprechen die Boards als zweite, unabhängige Instanz für eine parallele Anfrage (grob geschätzt 60 bis 90 tok/s in Summe, nicht pro Chat). Wer einen schnelleren Chat will, sollte bei der GPU-Software ansetzen oder eine größere Grafikkarte kaufen. Alle Angaben zu deinem Aufbau sind Schätzungen: **Der Linux-Fork lief bisher nur in der Simulation, nie mit echter GPU, echtem Board oder Modelldatei** ([README](../../README.md)). Ich nehme außerdem an, dass deine GPUs eine RTX 2060 und eine GTX 1660 mit je 6 GB sind.

"Gemessen" heißt unten: von anderen auf deren Hardware gemessen. "Behauptet" heißt: ein einzelner, hier nicht nachgeprüfter Bericht. "Geschätzt" heißt: Modell des Repos oder Überschlagsrechnung.

## Die Experten sind nur der kleine Teil jedes Tokens

Die GPU übernimmt Attention, Delta-Net-Schichten, Router, Shared Expert, KV-Cache und Ausgabekopf, die Boards nur die ausgewählten Experten. Weil die Experten das Attention-Ergebnis brauchen, **wechseln sich GPU und Board in jeder der 40 Schichten ab, und ihre Zeiten addieren sich** ([docs/bantam.md](../../docs/bantam.md)). Geschätzt sind das für eine RTX 2060 mit ternären Experten 20,0 ms GPU, 4,7 bis 7,1 ms Boards (4 bis 1 Stück) und 4 bis 8 ms Übergabe, also 28 bis 35 tok/s ([estimate_tps.py](../../benchmarks/estimate_tps.py)). Die Übergabezeit ist eine Annahme, die niemand gemessen hat.

Die GPU selbst lässt sich von außen nicht entlasten. Ein gemessenes Profil auf einer GTX 1660 SUPER zeigt 28,5 ms pro Token, davon 19 ms Rechenkerne in 2.552 sehr kurzen Starts; bremsend ist die Zahl der Kernel-Starts, weniger die Speicherbandbreite ([Bantam Lab Notebook](https://github.com/BenediktChlopik/bantam/blob/main/docs/lab-notebook.md)). Daraus folgt meine Obergrenze: Bei Expertenzeit null käme eine 2060 mit Übergaben auf 36 bis 42 tok/s, das Gespann aus beiden GPUs auf 37 bis 40.

Mit zwei GPUs kann ein Board sogar schaden. Für 16K Kontext schätzt das Skript **30 bis 32 tok/s mit einem Board, aber 34 bis 36 ohne Board mit gemeinsamem Experten-Cache auf den GPUs**. Sinnvoll ist dann nur der Modus, in dem die Boards allein die Cache-Fehltreffer rechnen:

| 2 GPUs, UD-IQ3_XXS, 16K (geschätzt) | ohne MTP | mit MTP |
|---|---:|---:|
| Bantam-Engine ohne Board | 34-36 | 37-46 |
| Bantam-Engine, Boards für Fehltreffer | 33-37 | 38-47 |
| Neuere Engine ohne Board | 37-43 | 40-54 |
| Neuere Engine (Patch), Boards für Fehltreffer | 38-45 | 44-57 |

Quelle: [estimate_tps.py](../../benchmarks/estimate_tps.py). Auch die beste Zeile bringt nur wenige tok/s, und der nötige Patch ist nie gelaufen. Bei 256K Fenster nennt das README für den frischen Chat 37 bis 47 ohne und 45 bis 57 mit FPGA, bei fast vollem Fenster 30 bis 38 und 35 bis 45; ein bis drei Boards gelten dort als gleich schnell ([README](../../README.md)).

## Mehr Arbeit auf die Boards zu verlagern lohnt nicht

Ein Board hat 4,5 GiB DDR4 mit 36,4 GB/s ([fpga/README](https://github.com/flufy3d/TritFabric/blob/226e6eb/fpga/README.md)). Vier zusammen kommen auf 146 GB/s, weniger als eine RTX 2060 (336 GB/s) oder GTX 1660 (192 GB/s) allein. Den Ausgabekopf auf vier Boards zu verteilen, dauert geschätzt 2,9 ms statt 1,3 bis 1,9 ms auf der GPU. Der ganze Rumpf bräuchte selbst im Idealfall etwa 11,7 ms, und für mehrere seiner Bausteine gibt es gar keine Schaltung. Router und Shared Expert zu verschieben, bringt nach meiner Rechnung netto ungefähr null.

Schnellere Experten-Schaltungen treffen höchstens den Anteil von 5 bis 9 ms. Die freien DSPs täuschen, denn die Logikzellen sind schon zu 66 % belegt und begrenzen den Ausbau ([Fit-Report](../../reports/m4-wp22-rtl-fit.md)). Auch die QSFP-Ports helfen dem einzelnen Chat nicht: 40-GbE zwischen zwei dieser Karten funktioniert in einem Netzwerkprojekt ([pixelflut-fpga](https://github.com/chdxD1/pixelflut-fpga)), aber eine Schicht-Pipeline beschäftigt bei einer Anfrage immer nur eine Stufe ([TerEffic](https://arxiv.org/html/2502.16473v2)). Die sehr hohen FPGA-Tokenraten aus der Literatur stammen dort von einer U280 mit 460 GB/s HBM und lassen sich nicht auf deine Karte übertragen.

## Der beste Nutzen ist eine zweite Spur

Die Boards können das Modell auch ohne GPU bedienen. **Gemessen sind rund 20,4 bis 20,9 tok/s mit einem Board und einem i7-5820K** unter dem ursprünglichen Windows-Projekt ([Report](../../reports/m6-128k-and-hardening.md), [TritFabric](https://github.com/flufy3d/TritFabric)). Für drei Boards schätzt das Projekt 33 bis 38 tok/s; der Mehrkarten-Betrieb ist mit echten Boards ungetestet ([multicard.md](../../docs/multicard.md)).

Daraus ergibt sich die naheliegende Aufteilung: Die GPUs bedienen deinen Chat ohne Boards, die Boards laufen als zweiter Server für einen Agenten oder Hintergrundjobs. Die Summe von 60 bis 90 tok/s ist eine grobe Addition. Die CPU rechnet im Board-Betrieb etwa die Hälfte des Rumpfs mit ([Report](../../reports/m5-live-heterogeneous.md)), und wie sehr sich beide Server um CPU und RAM streiten, ist unbekannt. Außerdem liefert das ternäre Modell der Boards schwächere Antworten als IQ3, und der Linux-Pfad ist ungetestet.

Für Spezialfälle gibt es noch die verlustfreie N-Gramm-Spekulation. Sie erreichte ohne GPU gemessen **30,35 statt rund 20 tok/s, aber nur bei stark kopierendem Text**; bei normaler Prosa lag sie bei 0,94-fach, also leicht langsamer ([Report](../../reports/m5-live-heterogeneous.md)). Die übrigen Ideen überzeugen weniger. Ein kleines Zweitmodell (geschätzt 30 bis 40 tok/s für etwa 2 Mrd. ternäre Parameter), Spracherkennung oder ein Entwurfsmodell brauchen jeweils neue Schaltungen und Wochen bis Monate Arbeit. Langes Prompt-Lesen auf den Boards ist offen: Meine Spanne reicht vom 0,8- bis 1,5-fachen, und entschieden wird das erst durch eine Messung der GPU-Zeit ohne Experten.

## Drastisch schneller wird es nur ohne die FPGAs

Den größten Software-Sprung auf 6-GB-Karten liefert laut einem Einzelbericht ein Wechsel zur Engine Strata: auf einer RTX 3060 Laptop unter Windows **32 tok/s mit llama.cpp gegenüber 54 mit Strata ab Werk und 75 bis 89 mit DFlash2 samt Systemtuning** ([Strata-Issue](https://github.com/niko1221/strata/issues/9394)). Der llama.cpp-Vergleichswert war ohne Experten-Cache konfiguriert, der Abstand ist also wohl überzeichnet. **Strata ist eine eigene Engine: Das FPGA-Plugin für llama.cpp entfiele, und die Boards hätten bei diesem Modell keine Aufgabe mehr.** Für deine Kombination 2060 plus 1660 gibt es keine Messung; 50 bis 70 tok/s halte ich für plausibel, das ist aber eine Übertragung von anderen Karten.

Ohne Engine-Wechsel lohnt zuerst, die CPU die Cache-Fehltreffer rechnen zu lassen. Gemessen stieg eine GTX 1660 SUPER mit Ryzen 5 5600X so von 29 auf 42 tok/s ([qwen4-turing-lab](https://github.com/luisfelrib/qwen4-turing-lab)). Dieser Wert hängt stark an CPU und RAM und ist in den Repo-Schätzungen nicht enthalten. Entwurfsmodelle wirken auf kleinen Karten uneinheitlich: MTP bremste in einem Projekt die Ausgabe um 20 bis 30 % ([Bantam-Fork](https://github.com/mohamed-rabee3/bantam)).

Der einzige gefundene Weg zu einem Vielfachen ist eine RTX 3090. Berichtet werden **rund 155 bis 314 tok/s** je nach Engine und Text ([qwen4-3090](https://github.com/feveromo/qwen4-3090)); gebraucht lag der mittlere Angebotspreis am 24.12.2026 bei etwa 925 Euro ([meindealradar](https://meindealradar.de/was-kostet/geforce-rtx-3090)).

## Fazit

Die FPGAs sind eher zusätzlicher Speicherplatz mit Rechenwerk für Experten als ein Beschleuniger. Seit die GPUs die häufigen Experten selbst cachen, bleibt ihnen beim einzelnen Chat nur der Rest. Ihr Wert steigt, wenn sie unabhängig arbeiten, und sinkt, wenn die GPU in jeder Schicht auf sie warten muss.

Praktisch würde ich in dieser Reihenfolge vorgehen. Zuerst die GPUs ohne Boards messen (`scripts/bantam.sh tune`, mit CPU-Anteil und DFlash2). Danach Strata auf denselben Karten testen. Erst dann ein einzelnes Board einbauen, entweder als zweiten Server oder für Fehltreffer, und echte Übergabe- und Boardzeiten messen, bevor du vier Stück verkabelst. Ein GPU mit drei Boards braucht schon vier PCIe-Steckplätze, zwei GPUs mit vier Boards also sechs; prüfe das an deinem Mainboard zuerst.
