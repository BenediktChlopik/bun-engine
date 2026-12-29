# Schleifen erkennen schlägt Wiederholung bestrafen

Stand: 29. Dezember 2026

Für bun-engine lohnen sich acht Papers, und die meisten führen zum selben Rat: **die Schleife erkennen und dann eingreifen, statt dauerhaft Wiederholung zu bestrafen.** Zuerst bauen würden wir einen Zähler für gleiche Werkzeugaufrufe mit gleichem Ergebnis, danach einen Detektor für fast wörtliche Schleifen, der das Denken schließt. Dann folgen ein Neuversuch mit neuem Seed und ein Zählterm im Sampler als Schalter. Alles startet im reinen Protokollmodus. Zu erwarten sind gesparte Zeit und Tokens, kaum mehr gelöste Aufgaben. Für Denken, das sich mit immer anderen Worten im Kreis dreht, fanden wir keine billige, belegte Lösung; dort bleibt das Denkbudget die Bremse. **Auf Qwen4-35B-A3B in IQ3_XXS hat niemand etwas davon gemessen, auch wir nicht.** Alle Zahlen unten stammen von anderen Modellen.

So ist der Text zu lesen: Zahlen haben die Autoren der verlinkten Quelle gemessen. **[A]** heißt, dass wir nur den Abstract kennen. Bei den übrigen Papers haben wir Auszüge aus dem Volltext gelesen, meist nicht das ganze Paper. **[Repo]** heißt, dass wir es hier im Code oder in der Dokumentation gelesen, aber nicht ausgeführt haben. **[Schluss]** ist unsere Folgerung.

## Drei Arten von Schleifen brauchen drei Gegenmittel

**Wörtliche Wiederholung** ist am besten verstanden. Eine Studie mit sechs Denkmodellen fand bei 3 Bit oder zur Hälfte entfernten Gewichten in 48 von 49 Fällen mehr Antworten ohne Ende. Die Kompression verstärkt dabei nicht die Wiederholung selbst; das Modell gerät öfter in Zustände, in denen eine Schleife beginnt ([2612.11997](https://arxiv.org/abs/2612.11997)). Sampler halten die Schleife dann fest: Top-p 0,9 sperrte in elf Modellen 71 bis 100 % der untersuchten Schleifeneinheiten, min-p 0,1 sogar 85 bis 100 % ([2610.24715](https://arxiv.org/html/2610.24715)).

**Kreisendes Denken** wechselt die Worte und entgeht jedem Textvergleich. Das passt zu einem Befund für 3 Bit: Mit Kalibrierung (GPTQ) entstehen meist lange Denkspuren ohne Schleife, ohne Kalibrierung meist wörtliche Schleifen ([2612.11997](https://arxiv.org/abs/2612.11997)). Länge allein verrät wenig: 99 % der Antworten, die über 16.000 Tokens dachten und trotzdem fertig wurden, enthielten keine Schleife ([2611.06095](https://arxiv.org/abs/2611.06095)).

**Agenten, die einen Schritt wiederholen,** drehen sich über mehrere Anfragen hinweg. Unser Fall ist `read index.html`, 15-mal mit denselben 40 Tokens Begründung [Repo, `docs/server.md`]. Qwen3-8B wiederholte in 29,0 % der Läufe mindestens einen Aufruf mit identischem Ergebnis; mit zusammengefasstem Verlauf waren es 57,3 % ([2610.19376](https://arxiv.org/abs/2610.19376)). opencode dürfte das nicht bemerken: Seine Prüfung sieht nur die laufende Assistenten-Nachricht ([processor.ts](https://github.com/sst/opencode/blob/v1.19.6/packages/opencode/src/session/processor.ts)). Auch das ist aus dem Code gelesen, nicht getestet.

## Diese Papers zählen, die ersten acht am meisten

„Aufwand“ und „Urteil“ sind unsere Einschätzung.

| Paper | Methode | Braucht | Gemessene Wirkung | Modell | Aufwand | Urteil |
|---|---|---|---|---|---|---|
| [2612.11997](https://arxiv.org/abs/2612.11997) | Letzte 2.048 Tokens mit verschobener Kopie vergleichen, ab 90 % Treffern Denken schließen | Tokens | 29–64 % weniger Tokens; Genauigkeit +0,04 bis +0,17 bei stark beschädigten Modellen; höchstens 2,9 % Fehlalarme | Qwen3-4B/8B, naive 3 Bit oder Hälfte der Gewichte entfernt | klein | **bauen** |
| [2610.19376](https://arxiv.org/abs/2610.19376) DeLoop | Gleicher Aufruf und gleiches Ergebnis | Chatverlauf | Definition brauchbar; Sperren, Hinweis und Abbruch ließen 47–59 % Schleifen | Qwen3-8B | klein | **Erkennung bauen** |
| [2611.20419](https://arxiv.org/abs/2611.20419) | Schleife am Textende erkennen, mit neuem Seed neu ziehen | Text | 89 → 104 von 130 Codeaufgaben; 2 Fehlstopps bei 360 guten Antworten | 122B-MoE, 2 Bit, drei Viertel der Experten entfernt, llama.cpp | mittel | **bauen** |
| [2612.00779](https://arxiv.org/abs/2612.00779) | Absatz zurückspulen, neuer Seed; nach zwei Versuchen Denken schließen | Tokens, Zustandskopien | schwere Schleifen 5,2 → 0,3 %; Richtigkeit nicht gemessen | Hybrid mit 48 DeltaNet- und 16 Attention-Schichten | groß | nach dem Neuziehen |
| [2610.24715](https://arxiv.org/html/2610.24715) | Zählterm: Token bestrafen, das schon mehrmals auf dieselben 24 Tokens folgte | Tokens, Logits | Schleifen am Limit 150 → 0 von 1.800 (mit DRY kombiniert); allein −1,0 bis +0,2 Punkte Genauigkeit | fünf Modelle; Genauigkeit auf Qwen3-4B und Llama-3.1-8B | klein bis mittel | **als Schalter** |
| [2608.23651](https://arxiv.org/abs/2608.23651) | Fehlgeschlagenen Aufruf beim Schreiben verbieten | Tokens, Logits | Wiederholungen 31 → 8 %; Erfolg unverändert | 0,5B, 24 Aufgaben | mittel | Versuch |
| [2611.00166](https://arxiv.org/abs/2611.00166) | Unabhängige Prüfung von zehn Stoppregeln | – | Phrasendichte hält Code-Genauigkeit (0,530 → 0,535), spart aber kaum; DEER fällt auf 0,445 | Qwen3.5-9B | klein | **Pflichtlektüre** |
| [2611.12127](https://arxiv.org/abs/2611.12127) | Rekurrenten Zustand in FP32 halten | – | bf16 statt FP32: Läufe am 32K-Limit 118 → 223 von 590 | Qwen3.5-9B | keiner | erfüllt |
| [2603.14251](https://arxiv.org/abs/2603.14251) | Entropie der letzten 512 Tokens gegen die des ganzen Denkens | Logits | +1,8 Punkte, rund 4 % weniger Tokens; kein Codetest | Qwen3-30B-A3B | klein | nur protokollieren |
| [2612.32186](https://arxiv.org/abs/2612.32186) ReSink | Schleifen nach verworfenem KV verhindern | KV | 56,3 → 0 % im härtesten Test | Qwen3.6-35B-A3B | – | nur bei Bedarf |
| [2612.19633](https://arxiv.org/abs/2612.19633) | Vier Gedächtniswerte der DeltaNet-Köpfe ändern | Gewichte | Schleifen 30,2 → 14,3 % | Qwen3.5-2B | klein | Experiment |
| [2509.24248](https://arxiv.org/abs/2509.24248) SpecExit | Ausstiegssignal aus der Entwurfsschicht | Training | HumanEval+ 5.079 → 4.319 Tokens, 90,9 → 89,6 | Qwen3-4B-Thinking | groß | nicht jetzt |

## Zuerst zählen, dann schließen, dann neu ziehen

**Erstens: gleiche Werkzeugaufrufe zählen.** Der Server bildet aus dem Verlauf Paare aus Werkzeugname, sortierten Argumenten und Ergebnis. Beim dritten gleichen Paar ohne Schreibbefehl dazwischen schlägt er an [Schluss]. Der Ergebnisvergleich ist nötig, weil 29,9 % der wiederholten Aufrufe neue Information brachten ([2610.19376](https://arxiv.org/abs/2610.19376)). In unserem Fall käme der Alarm zwölf Aufrufe früher. Als Eingriff würden wir zuerst testen, genau diese Argumente einmal zu verbieten. Belegt ist das nur für fehlgeschlagene Aufrufe eines winzigen Modells. Wirksamer war es, dem Modell einen frischen Kontext zu geben: 0 bis 4 % Wiederholung gegen 61 bis 74 % beim bloßen Löschen der Kopien, gemessen an Bildschirm-Agenten ([2609.37176](https://arxiv.org/abs/2609.37176)). Das zerstört aber den Prompt-Cache und gehört nur hinter einen Alarm [Schluss].

**Zweitens: fast wörtliche Schleifen erkennen und das Denken schließen.** Die Verschiebungsregel fängt auch Schleifen, in denen sich eine Zahl oder ein Wort ändert. Eine Prüfung kostet 1,9 ms CPU je 256 Tokens ([2612.11997](https://arxiv.org/abs/2612.11997)). RustingStrata kann `</think>` schon erzwingen, wenn das Denkbudget abläuft [Repo, `force_tokens`]; der Detektor könnte denselben Weg nutzen [Schluss]. In Antworten und Werkzeugaufrufen braucht es höhere Schwellen, weil Tabellen und JSON sich zu Recht wiederholen. ExLlamaV3 verlangt für exakte Schleifen vier Wiederholungen und mindestens 1.024 Tokens ([Repository](https://github.com/turboderp-org/exllamav3)).

**Drittens: neu ziehen, später zurückspulen.** Schließen hilft vor allem, wenn die Lösung schon im Denken steht. Sonst holt es im Median nur 20 % des Verlusts zurück ([2612.11997](https://arxiv.org/abs/2612.11997)). Neuziehen ab Antwortbeginn ist der einfachere Anfang, denn RustingStrata sichert den rekurrenten Zustand nach dem Prompt ohnehin [Repo]. Zurückspulen mitten in der Antwort verlangt zusätzliche Zustandskopien; das Paper legt alle 64 Tokens eine an ([2612.00779](https://arxiv.org/abs/2612.00779)). Schon gestreamten Antworttext kann der Server nicht zurückholen, deshalb gilt das zunächst nur fürs Denken [Schluss].

**Viertens: den Zählterm als Schalter anbieten.** Er schließt eine Lücke von DRY: Dessen Trennzeichen (Zeilenumbruch, Doppelpunkt, Anführungszeichen, Stern) lassen kurze Schleifen in JSON und Listen durch ([2610.24715](https://arxiv.org/html/2610.24715)). Eine unabhängige Wiederholung fanden wir nicht. Mit MTP muss jede Entwurfsposition ihren eigenen Verlauf sehen, und verworfene Entwürfe müssen aus dem Zähler verschwinden ([2611.04042](https://arxiv.org/pdf/2611.04042)).

**Fünftens: für kreisendes Denken nur protokollieren.** Phrasendichte ([2602.13935](https://arxiv.org/abs/2602.13935)) und Entropieverhältnis brauchen keinen zusätzlichen Modelllauf. Ob sie auf unserem Agentenverkehr echte Schleifen treffen, muss sich erst zeigen. Regeln, die auf eine andere Aufgabe übertragen wurden, rissen in 18 von 44 Fällen ihre Risikogrenze ([2606.30852](https://arxiv.org/abs/2606.30852), [A]).

Zum Messen taugt [LoopHard](https://huggingface.co/datasets/N8Programs/LoopHard): 285 Prompts, höchstens 6.144 Tokens je Antwort. Bei 30 bis 70 tok/s sind das höchstens 7 bis 16 Stunden je Einstellung [Schluss]. Ebenso wichtig ist ein Lauf über normale opencode-Protokolle, um Fehlalarme zu zählen.

## Was nicht hilft oder schadet

**Die multiplikative Repetition Penalty gehört nicht in Coding-Agenten.** Bei 1,3 fiel gültiges JSON auf Qwen2.5-Coder-7B von 97 auf 23 % ([2607.09791](https://arxiv.org/html/2607.09791)). **DRY** kostete Qwen3-4B auf MATH-500 14,2 Punkte (83,0 → 68,8) ([2610.24715](https://arxiv.org/html/2610.24715)). Ein einzelner Nutzer meldete zudem entstellte Namen und falsche Pfade mit DRY auf Qwen3.6-35B-A3B; bestätigt ist das nicht ([llama.cpp #20837](https://github.com/ggml-org/llama.cpp/issues/20837)).

**Ermahnungen wirken bei kleinen Modellen kaum.** In 308 von 360 Fällen schickte das Modell den gesperrten Aufruf trotz Meldung noch einmal, und die Promptregel „nie wiederholen“ erhöhte die Wiederholungen um 3,3 Punkte ([2612.08648](https://arxiv.org/abs/2612.08648)). Das deckt sich mit eigenen Versuchen. Eine Notiz plus Blockieren des nächsten Tokens brachte 8 statt 10 richtige Antworten bei 22 Prompts, ein Unterschied im Rauschen. Die Prüfung auf 48 kopierte Tokens schlug in echten Läufen zweimal an, beide Male falsch [Repo, `docs/server.md`].

**Probeantworten sind für Code ein schlechtes Stoppsignal,** weil deren erste Tokens nur Importe und Signaturen zeigen ([2611.00166](https://arxiv.org/abs/2611.00166)). Ähnlichkeit per Embedding erzeugt viele Fehlalarme (Präzision 0,16, [2511.10650](https://arxiv.org/abs/2511.10650)). Der beste Paraphrasen-Prüfer braucht ein zweites Modell mit 27B oder 35B ([2612.00779](https://arxiv.org/abs/2612.00779)); neben Qwen4 passt das nicht auf 6 oder 12 GB [Schluss].

## Was die Engine schon hat

RustingStrata bringt Presence-, Frequency- und Repeat-Penalty, DRY und ein Denkbudget mit. Zwischen den `<tool_call>`-Marken wirkt keine Penalty. Einen Schleifendetektor hat es nicht [Repo, `src/ops.rs`]. Das Fenster der drei einfachen Penalties umfasst ab Werk nur 64 Tokens, das von DRY 4.096.

Der Wächter für exakte Wiederholung steckt im eigenen FPGA/Host-Server: ein Block bis 512 Tokens, mindestens viermal direkt hintereinander, dann `</think>` oder Abbruch. Auch das zweitrangige **Strata** hat etwas Eigenes. Es stoppt nach 256 gleichen Tokens und kennt `reasoning_loop_recovery`, ab Werk aus: 12-Wort-Passagen, die mindestens dreimal vorkommen, lösen Stopp oder Neustart aus [Repo, `serve/server_parts/base.py`]. Unsere Startskripte setzen diesen Schalter nicht. Messwerte dazu fanden wir nicht, als Vorlage taugt es.

Zwei Engine-Ursachen konnten wir im Code weitgehend ausschließen. RustingStrata rechnet den DeltaNet-Zustand auf der Karte in FP32. Das gleitende KV-Fenster, das Hybride laut [ReSink](https://arxiv.org/abs/2612.32186) in Schleifen treiben kann, ist ab Werk aus und sollte es bleiben (`STRATA_KV_WINDOW`). Die Temperatur kommt aus der GGUF-Datei (1,0), aber ein Agent kann sie je Anfrage überschreiben [Repo, `docs/USAGE.md`]. Das ist zu prüfen, denn niedrige Temperatur begünstigt Schleifen ([2512.12895](https://arxiv.org/html/2512.12895)).

## Widersprüche und Lücken

**Zurückspulen:** 64 Tokens zurück und neu ziehen rettete nur 3 bis 15 % der Schleifen ([2612.11997](https://arxiv.org/abs/2612.11997)). Einen Absatz zurück mit neuem Seed senkte schwere Schleifen dagegen von 5,2 auf 1,7 %, mit anschließendem Schließen auf 0,3 % ([2612.00779](https://arxiv.org/abs/2612.00779)). Die Zahlen sind nicht vergleichbar: Die erste Studie zählt Rettungen bei beschädigten Modellen. Die zweite misst mit denselben Regeln, die auch eingreifen, und prüft keine Richtigkeit. Wir trauen daher dem vollständigen Neuziehen am meisten.

**Presence Penalty:** Für Qwen3.6 im allgemeinen Denkmodus nennt die [Qwen-Karte](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) 1,5, [Unsloth](https://unsloth.ai/docs/models/qwen3.6.md) dagegen 0. Für Qwen4 im Denkmodus nennen beide 0; die [Qwen4-Karte](https://huggingface.co/Qwen/Qwen4-35B-A3B) erlaubt 0 bis 2 gegen endlose Wiederholung. Unsloth empfiehlt 1,5 und min-p 0,01 nur für die kleinsten Dateien, und IQ3_XXS steht [nicht auf dieser Liste](https://unsloth.ai/docs/models/qwen4-35b-a3b). Unser Vorschlag ist 0 als Standard und 1,5 erst nach einem Alarm, mit großem Fenster. Mit 20.480 Tokens Fenster sanken Schleifen in einem Test von 44 auf 25 von 120, in einem zweiten war der Gewinn nicht gesichert ([2611.20419](https://arxiv.org/abs/2611.20419)).

**DRY:** Das DRY-Paper meldet keinen Verlust ([2608.22761](https://arxiv.org/html/2608.22761)), allerdings vor allem für Chat mit höchstens 256 neuen Tokens. Für lange Denkspuren zählt der Gegenbefund mehr.

**Temperatur:** Ein Qwen3-4B mit 3 Bit rechnete bei etwa 1,0 besser als bei 0,6 ([2611.22128](https://arxiv.org/html/2611.22128)). Unser ternäres Modell verlor bei 1,0 dagegen Aufgaben [Repo, `docs/server.md`]. Beides sagt wenig über Code mit IQ3_XXS.

**Wie oft unser Modell überhaupt kreist, ist offen.** Bei gut 2 Bit endeten je nach Verfahren 7 bis 23 % der Codeantworten von Qwen3.6-35B-A3B in wörtlichen Schleifen, in BF16 1,5 % ([2611.37751](https://arxiv.org/abs/2611.37751)). Ein 122B-MoE in 2 Bit zeigte ohne entfernte Experten 0 von 120 ([2611.20419](https://arxiv.org/abs/2611.20419)). Daraus lässt sich kein Wert für IQ3_XXS ableiten. Ebenfalls nicht gefunden haben wir Schleifenraten mit und ohne MTP, Anti-Loop-Sampler auf echten Werkzeugaufrufen und einen serverseitigen Eingriff auf einem Coding-Benchmark mit lokalem, quantisiertem Modell.

## Fazit

Der nächste Schritt ist kein Eingriff, sondern ein Zähler. Angenommen, 2,2 % der Läufe kreisen wirklich: Dann wäre selbst ein Detektor mit nur 1 % Fehlalarmen bei etwa jedem dritten Alarm im Unrecht [Schluss]. Erst eigene Protokolle zeigen, welche der drei Schleifenarten auf diesen Karten Zeit kostet.

Zeigt das Protokoll fast nur wiederholte Werkzeugaufrufe, können Schritt drei und vier warten. Zeigt es vor allem wörtliche Schleifen, lohnt zuerst Schritt zwei. Bleibt das Denken in wechselnden Worten der Hauptfall, ist ein gut gewähltes Denkbudget derzeit ehrlicher als jeder Detektor aus diesen Papers.
