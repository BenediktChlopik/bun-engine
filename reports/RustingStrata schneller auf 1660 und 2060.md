# Erst Schalter testen, dann Paper bauen

**Kein Paper hat eine GTX 1660 oder RTX 2060 gemessen, und keines macht RustingStrata 1.9.0 dort nachweislich schneller.** Die besten nächsten Schritte sind Schalter: größere Prompt-Stücke (`--chunk`), ein Entwurf (`--mtp 1`) und weniger RAM-Verbrauch. Unter den Papern passen zum Schreiben **SpecFit und EVICT** (Entwurfslänge nach Kosten), bei 16 GB RAM **Expert Tiering** (rechnen, während die SSD liest). Beim Lesen von Prompts schlägt kein Paper die Schalter; sofort nützlich ist nur die Agenten-Regel „Verlauf verlängern, nie umschreiben“. Für UD-IQ3_XXS mit 256K gibt es nur Werte eines Nutzers mit GTX 1660, Ryzen 5 2600, 31 GiB RAM und SATA-SSD: 28–32 tok/s schreiben, 343–366 lesen ([#23](https://github.com/BenediktChlopik/bun-engine/issues/23)). Der Ziel-PC (Ryzen 7 5800X, NVMe, 16 GB) ist ungemessen, die RTX 2060 nur mit anderer Datei und 128K ([x-Pepsy](https://github.com/x-Pepsy/RustingStrata/commit/8fa4b9b2)).

So sind die Aussagen markiert:

- **[gemessen]**: von den Autoren, mit deren Hardware. Alle Zahlen in den Tabellen sind solche.
- **[Quelltext]**: in Version 1.9.0 gelesen.
- **[Schluss]**: unsere Folgerung, ungetestet.

Faktoren nie multiplizieren und nicht auf diese Karten übertragen. „Antworten anders: nein“ heißt gleiche Rechnung. Liegen andere Experten auf der Karte, kann die Rundung trotzdem abweichen.

## Schreiben: ein Entwurf ja, lange Entwürfe nein

| # | Idee | Karte | Berichtet, Hardware | Antworten anders? | Aufwand |
|---|---|---|---|---|---|
| 1 | **Schalter** `--mtp 1` | beide | 51,2 → 59,6 tok/s, GTX 1660 SUPER, 2-Bit-Datei ([PR 592](https://github.com/RustingStudio/RustingStrata/pull/592)). GTX 1660 mit unserer Datei: 29,4 → 32,0, Einzelläufe ([#23](https://github.com/BenediktChlopik/bun-engine/issues/23)) | nein | klein |
| 2 | **Paper** [SpecFit](https://arxiv.org/abs/2610.15417), [EVICT](https://arxiv.org/abs/2605.00342): nur so viele Entwürfe prüfen, wie sich lohnen | beide | SpecFit: 6,05 → 6,70 tok/s, RTX 4090, Experten vorab bekannt. EVICT: im Schnitt 1,21x gegen EAGLE-3, alles im Grafikspeicher | nein | Test klein (`--specfit`), sauber mittel |
| 3 | **Paper** [LuckySpec](https://arxiv.org/abs/2612.19204): beim Prüfen schwache Experten weglassen, aber nur solche außerhalb der Karte | beide | 84,2 → 89,7 tok/s, L4 24 GB, gleiches Modell in Strata, 4 Bit, halber Cache | **ja** | mittel |
| 4 | **Paper** [PSA](https://arxiv.org/abs/2612.40067) (nur Abstract gelesen): Fenster aus dem RAM vorausholen. Verwandter Code: Fork [`4cfd12d8`](https://github.com/helton-godoy/RustingStrata/commit/4cfd12d8), kleiner Fenster-Cache auf der Karte | beide | Fork: 27,3 → 34,2 tok/s, GTX 1650, künstliches Modell | nein (Mini-Modell) | mittel |
| 5 | **Paper** [CCAMoE](https://arxiv.org/abs/2611.28550): nur mit Experten entwerfen, die schon auf der Karte sind | beide | 1,34x gegen KTransformers, RTX 3080 10 GB, PCIe 3.0 | nein | groß, kein Code gefunden |

**Warum Entwürfe wenig bringen.** Eine Prüfung braucht die Experten aller Tokens zugleich. Bei Qwen4-35B-A3B sind das **16,9 je Schicht mit zwei Entwürfen und 24,2 mit vier**, statt 8 [gemessen] ([LuckySpec](https://arxiv.org/abs/2612.19204)). Die zusätzlichen liegen meist nicht auf der Karte [Schluss].

RustingStrata wählt die Länge nur nach angenommenen Tokens. Ein Kommentar im Code nennt die fehlende Abwägung gegen die Prüfkosten selbst [Quelltext] ([gpu_model.rs](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L767-L771)). Deshalb steht SpecFit vor CCAMoE, dessen Vergleich ganze Engines misst. SpecFits Autoren schreiben aber, dass echte Geschwindigkeit mit Vorhersage noch nicht gezeigt ist ([GitHub](https://github.com/Chlience/SpecFit)).

**Zwei Punkte ohne Paper:**

- `--tail-skip 6` tut schon Ähnliches wie LuckySpec: etwa +8 % auf einer GTX 1660 SUPER mit 16 GB, Qualitätsverlust nicht gemessen ([qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660)). In Strata lag LuckySpec nur knapp vor dessen eigenem Weglassen (89,7 gegen 86,6).
- Der Zwischenspeicher des MTP-Kopfs wird für das ganze Fenster angelegt [Quelltext] ([gpu_model.rs](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L1395-L1404)). Bei 256K sind das rund 272 MB, Platz für etwa 200 Experten. Der Wachstums-Schalter der Engine greift mit `--kv-host all` nicht ([Quelltext](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L1337-L1340)). Den Kopf trotzdem mitwachsen zu lassen wäre eine überschaubare Änderung [Schluss].

## Prompts lesen: die Stückgröße schlägt jedes Paper

| # | Idee | Karte | Berichtet, Hardware | Antworten anders? | Aufwand |
|---|---|---|---|---|---|
| 1 | **Schalter** `--chunk` 1024 bis 4096 statt 512 | beide | RTX 2060, 1024 → 4096: liest 542 → 855, schreibt aber 50,5 → 44,8 ([x-Pepsy](https://github.com/x-Pepsy/RustingStrata/commit/8fa4b9b2)). RTX 3060 Laptop 6 GB, 512 → 2048: liest 618 → 1.120 ([#222](https://github.com/RustingStudio/RustingStrata/issues/222)) | nein | klein |
| 2 | **Paper** [Physical Cost of Context](https://arxiv.org/abs/2610.34763): Agenten-Verlauf nur verlängern | beide | Alte Ausgaben löschen: 608,5 % mehr neu zu lesen, 26 statt 29 von 100 Aufgaben gelöst. Karte in den gelesenen Stellen nicht genannt | Modell sieht anderen Text | klein |
| 3 | **Engine** [`85ba5282`](https://github.com/RustingStudio/RustingStrata/commit/85ba5282): mit vier Threads zur Karte kopieren | beide | erstes Token 10,3 → 8,9 s, RTX 3060, PCIe 3.0, DDR3, anderes Modell ([PR 650](https://github.com/RustingStudio/RustingStrata/pull/650)) | nein | klein, passt als Patch auf 1.9.0 |
| 4 | **Schalter** `STRATA_GEMM_FMA=1`, danach Fork [`6cc03181`](https://github.com/st0rer/RustingStrata/commit/6cc03181) (int8-Tensorkerne) | nur 2060 | kein Vergleich. RTX 2060 SUPER mit dem Fork-Weg: zwei Formate gleich schnell oder langsamer ([phorel](https://github.com/phorel/RustingStrata/commit/14fedd19)) | leicht | klein, dann mittel |
| 5 | **Schalter** `--prefill-cpu` | beide | 618 → 773 tok/s bei Stücken von 512, kein Gewinn bei 2048, RTX 3060 Laptop ([#222](https://github.com/RustingStudio/RustingStrata/issues/222)) | leicht | klein |
| 6 | **Paper** [LiteTopK](https://arxiv.org/abs/2607.11976): schnellere Fenstersuche. Schalter dazu: `STRATA_CUDA_QSA_GATHER=auto` | beide, sehr lange Prompts | Suche 36,6 → 12,6 ms bei 256K, H100 | Paper nein, Schalter leicht | groß, Schalter klein |

**Warum die Stückgröße zuerst kommt.** Jedes Stück kopiert alle benutzten Experten, die nicht auf der Karte liegen, und wirft sie danach weg [Quelltext] ([prefill.rs](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model/prefill.rs#L1303-L1441)). Die 22.493 Tokens des Nutzers sind bei 512 ganze 44 Stücke zu je 1,4 Sekunden. Fehlen vier Fünftel der 12 bis 14 GB Experten, wandern bis zu 11 GB je Stück über den Bus. **Das Kopieren ist dann wohl die Hauptbremse** [Schluss]. Ein Paper zeigt dasselbe auf einer 6 GB großen Tesla C2075 von 2011: 947 Tokens in 40,7 s mit 512er-Stücken, 35,0 s am Stück ([2606.24031](https://arxiv.org/abs/2606.24031)).

**Der Preis** ist Platz für Experten: Der Prompt-Puffer braucht 611 MB bei 2048 und 1.141 MB bei 4096. Auf der GTX 1660 SUPER brachte 4096 gegen 2048 fast nichts (321 gegen 311 tok/s), kostete aber Schreibtempo ([USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)). Also auf der 1660 bei 2048 aufhören, auf der 2060 auch 4096 testen [Schluss].

**RTX 2060:** Die int8-Kernel gibt es ab sm_80 und über `dp4a` für Pascal und GTX 16. Die 2060 rechnet Prompts in fp16 [Quelltext] ([cuda/mod.rs](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cuda/mod.rs#L148-L183)). `STRATA_GEMM_FMA=1` gibt ihr den Weg der GTX 16, nimmt aber auch der Attention die Tensorkerne. Das kann langsamer sein. Ein Paper mit passenden Turing-Kernels fanden wir nicht.

## 16 GB RAM: die SSD könnte alles andere überdecken

| # | Idee | Karte | Berichtet, Hardware | Antworten anders? | Aufwand |
|---|---|---|---|---|---|
| 1 | **Schalter** `--kv q4`, `--cache-ram 1024` | beide | Fenster bei 256K: 2,7 GB ([#542](https://github.com/RustingStudio/RustingStrata/issues/542)) → 1,4 GB ([USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)). Tempo mit 16 GB nicht gemessen | q4: leicht | klein |
| 2 | **Schalter** `STRATA_COLD_KEEP=1` mit `STRATA_NO_PAGEOUT=1`; `--ple-rows disk` | beide | Nur für `--ple-rows disk`: liest 424 → 400, schreibt 2–3 % langsamer, GTX 1660 SUPER, 32 GB ([USAGE.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.0/docs/USAGE.md)) | nein | klein |
| 3 | **Paper** [Expert Tiering](https://arxiv.org/abs/2612.15161): vorhandene Experten rechnen, während fehlende laden. Verwandter Code: Fork [`3f899655`](https://github.com/helton-godoy/RustingStrata/commit/3f899655) | beide | Paper: 24,1 → 27,9 tok/s, DGX Spark, 188-GB-Modell. Fork: 17–21 % mit den Schaltern aus Zeile 2, GTX 1650, 32 GB | nein | mittel |
| 4 | **Paper** [SSD-LLaMA](https://arxiv.org/abs/2609.18110): Experten direkt und parallel lesen | beide | 2,6x und 4,1x gegen die eingeblendete Datei, RTX 5090, 16 GB RAM, viel größere Modelle | nein | groß |
| 5 | **Paper** [CECAR](https://arxiv.org/abs/2611.20119), [PSR](https://arxiv.org/abs/2610.34721): geladene Experten bevorzugen | beide | CECAR: 2,8 → 12,5 tok/s, RTX 5070 Ti, jeder Fehltreffer von der SSD. PSR: nur 1,25x mit Qwen3.6-35B-A3B | **ja** | mittel |

Die Experten passen neben Fenster und System nicht ganz in 16 GB. Liest die SSD 3 GB/s (Annahme), kostet jedes Prozent der Expertenzugriffe, das dort landet, etwa 1,5 ms je Token von rund 33 ms [Schluss]. Lange Prompts trifft es härter, weil jedes Stück fast alle Experten durchläuft. Größere Stücke helfen dann doppelt [Schluss].

**Eine Korrektur an unseren Notizen:** Sie nannten das Warten auf Seitenfehler als Hauptlücke. Version 1.9.0 meldet die fehlenden Experten einer Schicht aber schon gesammelt zum Lesen an, wenn das Modell nicht in den RAM passt [Quelltext] ([cpu_worker.rs](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/cpu_worker.rs#L156-L160)). Es fehlen: zuerst rechnen, was da ist, und ein Lese-Thread außerhalb der Rechen-Threads. Die großen Faktoren der Paper sind hier also nicht zu erwarten.

Ein Lichtblick: Eine GTX 1660 SUPER **mit 16 GB** liest etwa 550 und schreibt 50–53 tok/s, aber mit kleinerer 2-Bit-Datei und 128K ([qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660)).

## Was sich nicht zu bauen lohnt

- **Experten der nächsten Schicht auf die Karte vorausladen.** Selbst mit perfekter Vorhersage dauerten Anfragen über PCIe 3.0 1,65-mal so lange wie mit Rechnen auf der CPU ([Myla](https://arxiv.org/abs/2612.13878), alte Karten bis zur RTX 2080 Ti). Eine unserer Notizen sah hier eine Chance; die Messung wiegt mehr. Myla bestätigt damit den Aufbau, den RustingStrata schon hat.
- **Eine klügere Cache-Regel allein.** Abklingende Zähler sparten 14 % der Kopien gegenüber LRU ([2611.15842](https://arxiv.org/abs/2611.15842), L40S). RustingStrata zählt schon so.
- **Schnellere Kernel für lineare Attention.** Sie macht 1,5 % der Kartenzeit bei einem 32K-Prompt aus (GTX 1650, [PR 152](https://github.com/RustingStudio/RustingStrata/pull/152)).
- **Weniger Experten je Prompt-Token.** Auf Qwen3.6-35B-A3B bei kurzen Prompts langsamer ([2610.22454](https://arxiv.org/abs/2610.22454)).
- **Eigenes Entwurfsmodell oder ein zweiter, fest reservierter RAM-Speicher.** Das erste nimmt den Experten Platz weg [Schluss]. Das zweite hat der Autor zurückgenommen: 538 → 123–137 tok/s beim Lesen, anderes Modell, 30 GB RAM ([ee7bcf23](https://github.com/RustingStudio/RustingStrata/commit/ee7bcf23)).
- **Ganz auf 1.9.1 wechseln.** Auf einer GTX 1660 SUPER schrieb sie 51,2 statt 53,6 tok/s ([#656](https://github.com/RustingStudio/RustingStrata/issues/656)).
- **`--chunk dynamic` und `--arena` bei 16 GB.** Das erste war auf der GTX 1660 SUPER langsamer ([qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660)), das zweite braucht etwa 17 GB RAM.

## Testreihenfolge für jede Karte

Je Lauf nur eine Änderung. `rusting tune` probiert Stückgröße, Entwürfe, Expertentausch und Fenstersuche selbst, **nicht aber** `STRATA_COLD_KEEP`, `STRATA_NO_PAGEOUT`, `--cache-ram`, `STRATA_GEMM_FMA` und `--tail-skip`. Zwei seiner Zeilen sind irreführend: `STRATA_ADAPT_EVERY=16` ist bei `serve` schon der Standard, `4` heißt viermal so oft ([Quelltext](https://github.com/RustingStudio/RustingStrata/blob/5a9ed4acb884a80ab58a61ca6690895f8fae702a/src/gpu_model.rs#L5983-L5990)).

**GTX 1660**

```bash
m() { MEASURE_DIR=runs/measure/$1 bin/bun-engine measure rusting --ctx 262144 \
      --only "=$2" --fill 22500 -- "${@:3}"; }
# 1. Ausgangswert, zweimal: der Unterschied ist das Rauschen
m basis plain
m basis2 plain
# 2. Wohin geht die Zeit beim Lesen?
m zeiten plain --set STRATA_PF_PROF=1
# 3. Stückgröße, danach N auf den besten Wert setzen
m c1024 plain --chunk 1024
m c2048 plain --chunk 2048
N=2048
# 4. RAM: zuerst, wenn der Bericht viele GiB von der SSD zeigt
m kalt plain --chunk $N --set STRATA_COLD_KEEP=1 --set STRATA_NO_PAGEOUT=1
m ple plain --chunk $N --ple-rows disk
m cache plain --chunk $N -- --cache-ram 1024
m q4 "kv q4" --chunk $N
# 5. Schreiben
m mtp1 "mtp 1" --chunk $N
m tausch "mtp 1" --chunk $N --set STRATA_ADAPT_EVERY=4
m specfit "mtp 4, specfit" --chunk $N
# 6. Ändert Antworten leicht
m cpu plain --chunk $N --prefill-cpu
m suche plain --chunk $N --set STRATA_CUDA_QSA_GATHER=auto
# 7. Ändert Antworten: nur mit eigenem Qualitätstest
m weg "mtp 1" --chunk $N -- --tail-skip 6
```

**RTX 2060:** gleiche Funktion `m`, gleiche Schritte. Zusätzlich nach Schritt 2 und 3:

```bash
m fma plain --set STRATA_GEMM_FMA=1      # nach Schritt 2
m c4096 plain --chunk 4096               # in Schritt 3
# zum Schluss: Strata auf derselben Karte
bin/bun-engine measure qwen --only =strata --fill 22500 -- --main 0 --helpers none
```

Stecken beide Karten im PC, `--main N` mit der Nummer der 2060 anhängen, sonst nimmt der Starter die GTX 16. Der Strata-Vergleich lohnt, weil dessen Turing-Einstellungen auf einer RTX 2060 SUPER 30.000 Tokens in 18,1 statt 24,4 s verarbeiteten (Einzelläufe, [#10236](https://github.com/Niko1221/Strata/issues/10236)).

`--vram-margin 256` nur mit langem Prompt prüfen: Es brachte Tempo ([#656](https://github.com/RustingStudio/RustingStrata/issues/656)), doch erzwungene Reserven von 128 und 320 MB ließen anderswo lange Prompts abstürzen ([qwen4-gtx1660](https://github.com/nicoloproietti/qwen4-gtx1660)).

## Fazit: Zwei Messwerte entscheiden, welches Paper zählt

Zeigt `STRATA_PF_PROF=1` vor allem Kopierzeit, kommt `85ba5282` als Patch. Liest der PC beim Schreiben viel von der SSD, kommt Expert Tiering mit Fork `3f899655`. Ist beides klein, bleibt die CPU-Zeit für fehlende Experten, und SpecFit ist das erste Paper. Forks und Schalter stehen ausführlich im [README, „what others found“](../docs/rusting-research.md#faster-on-a-gtx-1660-or-rtx-2060-what-others-found).

Offen bleibt: Trefferquote und Zahl der Experten auf der Karte fehlen für unsere Datei bei 256K. Nichts hier wurde von uns auf einer Karte ausgeführt. Mehrere Paper kennen wir nur aus gelesenen Passagen, nicht vollständig.
