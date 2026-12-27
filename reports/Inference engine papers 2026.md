# Wenige populäre Paper helfen bun-engine direkt

Von den viel beachteten neuen Papern lohnen für bun-engine vor allem **SpecPilot** (getestet mit Muse-Glimmer-30B), **ReSink** (Kontextverdrängung bei hybriden Modellen) und **FreeToken** (als Vergleichsmaßstab, nicht zum Übernehmen). Der beste Treffer für mehrere Nutzer auf Consumer-GPUs, **BigRabbit**, hat dagegen keinerlei nachgewiesene Popularität. Keine der in den Notizen beschriebenen Messungen lief auf einer RTX 3060, kein Beschleunigungsfaktor ist also auf den Zielrechner übertragbar. Für die optionalen FPGA-Boards fand sich nichts, was Arbeit rechtfertigt. „Populär“ heißt hier Hugging-Face-Upvotes, GitHub-Sterne oder Übernahme in eine Engine (Stand 26.12.2026), Zitationszahlen wurden nicht erhoben. Kein Paper wurde vollständig gelesen. Die hier genannten arXiv-Nummern stehen weder im README noch in the plan in README.md oder docs/.

## Die Kandidaten fürs README auf einen Blick

„Exakt“ bedeutet laut Paper oder nach Einschätzung der Recherche unveränderte Ausgabe. „Auszüge“ sind ausgewählte Textstellen. „Nicht vermerkt“ heißt, dass die Notizen die Lesetiefe nicht festhalten, man sollte diese Zahlen vor dem Eintrag nachprüfen.

| Paper | Nutzen für bun-engine | Popularität | Gelesen | Exakt |
|---|---|---|---|---|
| [SpecPilot](https://arxiv.org/abs/2611.02501) | Muse: Draft-Bäume, 12-Bit-Format | 242 Sterne, 20 Upvotes | nicht vermerkt | ja |
| [ReSink](https://arxiv.org/abs/2612.32186) | 35B: stabile KV-Verdrängung | 71 Upvotes | Auszüge | nein |
| [FreeToken](https://arxiv.org/abs/2608.16157) | Vergleichsmaßstab für Offload | 18.144 Sterne, 109 Upvotes | Auszüge | nein |
| [BigRabbit](https://arxiv.org/abs/2612.22935) | mehrere Nutzer | **keine gefunden** | Auszüge, Abstract nachgeprüft | nicht geprüft |
| [HiState](https://arxiv.org/abs/2610.41508) | Agentensitzungen, Präfix-Cache | keine Zahl erfasst | Auszüge | ja (Einschätzung) |
| [DraftBridge](https://arxiv.org/abs/2612.23924) | Coding: Drafting aus dem Kontext | keine gefunden | nicht vermerkt | ja |

## Muse Glimmer: SpecPilot passt, DSpark und LiLiCorr brauchen erst ein Draft-Modell

**SpecPilot** verbindet Popularität und direkten Bezug am besten. Coding-Agenten stimmen darin den Speculative-Decoding-Stack je Deployment ab. Auf Muse-Glimmer-30B mit DFlash2-Drafter erreicht das Ergebnis **2,21x gegenüber dem Ausgangsstand**, und ein verlustfreies 12-Bit-Format vergrößert den KV-Pool 2,54-fach ([SpecPilot](https://arxiv.org/abs/2611.02501)). Gemessen wurde auf einer RTX PRO 6000. Der Code ist öffentlich und hat 242 Sterne ([GitHub](https://github.com/StargazerX0/SpecPilot)). Übertragbar sind vor allem die Ideen (Best-first-Draftbäume), die 12-Bit-Kernel wären deutlich mehr Arbeit. Ob das Format bei einer schon auf 3 Bit quantisierten Datei etwas bringt, ist offen.

llama.cpp kann inzwischen **DSpark** und **LiLiCorr**, beide verlangen aber ein Draft-Modell mit passendem Kopf, und bei DSpark werden derzeit nur Qwen3-Backbones unterstützt ([llama.cpp-Doku](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)). Die Recherche hat kein solches Modell für Muse Glimmer gefunden. DSpark ist mit [55 Upvotes](https://huggingface.co/papers/2607.05147) und einem [Repo mit 7,4k Sternen](https://github.com/deepseek-ai/DeepSpec) (es umfasst mehrere Drafter) bekannt, LiLiCorr hat [1 Upvote](https://huggingface.co/papers/2608.20530) und zählt nur wegen der Übernahme in llama.cpp.

Für Coding ergänzen zwei unbeachtete Arbeiten das vorhandene Drafting aus wiederholtem Text. **DraftBridge** sucht mit den ersten Draft-Tokens passende Stellen im Prompt und meldet 1,05 bis 3,83x beim Code-Editieren, ohne Training und mit CPU-Index ([DraftBridge](https://arxiv.org/abs/2612.23924)). **Oilbird** findet zusätzlich Stellen mit ähnlichen Hidden States und verlängert die akzeptierten Drafts um 24 bis 29 % ([Oilbird](https://arxiv.org/abs/2608.03839)). Beide brauchen Baum-Verifikation oder Zugriff auf Hidden States. Bevor man irgendetwas davon einschaltet, sollte man messen, ob die Verifikation mehrerer Tokens überhaupt billig ist: Auf Apple-Hardware wurden [3 von 5 Konfigurationen durch Speculation langsamer](https://arxiv.org/abs/2607.17283).

## Qwen4-35B: Mehrere Nutzer und 256K hängen am Speicher

**BigRabbit** trifft die Anforderung am genauesten. Die Engine wählt laufend, wie viele Anfragen gleichzeitig rechnen, weil Anfragezustand und Experten-Cache um denselben GPU-Speicher konkurrieren. Sie meldet **bis zu 1,75x Decode-Durchsatz gegenüber „Strata“** auf drei Consumer-GPUs ([BigRabbit, Abstract](https://arxiv.org/abs/2612.22935)). Laut Recherche sind es bei Coding-Agenten im Schnitt 1,39x, in einem Fall aber 0,93x, und die getesteten Karten waren RTX 4090, 5090 und A6000. Dass mit „Strata“ genau das Repository gemeint ist, das bun-engine nutzt, liegt nahe, ist aber nicht bestätigt.

Für hybride Modelle mit rekurrentem Zustand ist **ReSink** das populärste passende Paper ([71 Upvotes](https://huggingface.co/papers/2612.32186)). Wird Präfix-KV verworfen, der rekurrente Zustand aber behalten, bricht die Generierung in Wiederholungen. ReSink repariert die Grenzposition mit unter 0,7 % Aufwand ([ReSink](https://arxiv.org/abs/2612.32186)). Das zählt nur, wenn die Engine tatsächlich KV verdrängt, und gleicht dem vollen Kontext nicht aufs Bit. **HiState** ist die exakte Alternative für Agentensitzungen: rekurrente Checkpoints auf SSD, KV im schnellen Speicher, bis zu 5,73x bessere p99-Zeit bis zum ersten Token in vLLM ([HiState](https://arxiv.org/abs/2610.41508)). Speculative Decoding auf den rekurrenten Schichten verlangt ein Zurückrollen des Zustands, das [SpecLA](https://arxiv.org/abs/2607.16673) und [Twig](https://arxiv.org/abs/2608.01651) beschreiben. Beide haben kein Popularitätssignal und bedeuten großen Aufwand.

**FreeToken** ist das klar populärste Engine-Paper: [Paper des Tages mit 109 Upvotes](https://huggingface.co/papers/2608.16157) und [18.144 Sterne](https://github.com/FlashML-org/FreeToken). Es erreicht 77 bis 83 Tokens/s mit Qwen3.6-35B-A3B in BF16 auf einer RTX 5090 ([FreeToken](https://arxiv.org/abs/2608.16157)). Als Vorbild taugt es nur eingeschränkt, weil laut [IsoMoE](https://arxiv.org/abs/2611.27604) schon ein halbierter Experten-Cache alle 56 geprüften Ausgaben veränderte.

## Viel Applaus, wenig Nutzen: die übrigen populären Paper

Die folgenden Arbeiten wurden **nur als Abstract gelesen**. [Random Attention](https://arxiv.org/abs/2609.03430) ([93 Upvotes](https://huggingface.co/papers/2609.03430), 75 Sterne) verwirft zufällig KV aus der Denkspur und ist leicht zu bauen, verändert aber die Ausgabe. [Disaggregated Quantization](https://arxiv.org/abs/2609.26333) ([84 Upvotes](https://huggingface.co/papers/2609.26333)) nutzt getrennte Formate für Prefill und Decode und meldet in llama.cpp 1,78x schnellere Zeit bis zum ersten Token bei 8K, ebenfalls nicht exakt. [Why Gated DeltaNet Survives 4-Bit Quantization](https://arxiv.org/abs/2609.04098) ([80 Upvotes in der Monatsliste](https://paperpulse.ifsp.dev/month/2026-09)) zeigt, dass sich auch die rekurrente Hälfte eines 27B-Hybrids auf 4 Bit quantisieren lässt. Das spricht gegen übertriebene Vorsicht bei diesen Schichten, sagt aber nichts über 3 Bit, und das Format NVFP4 bringt auf einer RTX 3060 keinen Geschwindigkeitsweg.

[DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) hat mit [222 Upvotes](https://huggingface.co/papers/2609.19969) die höchste Resonanz in diesem Bereich, ist aber an die eigene Architektur gebunden. Dasselbe gilt für [MiniMax Sparse Attention 2](https://arxiv.org/abs/2612.07395), [Hierarchical Sparse Attention](https://arxiv.org/abs/2607.02980) und [Grouped Value Attention](https://arxiv.org/abs/2609.13285), die neu oder weiter trainierte Modelle brauchen. Upvotes messen hier Neugier, nicht Nutzen.

Bei den FPGA-Boards fehlt beides. Die nächstliegende Arbeit rechnet [eine einzelne DeltaNet-Schicht eines 369M-Modells in 11,15 ms pro Token](https://arxiv.org/abs/2611.18422), ohne Popularitätssignal. Ein Ergebnis mit mehreren PCIe-Boards für ein Modell um 35B wurde nicht gefunden. Auch Zwei-GPU-Paper bleiben außen vor, da der Zielrechner eine Karte hat.

## Fazit

Ins README gehören **SpecPilot, ReSink und FreeToken** als populäre Funde, dazu **BigRabbit, HiState und DraftBridge** mit dem ausdrücklichen Vermerk, dass ihre Popularität nicht belegt ist. Ein Filter allein nach Beliebtheit würde die zwei nützlichsten Ideen für mehrere Nutzer und Agentensitzungen streichen. Die Systempaper sind oft erst wenige Wochen alt, und „keine gefunden“ heißt meist nur, dass es keine Hugging-Face-Seite gab.

Der nächste sinnvolle Schritt ist messen statt weiterlesen: auf der RTX 3060 die Verifikationskosten je Draftlänge bestimmen, den besten Batch für zwei bis vier Anfragen unter Strata suchen und prüfen, ob Strata bei 256K überhaupt KV verdrängt. Die letzte Antwort entscheidet, ob ReSink für diese Engine relevant ist. Ungeprüft blieb außerdem, ob die Ergebnisse mit Qwen3.5 bis 3.8 auf Qwen4-35B-A3B übertragbar sind. Die Suche war nicht vollständig.
