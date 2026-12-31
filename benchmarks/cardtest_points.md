# Offene Punkte aus Issue #93, die eine Grafikkarte brauchen

Stand des Issues: 31.12.2026, 17:40 UTC. Die Nummern zählen die offenen Kästchen in ihrer Reihenfolge: `B...` im Text des Issues, `1...` im Kommentar Teil 1, `2...` im Kommentar Teil 2.
Die Einordnung ist eine Lesart des Textes. Die übrigen der 740 offenen Kästchen sind als ohne Grafikkarte eingeordnet (Code, Doku, Entscheidungen, reine CPU- oder Board-Arbeit, alte Branch-Namen) und stehen hier nicht.

391 Punkte: 147 in Tests, 24 davon nur teilweise, 244 offen. Die Tests: [cardtest_cases.py](cardtest_cases.py).

## In einem Test

| Punkt | Test | Rest, der offen bleibt | Kurztext |
|---|---|---|---|
| B002 | FT-DIET |  | `featuretest --only diet`: "diet ended by itself" (the only failing feature, iterations 1-4) |
| B006 | N-TUNE |  | Finish `rusting tune`: the run in use is not complete. Best in the `--quick` tries: 2048-token ... |
| B007 | N-TUNE | die Erklärung bleibt offen | Explain why "as set up" (53.2 write, 616 read) beat the tune's best (51.6 / 523) |
| B008 | RS-SSD | 16-GB-Grenze und vmstat bleiben offen | `vmstat 1` beside `bench rusting --fill 60000`, each PC held to 16 GB: is the SSD read during a ... |
| B009 | LL-BATCH |  | Larger batch in llama.cpp (`-b 4096 -ub 4096`: 32K prompt in 80 instead of 208 s on an RTX 3060): ... |
| B012 | FT-VISION |  | Pictures with Qwen4 on RustingStrata (how): does a real photo get a right answer on the GTX 1660, ... |
| B013 | MUSE-RS |  | Muse on RustingStrata, its standard engine (how, and its limits): does it answer, and how fast ... |
| B015 | MUSE-USERS |  | Muse with several users: `muse --users N` was checked with a tiny model and simulated boards only ... |
| B016 | MUSE-DFLASH |  | Muse with Meta's draft file: `download muse-dflash`, then `muse --dflash`. Drafting with a plain ... |
| B021 | RS-MATRIX | nur auf der eingebauten Karte | GTX 1660 with 16 GB of RAM and our patches: `rusting build`, `rusting tune --quick`, `rusting ... |
| B022 | ENG-22K |  | Both engines on the same new prompt: `measure rusting --only =plain --fill 22500`, `measure qwen ... |
| B023 | N-TUNE | Swap vorher leeren bleibt Handarbeit | RTX 2060 again, swap emptied before: `rusting tune`. Decides whether two drafts (41), SpecFit (43) ... |
| B025 | FT-CLUSTER |  | Laptop and server together: `cluster --rusting me@laptop` against one server on each. Decides which ... |
| B026 | RS-NOCPU |  | How busy is the real PC, and does the CPU's help pay off? `bin/bun-engine rusting load` with `start ... |
| B027 | FT-DROP | ein Tag mit einem Agenten bleibt offen | Does the pause go away when thinking leaves a chat? `start rusting --drop-thinking` and a coding ... |
| B028 | ENG-22K |  | Both engines on the same new prompt, freshly started: `measure rusting --only =plain --fill 22500` ... |
| B029 | ST-PIECES |  | Does a GTX 16 read long prompts faster piece by piece with Strata? `strata run` sets it since 29 ... |
| B032 | LL-START | Lauf über Stunden: nur 1 Stunde | llama.cpp with our patches on the same PC, and a run over hours for stability (both announced in ... |
| B034 | ST-PROMPT |  | Run the prompt tuner: `strata build` (long), then `strata tune --prompt`. It reads prompts of 8,000 ... |
| B035 | N-TUNE |  | RustingStrata's patches on a card: 01 to 24 are measured on an RTX 2060 (what each gave). Open: ... |
| B036 | RS-MATRIX | nur auf der eingebauten Karte | RustingStrata on this PC (GTX 1660, 16 GB): `rusting build`, `rusting tune`, `rusting check`, then ... |
| B037 | ST-MATRIX |  | Where the time goes: are expert reads from RAM or the SSD the limit? `measure qwen` reports RAM, ... |
| B038 | ST-MATRIX |  | Strata's `--ram file` against `--ram all`: RAM in use and tok/s; `measure qwen` has both. With 16 ... |
| B039 | RS-LONG |  | A full 256K window. A prompt of 206,523 tokens is the longest so far: 22.7 minutes to read with ... |
| B040 | N-TUNE |  | DFlash2 against MTP drafts, with RustingStrata: `download dflash2`, then `rusting tune` (what is ... |
| B041 | LL-TANDEM |  | llama.cpp with tandem.cpp's changes (`tandem-server`, patches) against Strata: same model file and ... |
| B043 | RS-PROFILE | nur RustingStrata, nur Prompt-Lesen | Time each phase on the 1660 in every engine: loading, reading the prompt, fetching experts (RAM, ... |
| B051 | RS-MATRIX | nur mit der genannten Karte aussagekräftig | RustingStrata on a 12 GB card in a PC with 16 GB of RAM, or version 1.9 on any RTX 3060 |
| B052 | RS-MATRIX | nur mit der genannten Karte aussagekräftig | our file with a 256K window on an RTX 2060 in any engine, or on an RTX 3060 in RustingStrata |
| B053 | N-TUNE |  | the gather switch on a GTX 16 or RTX 20 card, or with the window in RAM |
| B054 | RS-USERS |  | several chats that share a step on a 6 GB card |
| B055 | N-TUNE |  | drafts at a normal temperature on these three cards, in RustingStrata |
| B056 | ST-OWN |  | What is built already, on the GTX 1660 again: `strata tune --own` tries DraftBridge and the draft ... |
| B061 | ST-PIECES |  | RTX 3060, reading: try `strata run -- --prefill 8192`; 12 GB leaves more room for big pieces than a ... |
| B066 | ST-BASE |  | 2. Baseline with the tuned settings and our own build: `bench --runs 5 --json`, plus a fixed set of ... |
| B071 | ST-MATRIX |  | `strata setup`, `strata run`, `strata tune`, then `bin/bun-engine measure qwen` (also behind a long ... |
| B074 | ST-OWN |  | `strata tune --own`: are the fork kernels faster, and the answers the same? |
| B075 | GLIMMER |  | First run of `muse --glimmer15`: does 256K fit, how fast is it? |
| B082 | LL-START |  | `bin/bun-engine start qwen --llama`: does it answer? |
| B084 | MUSE-PLAN |  | Muse (#17) on llama.cpp: `muse --ctx 262144 --dry-run`; does it load within 16 GB of RAM? With and ... |
| 1002 | VOICE | nur `voice measure` | Laptop first: `bin/bun-engine voice` has to run on the real PCs. |
| 1011 | SPEAK |  | `speak measure`: time to the first audio, speed, memory. Then `bench` alone and during `speak ... |
| 1048 | VOICE |  | `voice measure` dort, und `bench` während des Sprechens: kostet es das Modell Tempo? Reichen die 16 ... |
| 1050 | FT-CLUSTER | nur zwei PCs | Measure the cluster path (`cluster --rusting`) on the three PCs. Ideas, none tried: route by size, ... |
| 1057 | CL-DRY |  | `cluster tune --dry-run` leaves every PC out: the error from that PC is now shown (fbe2c14); the ... |
| 1060 | N-CLUSTER |  | `cluster tune` and `pool tune` now report CPU, RAM, disks, network and card per PC (66603cd). ... |
| 1066 | N-CLUSTER | `rusting build` auf allen PCs bleibt offen | To measure on real PCs: `git pull && bin/bun-engine rusting build` on all three (tower: inside the ... |
| 1078 | N-TUNE |  | Experts fixed in RAM (`STRATA_RAM_SET`, patch 49): faster? Others measured 8-48 %; reading past the ... |
| 1085 | FT-AHEAD |  | One agent: `start rusting --shelf 8` and `rusting ahead` (also in #95) |
| 1086 | RS-USERS |  | Several tasks: `start qwen --users 4` (others: 1.2-1.3 times the total on an RTX 3060; no figure ... |
| 1087 | RS-CHUNK |  | RTX 2060, long prompts: pieces of 4,096 read 605 instead of 416 tok/s (one start) (also in #95) |
| 1089 | RS-LOAD | `logs --day` nach einem Tag bleibt offen | Measure for real: `rusting load` with the server running, and `logs --day` after a day (also in #95) |
| 1090 | N-CLUSTER |  | First real run of `cluster tune` on the three PCs, before anything changes: the baseline. (also in ... |
| 1095 | N-CLUSTER |  | After each step: run `cluster tune` again and write the figures here. Keep what is faster, drop the ... |
| 1096 | CL-DRY |  | `cluster tune` erklärt pro PC den Ausschlussgrund korrekt (VRAM belegt vs. Versionsdifferenz vs. ... |
| 1098 | N-IDLE |  | Je PC unter Last: CPU je Kern, RAM (belegt, frei, Swap), SSD (gelesen MB/s, Wartezeit), Netz ... |
| 1108 | N-IDLE | idletest zeigt nur den Durchsatz | Messen, ob Gigabit bremst (rechnerisch bei etwa 1.800 tok/s Lesen); Kompression oder 2,5 GbE nur, ... |
| 1110 | N-IDLE |  | Für jeden PC steht, welcher Teil der Hardware der Engpass ist und wie viel frei bleibt. |
| 1112 | N-IDLE |  | Kein PC swappt; Antworten ändern sich nur mit eigenem Schalter. |
| 1126 | FT-CLUSTER |  | The cluster path (`scripts/launchers/rusting_cluster.py`, model split over PCs with `--rpc`) with ... |
| 1127 | CL-DRY |  | Fragen: |
| 1128 | CL-DRY |  | 2060: Das Pool-Mitglied selbst belegt die Karte (5241/6144 MiB). Heißt das, der Pool für Tune ... |
| 1129 | CL-DRY |  | 1660/3060: SSH funktioniert (beide mit `BatchMode=yes` ohne Passwort: `ssh … true` Exit 0, Repos ... |
| 1137 | FT-AHEAD |  | An agent alone: `start rusting --shelf 8` and `rusting ahead`. They aim at the reading, the largest ... |
| 1138 | RS-USERS |  | Several tasks or people: `start qwen --users 4`. On an RTX 3060 four chats wrote 1.2 to 1.3 times ... |
| 1139 | RS-CHUNK |  | Long new prompts on the RTX 2060: pieces of 4,096 tokens read 605 instead of 416 tok/s, and in that ... |
| 1142 | N-TUNE |  | The night: `night` tunes each PC by itself. `later` does one task after the other and so uses one ... |
| 1143 | RS-LOAD | `logs --day` nach einem Tag bleibt offen | Measure it for real, on each PC with its server running: `bin/bun-engine rusting load`, and after a ... |
| 1146 | RS-USERS |  | What do several chats write together on 6 GB? Figure 5 decides whether `--users N` is worth ... |
| 1147 | RS-LOAD |  | How long does the card wait while one chat writes? Figure 7 leaves about two thirds of the time ... |
| 1153 | N-IDLE |  | Die RTX 3060 gilt die ganzen 10 Minuten als "at work": 14 % Auslastung, 32 MB/s PCIe, 41 W, ohne ... |
| 1154 | N-IDLE |  | Die Rollentexte im Report passen nicht zur tatsächlichen Aufteilung: "this PC ... computes the ... |
| 1155 | N-IDLE |  | Freier VRAM im Leerlauf: 2060 nur 0,9 GB, 3060 3,6 GB, 1660 2,2 GB. Schluss] Die Aufteilung (38 % / ... |
| 1157 | ENG-22K |  | Die 3060 ist allein die langsamste Karte, obwohl sie die stärkste ist. Die Logs nennen: Swap 2,7 ... |
| 1158 | RS-MATRIX |  | `mtp 1` ist auf dieser Karte schneller als die getunte Standard-Config (40.2 vs. 35.4) — wäre ein ... |
| 1160 | N-TUNE |  | `rusting tune` probiert Entwürfe am Ende noch einmal, misst Start und Bestes erneut und warnt bei ... |
| 1161 | RS-MATRIX |  | Aufschlussreich wäre nach dem Leeren des Swaps: `measure rusting --only tuned` und `measure rusting ... |
| 1165 | RS-SSD | 16-GB-Grenze und vmstat bleiben offen | Measure: `vmstat` as above on both PCs, each held to 16 GB of RAM. |
| 1166 | FT-CLUSTER |  | One model on two PCs: The first run of `cluster --rusting` on the two PCs, with UD-IQ3_XXS or with ... |
| 1167 | N-TUNE |  | Experts in RAM: the fixed set is built as a try of `rusting tune` (`STRATA_RAM_SET`, patch 49). Is ... |
| 1174 | LL-BATCH |  | llama.cpp `-b 4096 -ub 4096`: 32K-Prompt 208 s → 80 s (~2,6x) auf RTX 3060. |
| 1178 | FT-DIET | das Beheben ist Code-Arbeit | `featuretest --only diet` fixen (einziger Feature-FAIL, reproduzierbar). |
| 1180 | N-TUNE |  | Tune-Lauf zu Ende bringen (er ist abgebrochen; 2048-Batch + eigener Buffer ist Kandidat). |
| 1181 | RS-SSD |  | #91-Messung (`vmstat bi`) auf 2060+3060, dann `cluster --rusting` erster echter Lauf. |
| 1184 | FT-CLUSTER |  | First real run of `cluster --rusting` (one model on two PCs), with UD-IQ3_XXS or the abliterated ... |
| 1215 | RS-USERS |  | Nie auf einer echten Karte gelaufen, nur mit Platzhaltern und auf der simulierten Karte. Messwerte ... |
| 1233 | RS-DENSE |  | ✔ `STRATA_ROWS_DENSE` (Patch 56) unterscheidet sich erst ab 65536 Zeilen. Zusammen mit ... |
| 1282 | ST-TUNE |  | `strata tune` for this card. |
| 1283 | ST-MATRIX |  | Compare `--kv q4_0` (less memory, answers change a little). (also in #16) |
| 1284 | ST-MATRIX |  | `measure qwen`: tok/s new chat and full window, RAM and swap use. (also in #16) |
| 1285 | ST-TUNE |  | `strata tune` for this card (including `STRATA_SM75_PERF` and `STRATA_Q8_V70`). |
| 1286 | ST-TUNE |  | `strata tune` for this card. |
| 1287 | ST-MATRIX | nur die Prompts von `measure` | Baseline: `bin/bun-engine strata setup`, `strata tune`, `measure qwen`: tok/s for chat and code, ... |
| 1288 | ST-MATRIX |  | Are expert reads from RAM/SSD the limit? |
| 1289 | ST-OWN |  | Own build: `strata build`, `strata tune --own`, measure with the same prompts. |
| 1290 | ST-OWN |  | DraftBridge on and off: faster, and the same answers? |
| 1292 | RS-LONG |  | `--ctx 262144`: does it load, and how fast is a nearly full window? |
| 1293 | LL-TANDEM | nur über die measure-Zeile, nicht `tandem MODEL.gguf` | `bin/bun-engine tandem MODEL.gguf` (after `bin/bun-engine build`), and compare with Strata on the ... |
| 1295 | RS-MATRIX |  | Measure on the card: `rusting build`, optionally `rusting tune`, then `measure rusting`; send back ... |
| 1296 | RS-MATRIX |  | Find the limit: are expert reads from RAM/SSD what slows it down? The report shows GiB read from ... |
| 1299 | RS-CHECK |  | Exact output: compare with drafting off. `measure rusting` compares the answers to four questions; ... |
| 1300 | RS-LONG |  | Volllauf-Benchmark mit 256K Tokens ausstehend (Prefill ~35 min bei Rusting, ~35 min bei Strata). |
| 1317 | RS-LONG |  | 190K-Long-Context-Test (Hermes-Kompression greift ab ~190K) mit MTP an/aus |
| 1318 | LL-START |  | llama.cpp-Fork-Build (Patches 01–14) + Benchmark im selben Container |
| 1319 | FT-ENDURANCE |  | Stabilitäts-Check über längeren Lauf |
| 1320 | RS-LONG |  | Noch offen, steht im Plan: 190K Tokens, llama.cpp mit unseren Patches auf deinem PC und ein langer ... |
| 1321 | LL-BATCH |  | Prefill-Batchgröße: `--prefill 4096` ist fix. Externer Hinweis (YouTube, ungeprüft): `-b 4096 -ub ... |
| 1322 | RS-KNOBS |  | KV-Cache-Resident-Größe: `--kv-resident 32768` — bei 6 GB VRAMmaybe zu klein/groß? Wirkung auf ... |
| 1323 | ENG-22K |  | `--kv int8` vs. q8: RustingStrata lief mit `--kv q8 --kv-host all`. Ist die KV-Präzisierung der ... |
| 1324 | RS-CHUNK |  | Chunk-Strategie: RustingStrata-Nutzung `--chunk 512`. Wie wirkt das auf der bun-Seite? |
| 1325 | RS-KNOBS |  | VRAM-Reserve: 512 MiB Reserve — lässt sich bei 6 GB Karte weniger reservieren, um mehr für ... |
| 1326 | ENG-22K |  | Messreihenfolge vorschlagen (eine Variable pro Messung, 22.5K-Prompt wie bei Rusting-Referenz), ... |
| 1327 | RS-LONG |  | Noch offen: eine Wiederholung und die Lesegeschwindigkeit bei langen Prompts. |
| 1329 | RS-LONG |  | MTP an/aus im Direktvergleich (190K-Kontext) |
| 1330 | RS-LONG |  | ~190K-Kontext-Lauf + Stabilitäts-Check (Dauerlauf) |
| 1331 | FT-ENDURANCE |  | RAM/VRAM-Endwerte unter Dauerlast |
| 1333 | LL-START |  | Die neuen Einstellungen liefen noch auf keiner Karte. Ob sie bei dir wirklich schneller sind, zeigt ... |
| 1335 | DS-START |  | 100B+ model on three cards: try DeepSeek V4.1 Flash with our RustingStrata first (built, never run ... |
| 1336 | MUSE-ROWS |  | Muse (RTX 3060): compare 3-bit in Strata with llama.cpp; first run and measurement of the ternary ... |
| 1342 | ST-BASE |  | First compare with `strata run` and `bench`; stop there if that is fast enough. |
| 1345 | DS-START |  | DeepSeek on the RTX 3060 PC alone (`download deepseek`, `rusting build`, `rusting run --deepseek`): ... |
| 1353 | MUSE-ROWS |  | Compare on the card: `strata setup --muse`, then `measure muse`: "3-bit in Strata" beside ... |
| 1354 | MUSE-ROWS |  | First run: check the free memory (`nvidia-smi --query-gpu=memory.free --format=csv`), `download ... |
| 1355 | MUSE-ROWS |  | Measure: `bin/bun-engine measure muse`, then send back `runs/measure/muse.md`. It runs 16K to 256K, ... |
| 1356 | MUSE-ROWS |  | Compare with 3-bit and with drafting from files: `download muse-fast` and `download muse-iq3` ... |
| 1359 | MUSE-ROWS |  | For more tok/s (13.5 GB download; `unset MUSE_MODEL` first if it is still set from the IQ3 steps): |
| 2006 | MUSE-PLAN |  | `muse --ctx 262144 --dry-run` and `--plan-compare` for this card. (also in #17) |
| 2007 | MUSE-ROWS |  | Check that 256K loads within 16 GB RAM, without swapping. (also in #17) |
| 2008 | MUSE-ROWS |  | Measure with and without `--kv-host`, short and long prompt. (also in #17) |
| 2009 | MUSE-DFLASH | Prompt-Lookup bleibt offen | Try a draft model and prompt lookup; keep only what is faster. (also in #17) |
| 2010 | MUSE-ROWS |  | Check whether upstream Strata's Muse engine runs on this card (PLAN.md section 7). (also in #17) |
| 2011 | MUSE-PLAN |  | `muse --ctx 262144 --dry-run` and `--plan-compare` for this card (sm_75 build). |
| 2020 | SPEAK |  | Measure on the PC: time to first audio, real-time factor, RAM, and the effect on the chat model ... |
| 2039 | FT-TALK |  | Run `pool talk` (two Qwen4 talk in vectors, JEPA listens) on the PC: what the check before the ... |
| 2062 | ST-BASE |  | Baseline ohne LuckySpec messen. |
| 2063 | ST-BASE |  | Speculative Decoding ohne Pruning messen. |
| 2073 | ST-BASE |  | Priorität 1: Reale Strata-Baseline auf der RTX 2060 herstellen. |
| 2115 | RS-MATRIX | nur RustingStrata | Measure first (commands per card): `` the 28-32 tok/s come from a PC with a Ryzen 5 2600, a SATA ... |
| 2116 | RS-USERS |  | Next: measure on a card, first `--parallel 1, 2, 4` without the switches, then with them. `rusting ... |
| 2122 | ST-BASE |  | 0. Compare first: `bin/bun-engine strata run`, then `bin/bun-engine bench`. If that is already fast ... |
| 2146 | RS-MATRIX | 16K nicht eigens, nur die eingebaute Karte | 007 HW] RTX 2060 allein messen, beide Engines, 16K und 256K. Fertig, wenn die JSON-Dateien ... |
| 2147 | RS-MATRIX | 16K nicht eigens, nur die eingebaute Karte | 008 HW] GTX 1660 allein messen, sonst wie 007. Nach: 002 (also in #61, #85) |
| 2148 | LL-TUNE |  | 009 HW] Beide GPUs mit `tune` messen. Fertig, wenn `tune.json` vorliegt. Nach: 002 (also in #61, ... |
| 2205 | RS-KNOBS |  | 066 Kontextspeicher: Kosten von `q4_0`, `q8_0`, `f16` in Tempo und Qualität bei 64K und 256K. Nach: ... |
| 2224 | MUSE-2CARDS |  | 085 HW] Muse mit echter Datei auf zwei GPUs ohne Boards messen. Nach: 002 (also in #61, #85) |
| 2240 | RS-MATRIX |  | 009 Messen, wie schnell die GPUs heute wirklich sind. |
| 2250 | FT-BASIC |  | From #114: b304019, d1f8202, 4b96ba1, 4752c43, c7beaa7, 6c06431, e2a5158, 5bc8bf7 are on `main`, ... |

## Offen: läuft nicht von selbst

### Programm, Test oder Werkzeug muss erst geschrieben werden (105)

| Punkt | Kurztext |
|---|---|
| B014 | Muse image input: `muse --mmproj FILE` is not tested. |
| B033 | Tuning without loading the model again for each try (#34). Both engines read their switches once, ... |
| B042 | Later, only if drafting or expert reads are the limit: SpecFit for Strata, H-OPT. Speed factors ... |
| B044 | Where one part of the slower engine is clearly faster, port only that part to the faster one as its ... |
| B046 | RTX 2060: port Strata's fused prompt kernels, only if reading is still too slow after `rusting ... |
| B047 | llama.cpp's hyper-connection kernels: small. |
| B049 | llama.cpp's `--moe-cache-fit` and `--moe-cache-host-mib`: meant for too little RAM (its document); ... |
| B057 | HybridSpec or LibraSpec for Strata, only if `STRATA_SPEC_COST` leaves something on the table. ... |
| B058 | Smaller snapshots (PrefixChain or Tail-Replay): reopen old chats without reading the whole prompt ... |
| B059 | XGrammar-2 for tool calls: constrains the output, so that a call is always valid. |
| B060 | DraftBridge for Muse. It exists for Qwen4 only. |
| B062 | CCAMoE, the missing half: load the experts that the check will need while the draft is made. The ... |
| B064 | DuoServe-MoE is not built; its neighbour Ostinato is (patch 23), without a gain on an RTX 2060. |
| B065 | LiteTopK, a faster window search: about 1 % of the time of a 22K prompt, perhaps 10 % at a full ... |
| B067 | 3. Count first. `analyze.py summary` on Strata's route dump, `analyze.py prune` on a llama.cpp ... |
| B068 | 4. CoPrune as a switch, off by default: per check window, skip the experts that matter least, ... |
| B070 | 6. Optional: the CoPrune-Cost variant, then the paper's guard (DriftGuard) if answers get worse. |
| 1003 | Vui Nano instead of Piper (English only so far): build and measure its C build, pin commit and ... |
| 1009 | Only if vui-tts itself is still wanted: a CPU path for its speech (upstream), or a video memory ... |
| 1012 | C-Build an einem festen Commit lesen, bauen und messen: Tempo gegenüber Echtzeit, Zeit bis zum ... |
| 1013 | `voice setup` und `download`: Commit und Gewichte festnageln, mit SHA-256 prüfen, vor dem Download ... |
| 1014 | `voice.py` und `voice_models.py`: `--voice vui`, Standard für Englisch |
| 1015 | Web-Seite Voice, `docs/extras.md`, `tests/checks/voice_check.py` |
| 1016 | Sobald Vui Deutsch kann: auch für Deutsch Standard, Piper und Thorsten entfernen |
| 1017 | `voice` mit Vui spricht, während RustingStrata auf demselben PC läuft, ohne dass der Grafikspeicher ... |
| 1018 | der erste Ton auf echten PCs nicht später kommt als mit Piper (beides messen) |
| 1044 | VRAM-Budget für RustingStrata: Flag wie `--vram-budget <MB>` oder `--reserve-for <MB>`, das Rusting ... |
| 1045 | CPU-Fallback für vui-tts TTS (upstream bzw. Doku): `VUI_TTS_DEVICE=cpu` bzw. Torch-CPU-Pfad in ... |
| 1046 | Doku/Recipe für 6-GB-Karten: welche Kombi aus `--ctx`/`--parallel`/`--kv`/Offload mit vui-tts ... |
| 1051 | Not built: drafts (guessing words ahead) with `--hand-over` when 2 or more chats run, as by default ... |
| 1052 | For 2 or more chats, `rusting.py` sets neither `--mtp` nor `STRATA_PARALLEL_DRAFTS` with `--rpc`. ... |
| 1053 | Built: all three PCs compute at once while 3 or more chats write (`cluster --rusting --stages`, ... |
| 1072 | `pool tune`: add a single-PC baseline so that the result says whether the pool beats the best PC ... |
| 1073 | Route by size: keep one PC (the 3060 reads fastest) for short questions, long chats elsewhere. Try ... |
| 1074 | Split the prefill of a long prompt over several PCs: reading is where the 3060 is far ahead (1070 ... |
| 1075 | A second PC as the drafter for guessing words ahead, if the network is fast enough. |
| 1076 | Measure the cluster path on these PCs and bring it into `pool tune`. |
| 1077 | Repeat each try several times, with other jobs stopped, so that a gain larger than the noise can be ... |
| 1079 | Read a long new prompt on the other PC's faster card and send the state over (about 0.4 GB for ... |
| 1080 | Ask the SSD earlier while writing: a small predictor as a hint only (not built) (also in #95) |
| 1081 | Send the first token before cleaning up (estimate: 0.1-0.15 s a request, 1-1.5 s with SSD reads) ... |
| 1082 | Room on the card by what a layer costs the CPU (estimate: 0-2 % writing) (also in #95) |
| 1083 | Expert statistics for each chat (estimate: 1-4 %, can also lose) (also in #95) |
| 1084 | Only `--model abliterated`: BF16 hyper-connections as Q8_0 (estimate: 5-9 % writing on the GTX ... |
| 1091 | For each try and each PC, note: watts of the card (`nvidia-smi` shows about 100 % also while it ... |
| 1093 | The helpers answer later, like the first worker (`ask`, then `take`), for steps and for pieces of a ... |
| 1094 | With a switch, off until measured; the same answers as without; checked with ... |
| 1101 | `--threads` je PC in `cluster tune` probieren (also in #110) |
| 1102 | Wartende CPUs beschäftigen: nächste Experten vorbereiten, Embeddings/JEPA oder Voice auf diesen ... |
| 1103 | Prüfen, ob Experten, die nicht auf der Karte liegen, auf der CPU jedes PCs schneller sind (also in ... |
| 1104 | Größe des Experten-Caches je PC nach freiem RAM einstellen und in `cluster tune` probieren (also in ... |
| 1105 | Freies RAM für verdrängte Chats nutzen (`--cache-ram`), ohne dass ein PC swappt (also in #110) |
| 1107 | Experten der eigenen Schichten im Voraus lesen, während ein anderer PC rechnet (also in #110) |
| 1109 | Mehrere Chats bzw. Stufen gleichzeitig, damit keine Karte wartet (siehe #83, Teil C) (also in #110) |
| 1144 | Can a chat move to another PC as a file? By 12 this is the largest single factor, 50 to 130 times ... |
| 1145 | When does moving pay at all? The median wait was only 40 seconds, the longest 15 minutes. The pool ... |
| 1168 | Reading on the other PC: A long new prompt read on the other PC's faster card, and its state sent ... |
| 1169 | Asking the SSD earlier while writing: While the model writes, a very small predictor names the ... |
| 1170 | Send the first token before cleaning up. Today it comes after the prompt's buffer has shrunk and ... |
| 1171 | Room on the card by what a layer costs the CPU, not in equal shares (`expert_cache.rs`). Estimate: ... |
| 1172 | Expert statistics for each chat instead of one for all. Estimate: 1 to 4 % writing, can also lose. |
| 1173 | Only for `--model abliterated`: if its hyper-connections are in BF16, turning them into Q8_0 while ... |
| 1294 | Later, only if drafting or expert reads are the limit: SpecFit for Strata, H-OPT (arXiv 2612.35846). |
| 1297 | Tree verification in the engine, built once for both (the GDN state has to fork per branch). |
| 1298 | SpecFit branch choice with the expert cost measured on this card. Partly: `rusting run --specfit` ... |
| 1328 | Nicht umgesetzt: Das Modell wird weiterhin für jeden Versuch neu geladen. Beide Engines lesen diese ... |
| 1338 | Swarm of small models (#102): first find out whether it beats one large model; then design, command ... |
| 1344 | Muse, Messvorschlag: teure TQ1_0-Dekodierung und viele Host-Umläufe. |
| 2023 | Lohnt Schwarm überhaupt gegen ein großes Modell? Messen: gleiche Aufgabe, |
| 2028 | Ein Demo-Lauf auf dem Cluster: Aufgabe in Teilaufgaben zerlegen, an 2-3 PCs |
| 2034 | Baselines: CoT at a fixed token budget, and answering directly. Accuracy, tokens per answer, ... |
| 2036 | Evaluate on a test set never used for tuning (ProntoQA first, then a GSM8K subset), 3 seeds or ... |
| 2059 | Tatsächliche Router-/Top-k-Expert-Stelle in Strata identifizieren. |
| 2060 | Profiling-Hook integrieren. |
| 2061 | Expert-IDs, Router-Gewichte, Layer, Token, Cache-Hits und Laufzeiten erfassen. |
| 2064 | CoPrune optional implementieren. |
| 2065 | Verschiedene Pruning-Budgets vergleichen. |
| 2066 | Performance und Coding-Qualität auswerten. |
| 2074 | Priorität 2: Expert-Routing und Expert-Kosten messen. |
| 2075 | Priorität 3: LuckySpec/CoPrune implementieren und gegen die Baseline testen. |
| 2076 | Priorität 4: Cost-aware Expert-Auswahl als eigene Erweiterung untersuchen. |
| 2114 | Several PCs: test that a hand-over gives the same tokens (Plait). |
| 2127 | 5. GPU program for the most used experts, a kernel that stays on the GPU. Gain (estimate): code ... |
| 2140 | The measurement gate on one real card (phase 6 of the GPU pool): until then the split for several ... |
| 2143 | 004 Zeit je Token zerlegen (GPU, Übergabe, Boards, Upload, Sampling), abschaltbar. Fertig, wenn die ... |
| 2149 | 010 HW] PCIe-Durchsatz und Latenz GPU↔RAM bei 8 KB, 72 KB und 1,2 MB messen. Nach: 006 (also in ... |
| 2150 | 011 HW] Übergabezeit GPU→CPU→GPU je Schicht messen (im Modell 0,1-0,2 ms angenommen). Nach: 004 ... |
| 2151 | 012 `estimate_tps.py` mit 007-011 neu eichen. Fertig, wenn das Modell die Messungen auf 10 % trifft ... |
| 2166 | 027 HW] DFlash2-Annahmequote für Deutsch, Code und Bearbeiten bei `DFLASH_N` 1-7 messen, ohne ... |
| 2181 | 042 HW] Zeit je Operationsart auf der RTX 2060 profilieren. Nach: 041 (also in #61, #85) |
| 2184 | 045 Hyper-Connections (`hc_*`): Norm, `down`, `up` zu einem Kernel. Nach: 044 (also in #61, #85) |
| 2185 | 046 RMS-Norm plus Skalierung zu einem Kernel. Nach: 044 (also in #61, #85) |
| 2186 | 047 Delta-Net-Block: kleine Zwischenschritte zusammenfassen. Nach: 044 (also in #61, #85) |
| 2187 | 048 Router: Matrix, Top-8 und Softmax zu einem Kernel. Nach: 044 (also in #61, #85) |
| 2188 | 049 Shared Expert: Gate, Up, SwiGLU, Down zu einem Kernel. Nach: 044 (also in #61, #85) |
| 2189 | 050 Attention-Vorbereitung: Q/K-Norm und RoPE zusammenfassen. Nach: 044 (also in #61, #85) |
| 2190 | 051 Acht Experten einer Schicht in einem Kernel statt in mehreren rechnen. Nach: 044 (also in #61, ... |
| 2192 | 053 Prüfen, ob CUDA-Graphen oder gebündelte Starts die Startkosten senken. Kleiner Einzeltest ... |
| 2193 | 054 HW] Jede Zusammenfassung einzeln messen, nur behalten ab 1 % Gewinn. Nach: 045-053 (also in ... |
| 2194 | 055 Korrektheitstest: jeder neue Kernel gegen die Einzeloperationen, relative Abweichung unter ... |
| 2237 | 098 Qualitätsprüfung: Original gegen schnellste Einstellung, KL-Divergenz und echte Aufgaben. Nach: ... |
| 2241 | 027 Messen, wie oft DFlash2 richtig rät. |
| 2243 | 042 Messen, wo die GPU ihre Zeit verliert. |
| 2245 | Expert cache of the newer engine: read from `llama-moe-cache.cpp`, not counted by the program: ... |
| 2246 | Task 042 should profile per kernel name on both cards, to replace the 1.8 to 3.9 us and the assumed ... |

### Download, Lizenz oder Daten brauchen dein Ja (nichts wird von selbst geladen) (33)

| Punkt | Kurztext |
|---|---|
| B017 | An adapter of our own: `lora prepare` and `lora train` (docs) were tried with a tiny model; no ... |
| B018 | Other ternary models: `bin/bun-engine ternary` (docs) is not tested with a released model, the CUDA ... |
| B045 | Fetch Unsloth's new file (17.3 GB, ask before downloading), check that RustingStrata loads it, ... |
| B069 | 5. Compare on and off: speed, coding tasks, `benchmarks/run_quality_bench.py` if it can talk to the ... |
| B080 | Run the steps for the DeepSeek-distilled adapter on the GPU: does `lora check` accept it with the ... |
| 1004 | MiniCPM-o 5.5: first find out whether it speaks German; a 3-bit file; the text part on one card. ... |
| 1010 | Accept the model's terms, read its licence, `speak setup`, `download neutts`, `bun-engine start ... |
| 1020 | Before a download: 21 GB or more, so ask the owner first, and name the PC it goes to. |
| 1022 | Look for a 3-bit GGUF by somebody else, or make one from BF16 (needs about 90 GB of free disk, an ... |
| 1023 | Load the text part in RustingStrata on one card: does it start, are answers right, does it call ... |
| 1024 | Does the GGUF contain the MTP layer that `config.json` names? Then drafts with `--mtp`. |
| 1025 | Measure tok/s and waiting for the SSD beside Qwen4 on the same PC. Is it worth using for text at ... |
| 1028 | Try the picture encoder with llama.cpp, then decide on a patch for RustingStrata. |
| 1030 | Try German: understanding and speaking. If it is not usable, stop here and keep NeuTTS (#19) for ... |
| 1032 | One conversation without tool calls on the RTX 3060, then on two PCs. Goal: less than 1 s of ... |
| 1037 | Done when the text part answers on one of our cards with measured speed, and there is a decision ... |
| 1214 | Anleitung. Geprüft nur mit Platzhaltern, nicht mit einem echten Download. Klappt es nach `git pull` ... |
| 1281 | `strata setup --ctx 262144`, then check that it loads and answers with a long prompt. (also in #16) |
| 1340 | Robots and talking in vectors: real encoder weights, own teleoperation data, `pool talk` and the ... |
| 1350 | RTX 3060 alone: start with Qwen3.5-122B and a short window: tok/s and whether the answers are ... |
| 1351 | All three cards: 64K, 128K, 256K, with 1 and 2 connections. Keep a card only if it makes it faster. |
| 2002 | Start with Qwen3.5-122B on the 3060 alone, then all three cards; 64K, 128K, 256K; 1 and 2 ... |
| 2003 | Measure tok/s and check the answers; keep one model or drop the goal. |
| 2031 | What issue #4 asked for: the comparison with MiniCPM5-1B as the base (`stepjepa.py compare ... |
| 2037 | Real weights: `inspect --encoder facebook/vjepa2-vitl-fpc64-256`, also the time per picture on the ... |
| 2042 | Small test, RTX 3060: stored V-JEPA 2 features on the robot data set LIBERO. With a tenth of the ... |
| 2043 | Small test: an alarm for camera pictures, so that Qwen4 reads only what matters. It tells the ... |
| 2051 | Download `adapter_bf16.safetensors` and convert it |
| 2052 | `lora check`: does it fit the model files? |
| 2053 | Merge it and run it on the GPU with Strata or llama.cpp |
| 2054 | Compare base and adapter: coding, debugging and tool use, tok/s, VRAM |
| 2055 | Nothing has run with the real adapter, the real Qwen4 files, a GPU or Strata. Whether the adapter ... |
| 2252 | From #23: Antwort-Qualitäts-Bench Balanced `.strata` gegen UD-IQ3_XXS (bisher nur tok/s gemessen). |

### Braucht erst einen Bau oder ein Setup, das Pakete holen kann, oder einen Vergleichsbau (17)

| Punkt | Kurztext |
|---|---|
| B001 | The NixOS build ended after llama.cpp with `Could NOT find Threads`; not looked into |
| B019 | Docker images (steps): written, never built. They hold `third_party/tritfabric/host/`, the ... |
| B020 | GPU backend of `third_party/tritfabric/host/` (`BUN_ENGINE_CUDA=ON`, docs): compiles and links ... |
| B081 | `bin/bun-engine llama build` on a PC with CUDA. CUDA 12.0 from Ubuntu is too old (`hc-fused.cu` ... |
| B083 | Report the first error word for word. The way back: recorded versions. |
| 1063 | RustingStrata 1.9.3 is out; the logs show 1.9.1. |
| 1067 | `main` is on RustingStrata 1.9.3 with our patches (f71ce2c); the logs of #117 show 1.9.1. Not ... |
| 1116 | Vor Vergleichen beide Rechner auf denselben Commit bringen und neu bauen. |
| 1201 | Done when `nix build` on the target PC gives one file and `bun-engine get qwen && bun-engine start ... |
| 1253 | Fertiges Programm (x86-64-v3) gegen den eigenen Bau (`target-cpu=native`) auf den PCs messen |
| 1278 | Nicht auf einer Karte gelaufen. Was neu ist und was RustingStrata davon gebrauchen kann: ... |
| 1291 | Patch 07 on and off on the 1660, also against `STRATA_PROMPT_ATTN_OLD=1`. |
| 1302 | Zum Testen: `bin/bun-engine strata build`, dann `bin/bun-engine strata run --own`. Zum Vergleich ... |
| 1316 | Offen bleiben ein Link-Check im Test und die Geschwindigkeit von Patch 08 auf der Karte (Übersicht). |
| 1334 | Der Build auf dem NixOS-PC endete nach llama.cpp mit `Could NOT find Threads`. Das habe ich nicht ... |
| 2112 | Since the move (31 December, afternoon): llama.cpp is at d175e9b782 and Strata at 0.2.48 (ef11e82). ... |
| 2249 | From #114 (Built on 31 December 2026): RustingStrata patch 67 (draft until `<tool_call>` under ... |

### Fremder Code muss erst gelesen werden (40)

| Punkt | Kurztext |
|---|---|
| B048 | Betelgeuse (llama.cpp) on the RTX 3060. Its reference PC is an RTX 3060 12 GB with 16 GB RAM. Its ... |
| B050 | extended-strata-moe: figures from 8 GB cards and more, mostly models of 80 to 120B. Not tried; see ... |
| B063 | S2-MoE (a llama.cpp fork, MIT): drafting made for offloaded experts, 1.2 to 2.9 times on an RTX ... |
| 1337 | Music (ACE Music): only with a 12 GB card. |
| 1346 | Read first: does Abyss build for sm_75 (RTX 2060, GTX 1660), split over three unlike cards ... |
| 1357 | Only with a 12 GB card: read licence and install script, install a pinned release (do not pipe the ... |
| 1360 | Read the source and the install script before running anything. Build from a pinned tag; do not ... |
| 1361 | Check that it builds on NixOS (its Linux install names sm_86). |
| 1363 | Same prompts, same card: tok/s and answers against upstream Strata (IQ3_XXS, GSQ-RCO-IQ3_XXS, ... |
| 1364 | Switch only if it is faster and the answers are as good. |
| 1365 | Read the source and install steps of both before running anything; pin a commit. (also in #12) |
| 1366 | Same prompts, same card: tok/s and answers of both against `measure muse` with our ternary file. ... |
| 1367 | Keep the fastest one with good answers. (also in #12) |
| 1369 | Check Abyss: build for sm_75, split over three unlike cards (`--gpus`), 256K context, 2 parallel ... |
| 2012 | Read the licence and the install script. Install a pinned release; do not pipe the installer into a ... |
| 2013 | Check that `acemusic` and vLLM run on NixOS. |
| 2015 | Measure on the 3060: time to first audio, time per song, peak video memory and RAM. |
| 2016 | Add it to `bin/bun-engine` (start, stop, status, logs, web page), listening on 127.0.0.1 only. |
| 2088 | Set up (Linux PC with the RTX 3060): |
| 2089 | Run this (put together from the reference code's README and the lens page, not run here): |
| 2090 | Needs: about 10 GB of disk and 9 GB of video memory (estimates). The reference code is not ... |
| 2092 | qwen_jspace: its llama.cpp path is for Windows and Qwen3.5-4B; its full Qwen4 path needs about 128 ... |
| 2093 | jlens-gguf: builds on Linux, converts `.pt` lenses to GGUF, runs on the CPU, the GPU is optional. ... |
| 2094 | Get the lens (1.34 GB, Apache 2.0) and check it: |
| 2095 | Build jlens-gguf (needs gcc, cmake, python3), after reading `native/build.sh`: |
| 2096 | Convert and start (the model is our UD-IQ3_XXS GGUF, 17.3 GB): |
| 2097 | Open ` on that PC and look for `l_out_ok` in `/props` (if the viewer has none, start ... |
| 2098 | Open: whether the llama.cpp inside jlens-gguf runs Qwen4; how the file fits into 12 GB of video ... |
| 2101 | With the setup of task 2: answer each question and keep the lens readout at the answer positions. |
| 2102 | Pick a score from the readout (for example how early the answer token shows up, or how spread the ... |
| 2103 | Compare with a simple baseline without a lens: the probability of the answer's first token. |
| 2104 | Done when: both separations are reported as numbers (for example AUC). Keep it only if the lens is ... |
| 2105 | Use the RTX 3060 only: it needs CUDA on Ampere or newer with Flash Attention, which the GTX 1660 ... |
| 2108 | Build it apart from our llama.cpp. Then check whether the fork goes together with our 16 patches in ... |
| 2109 | Start with a tested model (Qwen2.5-7B-Instruct, Qwen3-4B or Qwen3-8B). Do not use a q4_0 K/V cache: ... |
| 2110 | Run the same episodes at the same cache budget with EVOKE and with SnapKV (the post used 512, 1024 ... |
| 2111 | Done when: the two survival rates are written down, and whether the fork and our patches merge. The ... |
| 2119 | Kleines Qwen mit fertiger Lens auf der RTX 3060 (ein Bastelabend). |
| 2120 | Halluzinations-Signal für den Orchestrator als separates kleines Prüfmodell. Es liest dann dessen ... |
| 2121 | EVOKE als experimentellen Zweig neben dem llama-server testen. |

### Ein Mensch ist nötig: Mikrofon, Telefon, ansehen, eigene Daten (13)

| Punkt | Kurztext |
|---|---|
| B030 | Strata's chat options on a card (what `strata run` sets): after a day of the agent, does ... |
| B072 | `strata lookup build`, then `strata lookup replay` on your own sessions and `measure qwen --lookup ... |
| 1001 | Web page Voice (built, 15c0467): try it with a real microphone, model and phone. |
| 1006 | Nicht ausprobiert: NeuTTS Mini 1, DuplexTurn und VoXtream3 mit ihren echten Modellen; ein echtes ... |
| 1008 | Try `voice` on the laptop with a real microphone, beside a model that writes (also in #95) |
| 1047 | Auf dem Laptop (RTX 2060): `voice setup`, `download voice` (555 MB), `start qwen`, `start voice ... |
| 1068 | Startlog zeigt die Tuning-Einstellungen je Karte (`tuned   :`, 03c963e). Nicht auf echten PCs ... |
| 1186 | Das Startlog zeigt, welche Tuning-Einstellungen je Karte aktiv sind. |
| 1187 | Start page shows the cluster: Chats right now and Graphics cards, without an engine patch (3a06f30, ... |
| 1193 | Abgehakt heißt gebaut. Auf den echten PCs, auf dem Handy und mit einem echten Modell ist es nicht ... |
| 1196 | Offen: auf den echten PCs ansehen (Start-Seite, aus #118). |
| 1213 | Checked in Chrome with stand-ins for Hugging Face, the engine and the tuner only. A real download ... |
| 1217 | Offen: auf den echten PCs ansehen. |

### Tage echter Nutzung (6)

| Punkt | Kurztext |
|---|---|
| B024 | A day of a coding agent on RustingStrata: `start qwen`, then `logs --day`. Decides whether patches ... |
| B031 | The same day on RustingStrata with 16 GB, then `bin/bun-engine logs --day`: how much of the time is ... |
| 1056 | `pool tune` with a real day's requests and with two models on one PC. (In the quiet hours: built ... |
| 1070 | A real day instead of made-up work: lengths and pauses of the requests from the logs (`logs ... |
| 1149 | Does patch 39 bring back the fifth? Since then a prompt is no longer read to the end for nobody, ... |
| 1150 | How often is the gaming PC really free? It has the largest share of figure 8, and it is assumed. ... |

### Aufstellung deiner PCs: Pool-Datei, Rechnernamen, Aufteilung, mehrere Rechner (22)

| Punkt | Kurztext |
|---|---|
| B073 | Swapping on the real card: both models in the pool (commands), `bin/bun-engine pool switch` in both ... |
| 1049 | `pool tune`: run it on the real PCs; repeat tries with other jobs stopped. One run so far (30 ... |
| 1054 | Built in 03c963e, not run on real PCs. Open: before/after with the same model, prompt and setup; ... |
| 1055 | A third card without the model's files (#113, built in d8bc5aa). |
| 1061 | #83: compare three copies with one split model; let the helpers answer later (with a switch, off ... |
| 1069 | Offen bleiben alle Messungen und der 3-Karten-Start ohne Modelldateien auf dem Helfer. |
| 1088 | One address for all PCs (pool name `all`): never run with three (also in #95) |
| 1092 | Run the same load on three copies (no split) and say which is faster: copies keep all PCs busy with ... |
| 1111 | Jede Änderung ist auf den drei PCs vorher und nachher gemessen. Was nichts bringt, bleibt aus. |
| 1113 | Ein 3-Karten-Qwen4-Cluster startet, ohne dass auf dem Helper Modelldateien liegen. (also in #113) |
| 1114 | Standard-Split am freien VRAM ausrichten (zum Test: `--split 62,38`). |
| 1115 | MTP im Cluster mit `--users 1` messen. |
| 1117 | Messung vorher und nachher mit gleichem Modell, Prompt und Aufbau. (also in #116) |
| 1118 | Die 3060 ist im Hand-over-Betrieb nicht mehr langsamer als allein getunt (Richtwert 15 tok/s beim ... |
| 1125 | The same load on one PC alone (for example `qwen4-2060` against `qwen4-all`). So this run does not ... |
| 1134 | Ob das den Abstand beim Schreiben erklärt, ist nicht gemessen. |
| 1135 | Nicht gemessen und nicht auf echten PCs gelaufen. Offen bleiben deshalb die Messung vorher/nachher, ... |
| 1140 | One address for all PCs: the pool with the name `all` gives a request to a free PC. The programs ... |
| 1141 | Several tasks at once instead of one long chat: only they use more than one PC. |
| 1162 | First run on the GTX 1660, RTX 2060 and RTX 3060: `pool tune laptop=me@laptop gaming=me@gaming`, ... |
| 1163 | Is it worth it? Compare "best" with "at the start". Below about 5 % the pool was fine as it was, ... |
| 1164 | In the quiet hours: in slices through `night`, which knows one PC only today. |

### Änderung an Hardware oder System, Boards, gemietete Karte (8)

| Punkt | Kurztext |
|---|---|
| B010 | `iommu=pt` (+30 % prompt reading on someone else's PC). A system change: ask the owner |
| B011 | RTX 2060 in a slot with more lanes |
| 1159 | Beim Tune waren 3,9–4,9 GiB Swap belegt; die Messwerte sprangen dadurch (~8 % Noise). Nach dem ... |
| 1175 | `iommu=pt` im Kernel: +30 % Prompt-Read ( Systemänderung, Besitzer fragen). |
| 1176 | PCIe-Slot mit mehr Lanes für die 2060. |
| 1182 | Hardware: Swap leeren vor Messungen; Slot/Lanes und IOMMU dokumentieren. |
| 2035 | An adapter (under 1 % more parameters) on attention and FFN projections, base weights frozen, ... |
| 2136 | How much the two `dual` servers slow each other (`bench --with`). (also in #61, #62) |
