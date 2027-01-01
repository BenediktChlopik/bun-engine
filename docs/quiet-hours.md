# Using the quiet hours: front door, later, night

For the time in which [nobody asks](https://github.com/BenediktChlopik/bun-engine/issues/83): three tools, and [what the engine does by itself](#quiet-times). Only the [night shift](#the-night-shift-tuning-and-tests-while-nobody-asks) starts by itself, from the web page, while its switch is on. **They were checked with stand-in servers only, not with an engine or a card.**

## The front door: an address that is always there

```bash
bin/bun-engine start rusting        # the engine, on port 8080
bin/bun-engine start door           # in front of it, on port 8092
```

Point your programs at `http://127.0.0.1:8092/v1`. While the engine loads, restarts or is being tuned, a request waits at the door instead of failing.

| The engine | What happens to a request |
|---|---|
| is ready | It goes on at once and unchanged, streams too. If the program hangs up, the engine stops working for it |
| loads, or is away | It waits, 300 seconds at most (`--wait N`), then 503. A streamed one gets a comment line every 10 seconds, so that the program does not give up |
| dies before its answer began | The request waits and is sent once more, not a third time |
| dies in the middle of its answer | Nothing is sent again, or you would get half the answer twice. It breaks off, as without the door |

- `GET /door` says how long nobody has asked for anything.
- It also switches [preserved thinking for one chat](long-chats.md#preserve-per-chat): `#preserve off` in the chat, or `bin/bun-engine preserve off`. Only then does it change a request.
- After the first comment line an answer has the status 200. An error then comes inside the stream.
- `GET /health` at the door says `ok` while the engine is away too, because the door takes requests then.
- **The pool is different:** it answers 503 at once for a model that is not loaded, so that a program can take another one; with [`pool auto on`](pools.md#models-on-request) the request waits and the model is started. To let requests for the pool wait at the door: `start door --engine http://127.0.0.1:8000`.
  `start door` does that by itself while the [cluster](pools.md#one-model-over-all-pcs-rpc) runs and nothing else runs on port 8080, or once `cluster pcs` is set up. A door that was started before keeps
  where it led: `stop door`, then `start door`.
- It listens on this PC only. With `Q4_HOST=0.0.0.0` it wants a [key](commands.md).

## When was nothing to do?

`bin/bun-engine logs --day` says it in one line, here for [that day on the GTX 1660](https://github.com/BenediktChlopik/bun-engine/issues/83):

```
free     : 14.4 of 21.6 h, 4 pauses over 30 min (12.8 h), 120 shorter ones (1.5 h)
```

- It works for Strata and RustingStrata. Both write times in whole seconds, so gaps of up to one second do not count; counted with them it was 200 shorter pauses.
- RustingStrata writes the time without the date. A pause of more than a day therefore looks shorter than it was.
- `--json` (`benchmarks/server_day.py LOG --json`) has the same figures by length.

## Tasks for later: the model works while you do not

```bash
bin/bun-engine later "Write tests for this file, as text" --file src/app.py
bin/bun-engine later run            # does the list after 120 quiet seconds
bin/bun-engine later list
bin/bun-engine later show 1
```

- **Several at once:** as many tasks as the server answers chats: with the [cluster](pools.md#one-model-over-all-pcs-rpc) its places (up to 8), a RustingStrata with several slots its slots, else one. `--at-once N` sets a limit. A task that ended although nobody asked runs alone the next time.
- **Over several PCs:** with [copies](pools.md#three-copies) behind one name (`cluster add all --among ...`) the tasks ask for that name, and tasks at once go to different PCs; `--model NAME` names another model or agent. A cluster with several models and no such name says so and does nothing. Before (up to 1 January 2027) every task failed there with "model must be one of". One model over several PCs (`cluster pcs`) needs nothing: its places are counted. The front door has to lead to the cluster: `start door --engine http://127.0.0.1:8000`. **Tried with stand-ins only, not on real PCs.**
- **A real request comes first.** It ends the running tasks at once, and each begins from the start in the next quiet time. `later` does not go on with a half answer. What was written stays readable with `later show`.
- **It only writes text.** No command is run, no file of yours is changed, and the model gets no tools.
- `later run` needs the front door, with your programs behind it (with the cluster: the door leads to the cluster, as `start door` does by itself). It ends when the list is done; `--stay` waits for new tasks.
- The list is in `runs/later/`, for your eyes only. A task with `--file` holds a copy of that text.

<a id="unattended"></a>
## What may run while nobody watches

A list to decide by; what it says about "today" is what the code does, the last column is a proposal. Whether filling quiet hours with tasks pays off on your PCs is not measured.

| What | Today | Unattended? |
|---|---|---|
| `later` tasks | only after you start `later run`; text only, no tools, no file of yours is changed | yes: the worst is a wrong text |
| `idletest` | part of the night shift; only watches | yes |
| `cardtest`, `fieldtest`, `featuretest` | part of the night shift; download and build nothing, write no default | yes, the server is away for hours |
| `rusting tune`, `cluster tune` | night shift (switch on by default); writes the settings the server then starts with, **by default also ones that change answers** (`nightshift lossy off`) | yes without `--lossy`; with it your decision |
| [Updates](install.md) | off by default (`autoupdate on`): runs the code of a newer release, builds it | your decision: nobody looks at the code before it runs |
| `telemetry send` | off | only after you switched it on: it pushes to the repository |
| Downloads, terms of a model, system changes (kernel, power, unlock), removing models or files | never by itself | no |
| Programs that give a model tools (agents with a shell, `harness`) | not started by the night shift or by `later` | no: a wrong call changes files |

## The night shift: tuning and tests while nobody asks

On the web page's **Tools** there is one switch, **Tune and test while nobody asks**. It is **on until you turn it off**. While it is on and Qwen4 runs behind the front
door, the page's server starts the night shift by itself (it looks every minute):

1. After 30 quiet minutes: tuning, 20 minutes at a time, until everything is tried.
2. With other PCs set up (`cluster pcs`, or [copies](pools.md) whose PCs an earlier `cluster tune` was told): `cluster tune`, the same way, for all PCs together; [none is left out](pools.md#tune-keep-all). Their cards have to be free then. If it does not work, the night goes on without it; a game is no failure and it is tried again.
3. [`idletest`](benchmarking.md#what-stays-unused) watches the running server for 10 minutes.
4. In quiet times, with the server stopped: [`fieldtest`](fieldtest.md), then `featuretest`, then [`cardtest`](#tests-that-need-a-graphics-card). Together many hours, `cardtest` more than a day.

A request ends what runs and the server starts again. So do a game, `share pause`, another program that loads the card, and a server, job or measuring command that
you start: your command waits until the server is back. While one of these holds the card no run begins. A test goes on the next time where it stopped; the step, case
or command that ran begins anew, and some take hours.5. <a id="web-tests"></a>**What the web page once had as buttons** (tests and experiments), what they say in `runs/cli/night-tests.md`:
   - while the server runs, after `idletest`: `bench`, `rusting load`, `jepa bench` ([made-up sources](extras.md#jepa-bench)), `pool talk --check` (without a pool) and `math bench` (after `math setup`);
   - with the server stopped: `rusting check`, and once each the experiments [`rusting tune --jepa`](jepa.md) (hours) and the simulated arm (about 75 minutes), if Python has `torch` and `transformers` (the arm also `numpy`). The GPU unlock check is part of `cardtest`.
   - With one model over several PCs only the two experiments.

The whole run happens once for each commit that changes more than documents: after such an update it is due again. Reports: `runs/idletest/`, `runs/fieldtest/`, `runs/featuretest/`, `runs/cardtest/`. Nothing is sent anywhere.

The same switch in a terminal: `bin/bun-engine nightshift` (shows it), `nightshift off`, `nightshift on`. **Stop** on the running job turns it off too.

**Answers can differ.** Unless you say otherwise, both tunings of the night run with [`--lossy`](rustingstrata.md#tune-lossy): settings with which answers differ from the
usual ones, and can get worse, are kept where faster, and the server starts with them from then on. The log, the start file, each start and `status` name them.
`bin/bun-engine nightshift lossy off` switches that off (`lossy on` again); for one run in a terminal: `night --no-lossy`. What an earlier night took stays until a
tuning without it has written its settings. With copies on other PCs, a PC that was not tuned with `--lossy` is tuned again. Checked with stand-ins only, never on a card.

```bash
bin/bun-engine night --dry-run      # only says what it would stop and start
bin/bun-engine night                # tuning only; stays in this terminal, Ctrl-C ends it
bin/bun-engine night --tests        # tuning and the tests, as the switch does
```

After 30 quiet minutes it stops the server, runs `rusting tune --minutes 20`, and starts the server again with the same options. The next slice goes on where this one stopped, until everything is tried.

- **Somebody asks meanwhile:** the front door holds the request, the tuning ends, the server starts. On a laptop with the model still in RAM a start took 10 seconds (one start in its log); from the disk it takes longer.
- **The server comes back whatever happens:** after an error, Ctrl-C or `kill`. After `kill -9` or a power cut the next `night` starts it.
- **What it costs:** chats put aside in RAM are gone after a slice, and the next message reads its chat anew. [`--shelf 8`](long-chats.md#chats-on-the-ssd), or [`--smooth`](#quiet-times), keeps them on the SSD.
- A program that uses port 8080 itself, past the door, finds nobody there during a slice.
- Only for Qwen4 on RustingStrata, started with `start qwen`, or the cluster below. Without the web page's server nothing starts by itself.

### Tests that need a graphics card

`cardtest` holds the open points of [issue #93](https://github.com/BenediktChlopik/bun-engine/issues/93) that need a real card and can run by themselves: each test
has a short name, its points, what it needs (card, model, RAM, a second PC), its commands and a time limit. The result is `passed`, `failed`, `measured` or `skipped`
with the reason, in `runs/cardtest/REPORT.md` on this PC. What has a result is not repeated before an update; `skipped` is looked at again each time, but the night
shift ends for a commit when it is through: after installing something, `nightshift on` starts it anew.

```bash
bin/bun-engine cardtest --list            # the tests and what each lacks here
bin/bun-engine cardtest --only LL-BATCH   # one test now; stop your server first
```

The tests `AB-...` measure [switches that were built and never measured](benchmarking.md#switches-never-measured), without and with, three runs each. They take many hours on their own, so they are off: `cardtest --switches on` adds them after the others, also in the night shift, until `--switches off`; `cardtest --only AB-DRAFTS` runs one group without it.

<a id="new-switches"></a>**The switches that the night measures by itself** (`NEW-...`, [`benchmarks/night_switches.py`](../benchmarks/night_switches.py)): what only a real card,
PC or model can say about a new switch. Each is measured without and with it, two runs each, behind the tuned settings; nothing is set for you.

| Test | Switch | Needs | For (#141) |
|---|---|---|---|
| `NEW-GUESS-FIRST` | `STRATA_RPC_GUESS_FIRST=1` (patch 74) | three PCs (`cluster pcs` with a helper) | 1 |
| `NEW-GUESS-SECOND` | `STRATA_RPC_GUESS_SECOND=1` with `STRATA_RPC_GUESS_FIRST=1` (90) | three PCs | 1 |
| `NEW-DRAFT-ROUNDS` | `STRATA_RPC_ROUNDS=1` (92) | two PCs (`cluster pcs`) | 2 |
| `NEW-DRAFT-MISSES`, `NEW-DRAFT-CUT` | `STRATA_DRAFT_MISSES`, `STRATA_DRAFT_CUT` (80, 81) | one card | 4 |
| `NEW-DRAFT-EXPERTS`, `NEW-DRAFT-PRELOAD` | `STRATA_DRAFT_EXPERTS`, `STRATA_DRAFT_PRELOAD` (82, 83) | one card | 5 |
| `NEW-PF-IDLE`, `NEW-APTO` | `STRATA_PF_IDLE`, `STRATA_APTO` with `--prefill-cpu` (78, 79) | one card | 6 |
| `NEW-IQ3S-WORDS` | `STRATA_IQ3S_WORDS=1` (75) | one card, a CPU without AVX-512, a model file with IQ3_S experts | 7 |
| `NEW-STAGE-PREDICT`, `NEW-COPY-READY` | `STRATA_STAGE_PREDICT=1`, `STRATA_COPY_READY=1` (76) | one card | 8 |
| `NEW-STAGE-256`, `NEW-PF-STATS` | `STRATA_STAGE_EARLY=256` with `STRATA_STAGE_MIN=512` (77), `STRATA_PF_STATS` | one card | 9, 16 |
| `NEW-TURING-I8` | `STRATA_TURING_I8=1` (06) | an RTX 20 | 10, 21 |
| `NEW-VERIFY-TIMES`, `NEW-PLACES-COUNT` | `STRATA_VERIFY_TIMES=1`, `STRATA_PLACES_COUNT=1` (99-100, 99-101) | one card | 11, 13 |

A switch whose patch is not on main and built yet is `skipped`.

- **Drafts:** the tests of several PCs load the draft head for both sides (`--mtp`). The two `GUESS` ones also set `STRATA_RPC_GUESS=1` for both, and `DRAFT-ROUNDS` sets it to `0`: left to `auto`, the engine could take
  the other way and the switch would do nothing.
- **A night's minutes:** these tests run after all others of `cardtest` and get 120 minutes from noon to noon. `bin/bun-engine cardtest --new-minutes N` notes another number and starts nothing; `0` leaves them out.
  What does not fit stays `open`, and a running night shift calls `cardtest` again in the next night; the server answers meanwhile. The first test of a night runs even if it is longer than the minutes; a later one
  that reaches their end is stopped and stays `open`. `--only` goes past them.
- **Measured once:** tests whose side without the switch is the same (one card: most of them) measure it once a night and share it. The result names whose runs it took. Those runs did not take turns with the
  runs with the switch, so a card that got warmer in between can tilt a close result.

- **Answers:** four or five questions, one of them a prompt of about 10,000 tokens, have to be word for word those without the switch, else the test is `failed`. Where they differ, three more starts look again with
  the experts held still: a PC that does not repeat its own answers says nothing about the switch. Where an entry says that answers may differ (`DRAFT-CUT`, `DRAFT-ROUNDS`, `APTO`), it is only told.
  Of a switch that only measures (hit rates, waiting times) the engine's last line stands in the result.
- **Not here:** `STRATA_DRAFT_RPC` (a draft model and its worker on another PC, started by hand), `STRATA_FORCED_COUNT` (needs requests with a grammar) and `STRATA_CKPT_KEEP` (a next turn's reading).
- **Speed:** "faster" only where both runs with it beat both without by 2 % or more; with swap in use there is no verdict. Two runs are little: `switchbench --only NAME` takes three.
- **Left out, as `skipped`:** a switch that the built engine does not know (not on main yet, or built before it), no RTX 20, no model here, too few PCs, a game on one of them. Nothing is downloaded or built.
- **Kept:** one line for every measurement in `runs/cardtest/switches.jsonl`, the runs with their commands in `runs/cardtest/NEW-.../0/`. A result counts over updates until the built engine, the card,
  the model, the options or the tuned settings change, so it costs the night once.
- **Time** (a guess, nothing was run on a card): about 20 minutes for the first test on one card and about 12 for each that shares its side without, more over several PCs; up to 3 starts more where answers
  differ. With all patches built that is four hours or so on one card and an hour or two over three PCs, for each build: two to four nights of 120 minutes. Today, before the patches are on main, it is only `NEW-TURING-I8` on an RTX 20.
- **A new switch** is one line in `night_switches.py`. The tuning takes over only what stands in [its own lists](rustingstrata.md#tune-lossy): a switch that changes answers does not belong there.

Two of the tests are for the [GPU unlock](speed.md#gpu-unlock) and only read and measure: `UNLOCK-CARDS` notes every card's PCI device ID and VBIOS, `UNLOCK-READ`
measures on an RTX 20 or RTX 3060 how much of reading goes to FP16/BF16 on the tensor cores (on any other card it is `skipped`). The second is not measured again after an update that left
the built engine, its patches, the card, the model file, the options and the `STRATA_` switches as they were; `cardtest --only UNLOCK-READ` does. Both end up in `runs/cardtest/REPORT.md` with the other
results, and `nightshift off` switches them off with the rest of the night.

To switch it on for the night: `bin/bun-engine start qwen`, `bin/bun-engine start door` with your programs behind the door, and the web page's server
(`bin/bun-engine web install`) with its switch on, which it is unless you turned it off. Without the web page: `bin/bun-engine night --tests`.

Nothing is downloaded or built: a test that lacks a file or a build is `skipped`. No default and no tuning file of yours is written; what the tests tune stays in
`runs/cardtest`. A second PC is used only while no game runs there. Which point belongs to which test, and which cannot run by themselves:
[`benchmarks/cardtest_points.md`](../benchmarks/cardtest_points.md). Tried with stand-ins only, not with an engine or a card.

### With one model over several PCs

The same switch works for the [cluster](pools.md#one-model-over-all-pcs-rpc) when a model of it is split over several PCs (`cluster pcs`). The front door has to lead to the cluster's port
(8000): start it while the cluster runs or is set up.

```bash
bin/bun-engine start cluster
bin/bun-engine start door
bin/bun-engine night --tests --dry-run    # what it would do here
```

1. [`idletest cluster`](benchmarking.md#what-stays-unused) watches every PC for 10 minutes, while the cluster runs.
2. After 30 quiet minutes: the cluster stops, `cluster tune --minutes 20` runs, the cluster starts again. Until `cluster tune` has tried everything (`"finished": true` in `runs/pool-tune/best.json`).
3. `fieldtest`, `featuretest` and `cardtest` need the model file on this PC. Without it, as on a server with no room for it, they are left out. Only where a [new switch](#new-switches) over several PCs is built and enough PCs are set up,
   `cardtest --cluster` runs then: the tests that need the other PCs and no model here.

- While the cluster is stopped a request waits at the door; while the model starts anew it waits at the cluster. That start takes as long as any start of it.
- **A helper that is away is waited for:** while the cluster goes without a PC (a game on it, no answer), the tuning does not stop it.
- **A game is no failure:** a slice that a game on one of the PCs spoiled is tried again after the next quiet time. One other slice that does not work is tried again too; the second in a row ends the night.
- The night also counts requests that programs send to port 8000 itself, past the door (from the cluster's log); they find nobody there during a slice.
- A model of the cluster that ends while starting (a PC was not ready) starts the whole cluster anew, five times at most.
- **Tried with stand-ins only, not on real PCs.**

<a id="quiet-times"></a>
## In the engine itself: requests in between, a warm start, chats that leave the RAM

Built on 29 December from [where resources are still free](https://github.com/BenediktChlopik/bun-engine/issues/83), with patches [50 and 51](../RUSTING_PATCHES.md). **Never run on a real card, no time measured.** `bin/bun-engine rusting build` once, then:

```bash
bin/bun-engine start rusting --smooth              # one PC, used all day
bin/bun-engine start rusting --smooth --users 2    # also: a short message does not wait for a long prompt
```

| What | When | What you notice | Set by |
|---|---|---|---|
| **A short message goes in between** (50) | a long prompt of another chat is being read | it waits for one piece of that prompt, not for its end. Calculated for the RTX 2060: 2.5 s in pieces of 1,024 tokens, 7 s in pieces of 4,096; measured before: 25 s | by itself with `--users 2` or more |
| **Experts are read into the RAM** (51) | after the start, after an answer, and every five quiet minutes, until something is asked | the first prompt and the first words wait less for the SSD. Only where the model does not fit in RAM, as with 16 GB | by itself with Qwen4; `--set STRATA_WARM=0`: off |
| **Fewer chats in RAM** | with `--shelf` and less than 24 GB of RAM | chats put aside get 512 MB instead of up to 2 GB; the others come from the SSD in 1 to 4 s (calculated) | `--shelf GB`, `--smooth` |
| **Chats leave the RAM** (51) | ten minutes after the last request | up to 0.5 GB more, and the window: a chat that fills 256K in 4 bits holds 1.4 GB. The next message loads it from the SSD | `--smooth`; `--set STRATA_REST=SECONDS` |
| **No end of the window** (47) | a chat is three quarters full | it goes on; what nothing looked at lately is gone | `--endless`, `--smooth` |

- **The fault behind the 25 seconds:** the engine looked at new connections only between two prompts. A message that came while a long one was being read was not seen before its end, so patch 19, which puts short messages first, could do nothing.
- **`--users 1`, the default, still makes everybody wait:** there is no second place to read into. With `--users 2` a 6 GB card holds fewer experts (simulated 1,412 instead of 1,567 with a draft), so a chat that is alone may write a little slower.
- **The chats lie on the SSD unencrypted** ([shelf](long-chats.md#chats-on-the-ssd)). `--shelf 0` beside `--smooth` leaves them in RAM.
- **Not in the cluster:** there a prompt cannot be interrupted and nothing goes to the SSD. `--endless` works there.
- **On the simulated card:** the short message was answered after 39 instead of 108 s, while the long prompt (101 s) was still being read, with the same answers as before. Five quiet seconds after a start all missing experts were in RAM. A chat that
  left the RAM twice came back from the SSD, read no token more than one that stayed, and gave the same answers. The seconds are a CPU's that plays the card; they say nothing about yours.
