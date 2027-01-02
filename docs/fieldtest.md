# Measure and test on your own PC

Which figures are needed most, and why: [#80](https://github.com/BenediktChlopik/bun-engine/issues/80).

<a id="fieldtest"></a>
**Measurements are missing more than code. One command makes most of them** and writes one file to send back, `runs/fieldtest/REPORT.md`:

```bash
bin/bun-engine stop                  # it needs the card for itself
bin/bun-engine fieldtest --short     # about 50 minutes: the engine as it starts, beside Strata if that is set up, with and without the CPU's help, a chat back from the SSD (--shelf), the downloaded embedding models (`embeddings bench`), and how busy card, CPU and SSD are
bin/bun-engine fieldtest             # about two hours: also "rusting tune --quick", the answers compared, and the tuned engine
```

`bin/bun-engine logs --day` counts a day of real use ([other steps](results.md#adding-a-result)).

**`rusting tune` makes the same report at its end** ([how](rustingstrata.md#tune-report)): whoever tunes anyway does not need this command.

Ctrl-C stops it, the same command goes on from there. It sends and downloads nothing; addresses and names are masked in the report. The durations are estimates: tried with a stand-in only, not on a card.

<a id="featuretest"></a>**Does every special feature work?** `fieldtest` measures speed. This one uses each feature the way a program would, with the real model, and looks for its trace:

```bash
bin/bun-engine stop
bin/bun-engine featuretest --list          # the cases, and how the last run went
bin/bun-engine featuretest --short         # about two hours: the features of everyday use
bin/bun-engine featuretest                 # overnight: all of them, StepJEPA and the simulated arm last
bin/bun-engine featuretest --only shelf    # one case again, after a fix
```

It covers thinking kept and dropped, chats on the SSD, endless chats, the context diet, loops, several people at once, the front door with `later`, reading ahead, mathematics, JEPA, each way to draft, pictures, two PCs (`--pc me@laptop`) and an hour of mixed work. **FAILED** means the feature does not do what it should, **weak** that only the model's answer was wrong, **left out** that something is not installed (the line says how to get it). `runs/featuretest/featuretest-logs.tar.gz` has the report and all logs in one file to send back. Your settings, chats and tuning stay as they are. Tried with a stand-in only: a failure can be the test's own fault, the logs tell.

<a id="hardware-load"></a>
**How busy are card, CPU and SSD?** A minute or two, changes nothing; tried with a stand-in server only. [Where the hardware still has free time](https://github.com/BenediktChlopik/bun-engine/issues/83) is what we know so far.

```bash
bin/bun-engine start qwen && bin/bun-engine rusting load      # reads a new prompt of 4,000 tokens, writes 200: card (watts, memory), CPU, SSD, experts on the card, and "CPU work": the share of the time the CPU really computed
bin/bun-engine stop && bin/bun-engine start qwen --users 4 && bin/bun-engine rusting load   # also four chats at once: one chat's share of what the PC can write
bin/bun-engine logs --day                                     # after a day: when nobody asked, and where the working time went
```
