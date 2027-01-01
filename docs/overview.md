# How it works: the project in diagrams

The whole of bun-engine from a programmer's side. [architecture.md](architecture.md) is about the ternary path only. All diagrams are Mermaid in this file: edit them where the code changes.

## How it works

The model has 10,240 small "expert" networks and uses 8 per layer for each token. The GPU computes everything else; the experts sit on the GPUs,
in RAM or in the FPGAs' memory.

What this fork adds to [TritFabric](https://github.com/flufy3d/TritFabric):

- GPU support for RTX 20, GTX 16 and RTX 30: [RustingStrata](rustingstrata.md), llama.cpp with the changes of [Bantam](../third_party/README.md), and Strata.
- Chats that stay fast: thinking that is kept, chats on the SSD or without an end, going in circles noticed ([where](rustingstrata.md)).
- One model on two PCs, several PCs behind one address, a gaming PC that helps ([pool](pools.md)).
- 3-bit models on the FPGAs without a new bitstream; the weights change a little
  ([numbers](bantam.md#ud-iq3_xxs-and-other-ordinary-quants)).
- Several boards and GPUs for one model, planned automatically.
- Linux (VFIO), several users (`serve`) and two servers side by side (`dual`), the boards' one fitted to your CPU (`board`).

## Diagrams

### Who talks to whom

```mermaid
flowchart LR
  app["Your program<br/>or Voice :8083"] --> front["Optional, in front<br/>front door :8092<br/>context diet :8088<br/>pool :8000"]
  front --> engine["Engine :8080<br/>RustingStrata, the standard<br/>llama.cpp, Strata, fpga"]
  app -->|or directly| engine
  page["Web page :8090"] -->|runs| cli["bin/bun-engine"]
  cli -->|starts, stops| front
  cli -->|starts, stops| engine
```

RustingStrata answers `/v1/chat/completions`, `/v1/messages` (Anthropic style), `/v1/models`, `/health`, `/metrics` and, for the owner, `/api/stats`. The other engines have their own lists.

### One request

```mermaid
sequenceDiagram
  participant P as Your program
  participant D as Front door (optional)
  participant E as Engine
  participant G as Card
  participant M as RAM and SSD
  P->>D: chat request
  Note over D: waits while the model loads
  D->>E: request
  E->>M: is the start of this chat known?
  E->>G: read only the new tokens, in pieces
  loop every new token
    G->>G: all layers, busy experts
    M-->>G: the other experts
    E-->>P: token (streamed)
  end
  E->>M: put the chat aside for next time
```

### Where the code is

```mermaid
flowchart TD
  bin["bin/bun-engine"] --> cli["scripts/cli<br/>commands, one table"]
  web["scripts/web.py + page/"] -->|"help --json, runs commands"| bin
  cli --> launch["scripts/launchers<br/>plan, start, tune"]
  cli --> servers["scripts/servers<br/>front door, diet, voice, night"]
  cli --> pool["scripts/pool<br/>several models and PCs"]
  launch & servers & pool --> tools["scripts/tools<br/>ports, hardware, downloads"]
  launch --> third["third_party/<br/>engines as submodules"]
  patches["patches/<br/>everything of ours in an engine"] --> third
  checks["tests/checks"] -. without card or model .-> cli
  bench["benchmarks/"] -. measures .-> third
```

Inside `scripts/cli` each file uses only the ones before it; the order is in [`cli_base.py`](../scripts/cli/cli_base.py).

### From source to a running program

```mermaid
flowchart LR
  sub["third_party/engine<br/>recorded upstream commit"] --> copy["copy in runs/<br/>commit + patches"]
  pat["patches/engine/*.patch"] --> copy
  copy -->|cargo or cmake| prog["program<br/>+ note with its hash"]
  prog --> here[runs on this PC]
  prog -->|"SSH, only if the hash matches"| others[other PCs of the pool]
```

Edit files in `third_party/`: a build or a commit saves them to `patches/<engine>/zz-local.patch` by itself.

### One model over several PCs

```mermaid
flowchart LR
  subgraph one["First PC: has the model file"]
    lead["engine: API, its share of the layers"]
  end
  h1["Helper PC<br/>rpc-worker, more layers"]
  h2["Third PC, optional<br/>rpc-worker"]
  kv["KV store, optional<br/>chats put aside"]
  lead <-->|"SSH or trusted LAN"| h1
  lead <--> h2
  lead <--> kv
```

Tried with stand-ins only, not on real PCs.

### Checks, releases and updates

```mermaid
flowchart LR
  push[push to main] --> checks[checks]
  push -->|changes the program| rel
  night["00:00 UTC"] --> rel["release:<br/>checks, build, publish"]
  six[every 6 hours] --> eng[engines: newer version?]
  eng -->|RustingStrata| pr[pull request, you decide]
  eng -->|others, if patches and tests pass| push
  rel --> pc["your PC, while unused:<br/>build beside, try, switch"]
```
