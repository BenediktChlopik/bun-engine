# Several PCs

## One server on each PC, one address

<a id="rusting-two-pcs"></a>**An RTX 2060 in a laptop and a GTX 1660 in a server, 16 GB of RAM each: one server on each PC, one address for both** ([with an RTX 3060 as the third](#rusting-three-pcs))**.** Two chats then write at the same time, each with its own card, drafts and 256K window; together that is about the sum of both cards.

```bash
# laptop: open it to the network (trusted LAN only: no key, no encryption). Charger plugged in, cable instead of Wi-Fi if you can
Q4_HOST=0.0.0.0 bin/bun-engine start rusting

# server: its own Qwen4, the laptop's, and one name for both
bin/bun-engine cluster add qwen --no-wait
bin/bun-engine cluster add laptop --url http://192.168.1.20:8080      # the laptop's address
bin/bun-engine cluster add both --among laptop,qwen                   # the laptop first, it is the faster one
bin/bun-engine start pool                                          # check: "ready   : laptop" in "bin/bun-engine logs pool"
curl http://127.0.0.1:8000/v1/models                               # check: qwen, laptop, both
```

- In a request `"model": "both"` goes to the PC that has already read the chat, else to a free one; a long chat waits for its PC rather than being read anew. If the laptop sleeps, the server answers alone, and the laptop is used again within 5 seconds after it is back.
  `"model": "laptop"` or `"qwen"` names one of them.
- **RAM:** by our count each PC has just enough with a window in 4 bits (about 14.1 of 15.5 GB behind a full window). A desktop on the laptop takes 1 to 2 GB more; then experts come from the SSD now and then.
- **If somebody plays on the laptop,** use [`start share`](#the-gaming-pc-helps-while-nobody-plays) there and `pool remote qwen ADDRESS` here instead: the model then leaves the card for a game, and the server's own card goes on.
- **One model over both PCs** is the other way: [next section](#qwen4-as-one-model-on-two-pcs). Each PC then holds only its part of the model, both cards read every prompt together, and with two chats both
  write all the time. 1.9.3 refuses it for Qwen4 ([RPC.md](https://github.com/RustingStudio/RustingStrata/blob/v1.9.3/docs/RPC.md)); [our patches 29, 35 and 36](../patches/rustingstrata/README.md) build it.
- Tested with stand-in servers only, never on two PCs.

<a id="rusting-three-pcs"></a>**An RTX 3060 in a third PC beside them.** The server with the GTX 1660 keeps the pool. All three run the same Qwen4 on RustingStrata.

```bash
# PC with the RTX 3060, if somebody plays on it: the model leaves the card for a game
bin/bun-engine users add server                                # prints a key
Q4_HOST=192.168.1.30 bin/bun-engine start share                # this PC's own address; check: "ready   :"
# ... or, if nobody plays there: Q4_HOST=0.0.0.0 bin/bun-engine start rusting     (port 8080, no key)

# server, after the steps for two PCs above
bin/bun-engine cluster add gaming --url http://192.168.1.30:8100 --key KEY     # without share: http://192.168.1.30:8080 and no --key
bin/bun-engine cluster add all --among gaming,laptop,qwen                      # the fastest first
bin/bun-engine cluster reload                                                  # check: "bin/bun-engine cluster" shows all of them
```

- **`"model": "all"`** goes to the card that will be done first by our estimate: what it still has to read of the chat, the replies that already run there, and how fast it reads and writes. The pool
  measures that on its own streamed answers. At the start all count as equal and the order of the list decides; after a few answers the RTX 3060 gets most chats, sometimes a second one while it still writes the first.
  The measured speeds are kept for the next start.
- **A game on the 3060:** a new request goes to the laptop or the server instead. A streamed answer that the game (or the network) cuts off goes on at the next PC where it stopped, or starts there again if there
  was no text yet. Not in the middle of a tool call or of JSON output: then the client gets an error and has to ask again.
- The weighing and the handing over were checked without servers, with made-up answers; **never run with three PCs.**

## Qwen4 as one model on two PCs

For a laptop with the RTX 2060 that has the model on its SSD, and a server with the GTX 1660 that starts everything. Both run RustingStrata with
[our patches 29, 35, 36, 38, 47 and 48](../patches/rustingstrata/README.md): the server computes the first layers, the laptop the rest, the n-gram table and the output.
**Checked with a tiny Qwen4 on one PC only** (a simulated GTX 1660, the same bits as two cards in one PC): never with the real model, on a card or between two PCs.
**No tok/s is measured.**

```bash
# both PCs: the same commit of this repository
git pull && git submodule update --init third_party/rustingstrata
nix-shell shell-rusting.nix                   # NixOS only; brings Rust, the CUDA libraries, ssh and sshfs
bin/bun-engine rusting build                  # on one of the two is enough, the other gets it at the start. Check: a line starting with "built   :"

# laptop, once: the model (28 GB)
bin/bun-engine download UD-IQ3_XXS

# server: the laptop has to let it in without a password (check: "ssh me@laptop true" asks for nothing)
ssh-copy-id me@laptop                         # once; no key yet: ssh-keygen first
bin/bun-engine cluster --rusting me@laptop --dry-run      # shows the commands
bin/bun-engine cluster --rusting me@laptop                # check: "ready   : http://127.0.0.1:8080/v1". Ctrl-C stops both PCs
```

<a id="abliterated"></a>**Another file of the model: `--model abliterated`** (asked for by the owner on 29 December 2026). [SC117's abliterated Qwen4](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF) is a GSQ-RCO IQ3_XXS file of
15.5 GB, Apache 2.0, whose maker changed a part of the weights so that the model refuses less. It is fetched **on the laptop**, which has the room; the server stores nothing of it and reads the
weights of its own layers from the laptop once, as above.

```bash
# server: all three typed here
bin/bun-engine cluster --rusting me@laptop --model abliterated --download --dry-run   # shows what would run on which PC, and does nothing
bin/bun-engine cluster --rusting me@laptop --model abliterated --download             # asks, fetches on the laptop (15.5 GB, the n-gram table only if none is there), then starts both
bin/bun-engine cluster --rusting me@laptop --model abliterated                        # from then on. Check: "ready   : http://127.0.0.1:8080/v1"

# or on the laptop itself, and for one PC alone
bin/bun-engine download abliterated          # check: "checksum ok" and "ready   :"
bin/bun-engine start rusting --model abliterated
```

- **With unchanged weights:** `--model gsq-rco` is [ISTA-DASLab's own GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (15.5 GB, Apache 2.0), the file that
  SC117 started from. It is taken at a fixed revision, checked and used the same way (`download gsq-rco`, into `models/qwen4-gsq-rco`). It answers otherwise than UD-IQ3_XXS: compare with
  `bin/bun-engine quality` first. Never loaded here.
- **What is fetched:** the model's first file into `models/qwen4-abliterated` on the laptop, checked against the checksum of its maker's list. A file of this model needs the n-gram table beside it as its
  second file: the one of `download UD-IQ3_XXS` is linked if it is there (its maker names that table as usable), else Unsloth's table is fetched, 11.5 GB.
- **RAM:** the file is 1.7 GB smaller than UD-IQ3_XXS, and on two PCs each holds only the experts of its own layers. `abliterated-iq3s` (16.6 GB) and `abliterated-iq2s` (13.4 GB, 2 bits) are the maker's other two.
- **What its maker measured** ([his page](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF)): with the IQ3_S file 5 refusals in 40 test prompts, and 1 with high reasoning effort; in his reference with another file of the model 99 of 100 before the change and 10 after. For IQ3_XXS 9 of 10
  quality questions right, as many as the file it was made from. Nothing of it was measured here. It answers what the original would not: what you do with that is yours to answer for.
- **Drafts:** another abliterated GSQ-RCO file of this model [kept its draft head useful](https://github.com/nicoloproietti/qwen4-gtx1660) on RustingStrata 1.8.6 (99 % of drafts accepted on rewrites, 67-69 % on prose), so `--users 1` drafts as usual.
- **Never run here:** that RustingStrata takes this file with Unsloth's table is read in the code of 1.9.1 only, not tried with 1.9.3, and `cluster --rusting` has not run on two PCs with any file. The first start will show it:
  the laptop's line `n-gram table:` and the server's `listening on`. Found while building this: the server could not open a model whose n-gram table is a link into another folder, which is how every
  `download UD-...` stores it; its mount of the laptop's folder now follows links.

| | what the two PCs do | against one PC |
|---|---|---|
| a prompt is read | both at the same time: while the laptop computes a piece of 512 tokens, the server computes the next | each has only its part of the layers to do; at best the two speeds add up |
| two or more chats write | both at the same time: the server computes the step of one half of the chats while the laptop computes the other's | at best twice what one chat gets here; no drafts |
| one chat writes (`--users 1`) | the server computes a guessed next token while the laptop computes the one before ([below](#one-chat-on-two-pcs)); after a wrong guess one after the other | calculated 42 tok/s, with the usual drafts 39, without both 33 |
| memory | each PC holds the experts and the window of its own layers only | about 5 GB of experts on the server and 9 GB on the laptop instead of 14 GB on each |

- **Which is for what:** [one server on each PC](#rusting-two-pcs) gives every chat its own card with drafts, and one PC goes on when the other is off; each PC then needs the whole model in its 16 GB.
  One model on both gives each chat both cards for reading, leaves room in RAM, and stops when one PC is gone. **Which is faster for your chats is not measured:** try both and compare the `timings` in the answers.
- **Chats:** `--users N` (4) at once, each with the whole window (`--ctx`, 262,144). Where by an estimate the memory does not suffice for 4, the start takes 3 or 2 and says so (`chats   :`); a typed number is taken as it is. With 2 or more no chat drafts, and a chat that writes alone goes through one PC after the other; `--users 1` is the faster choice for a
  single user. A next turn reads the last reply again, a few hundred tokens: the server cannot hold a second state for the laptop to fall back on, and a kept reply whose thoughts the next prompt leaves out would cost
  the whole chat. With a program that sends the thinking back, or with [`--keep-thinking`](long-chats.md#preserved-thinking), the reply fits and can stay: `cluster --rusting me@laptop -- --keep-thinking --set STRATA_RPC_HISTORY=0`. A chat that had to give its place to another stays in RAM and comes back without being read again, each PC holding its own layers ([patch 55](../RUSTING_PATCHES.md), set by itself; `--cache-ram` counts both PCs together). Where every PC has the room, `cluster --rusting` raises it from the engine's 4 GB to at most 8 GB by the free RAM at the start, each PC keeping 2 GB free; not in a pool, there `-- --cache-ram 8192` sets it. Checked on a simulated card only.
- <a id="one-chat-on-two-pcs"></a>**One chat, both PCs busy** ([patch 38](../RUSTING_PATCHES.md), `--users 1`): the tokens of a chat come one after the other, so one PC would always wait. Instead the draft head guesses the next token, and the
  server computes its layers for it while the laptop still computes the token before. Right: half of the next step is done already. Wrong: the server goes back by one token. The answers are those without drafts.
  By itself the engine measures this against the usual drafts and keeps the faster way (`-- --set STRATA_RPC_GUESS=1` forces it, `=0` switches it off). The 42, 39 and 33 tok/s are our calculation with 12 ms for the server's layers, 18 for the
  laptop's, 2 for a guess and 70 % right guesses. **It does not reach the sum of both cards (about 66)**: that would need every guess to be right. **Checked on a simulated card only** (the same bits as without guesses); no speed is measured.
- <a id="guess-three-pcs"></a>**One chat on three PCs: the first one guesses** ([patch 74](../RUSTING_PATCHES.md), off by default): `cluster --rusting me@laptop --helper me@gaming --users 1 -- --set STRATA_RPC_GUESS_FIRST=1`, on the web page
  "One chat on three PCs: guess ahead". The first PC (the server, or the `--first` one) computes its layers for the guessed token ahead. Right: the other PCs compute that token one after the other as before, so only the first PC's share of a
  step can be saved. The answers are those without drafts, and the engine again compares this with the usual drafts.
  **The third PC guesses too** ([patch 90](../RUSTING_PATCHES.md), web page "On, both"): add `--set STRATA_RPC_GUESS_SECOND=1`. The first PC's rows of the guess are handed on to it while the laptop computes, so a right guess has been through both. This pays only if
  the two PCs together are done before the laptop. Not with `--endless`, and a fourth PC is not asked ahead. **Patch 90 compiles, not run**; no speed is measured: compare the `timings` with and without.
- <a id="rounds"></a>**One chat: check and draft at the same time** ([patch 92](../RUSTING_PATCHES.md), off by default): `cluster --rusting me@laptop --users 1 -- --set STRATA_RPC_ROUNDS=1`. While the laptop checks a round of drafts, the server computes the next one, and takes it back if a draft
  was wrong. Only after a round that was right throughout, and only every other round. The drafting costs the laptop more, so **it can be slower**; compare the `timings`. The server needs this build too (`rusting build`); with an older one there are no rounds. **Compiles, not run.**
- <a id="where-the-time-goes"></a>**Where the time goes** ([patch 71](../RUSTING_PATCHES.md), off by default): the [night shift](benchmarking.md) turns it on for its cluster tuning, keeps the lines in `runs/pool-tune/rpc-times.log` and says under each try one line per PC (ms a token); by hand: `cluster --rusting me@laptop -- --set STRATA_RPC_TIMES=1`. While a chat writes, the log says every 64 tokens, per token: what each PC computed, the network,
  how long a card did nothing, the experts on the CPU, stalls for the drive and swap. The card's clock is not in it; `nvidia-smi dmon` on that PC beside it shows it. **Never run between real PCs.**
  The web page shows the last report of each such log as a table, one line per PC (on the first page, "Where the time goes"; only if there is a report).
  To read it: the PC whose "computes" is largest sets the pace, "does nothing for" is what each other card loses per token. With `--stages`, "this PC" and "network" are only rough.
- **Experts on the cards,** our simulation of the memory plan at 256K with two chats: 3,402 of 3,584 on the server (layers 0 to 13) and 2,048 of 6,656 on the laptop (layers 14 to 39 and the output), together 5,450 of 10,240.
  A 6 GB card that holds the whole model has 1,567 of them. [Why that counts](rusting-research.md#how-much-of-the-model-lies-on-the-card); it says nothing about speed.
- **The layers** are divided by the speed of the two cards, 36 % for a GTX 1660 beside an RTX 2060; `--split 45,55` (server, laptop) sets them. If `nvidia-smi` shows one card waiting most of the time, give the other fewer;
  more layers on the server also put more of the laptop's experts on its card.
- **The window** is stored as `rusting run` does it for the smaller card and RAM: in RAM and in 4 bits, up to 0.4 GB on the server and 1.0 GB on the laptop for a chat that fills 256K. `--kv q8` on both is closer to the
  engine's 16 bits and takes twice that, which the divided model leaves free.
- <a id="a-third-pc"></a>**A third PC** (`cluster --rusting me@laptop --helper me@gaming`, on the web page "A third PC"): it computes layers in the middle, between the server's and the laptop's, and its card holds its share of the experts.
  `--helper` once for each further PC; `--split` then takes one number for each, in the order server, helpers, laptop (by itself: by the speed of the cards, about 22,41,37 for a GTX 1660, an RTX 3060 and an RTX 2060).
  `--first me@gaming` puts that helper in front: it computes the first layers and runs beside the two others, which compute one after the other. `--split lanes` gives the first PC as many layers as it computes while
  all others do, within the memory of each card (RTX 3060 first, then GTX 1660 and RTX 2060: 58,15,27). `--split memory` goes by speed, but gives no card more layers than it holds with their experts (GTX 1660, RTX 3060, RTX 2060: 25,47,28 in place of 22,41,37, because the 2060's 6 GB hold about 11 layers). All three are calculated from the cards, **not measured**; [`cluster tune`](pools.md#tune-one-model) tries them.
  It needs Linux, this repository (`--repo`) and the engine.
  <a id="helper-without-files"></a>**It needs no model files** ([#113](https://github.com/BenediktChlopik/bun-engine/issues/113)): without them it reads its layers once from the laptop, as the server does, and stores nothing on its disk. It needs `sshfs` for that (Ubuntu: `sudo apt install sshfs`; NixOS: `shell-rusting.nix` brings it),
  but no SSH key for the laptop: the server joins its two connections, read-only, so each start sends the helper's share through the server's cable (about 40 to 50 s for 5 GB with gigabit, calculated; the laptop sends both shares).
  If the files are on its own disk it reads those. `--download` fetches them there, after asking; if they do not fit, it reads over the network. A helper in a Docker container (`--docker`, Unraid) needs the files: `sshfs` does not work in it.
  Tried with the real `sshfs` on one PC, with a made-up file and a stand-in for the engine, **never between real PCs**.
  The server connects to it through SSH, like to the laptop, and all data between the
  other two PCs goes through the server, so it travels the server's cable twice. Only the server computes while the laptop does; the helpers compute one after the other while both wait, and with a helper one chat guesses no token ahead unless [asked](#guess-three-pcs).
  **A third PC can make it slower:** measure with and without. **Never run:** not on real PCs, and the engine itself is untested with Qwen4 and two workers. 
  **A game on a helper:** it is left out. The helper is watched as by [`share`](pools.md) (a game of Steam, Lutris or umu, `share play` or `share pause` there, a program with 1.5 GB of video memory); the cluster then starts anew
  without it, which takes as long as a start. When the game is over for two minutes and nobody is asking, it starts anew with it. A helper that does not answer is left out too.
  **A game on the PC with the model files:** with `--copy DIR` (this PC has the model files too; in `pools.json`, in the model's `args`) that PC is watched as well. A game ends the engine there at once, and this PC runs it with the helpers and the same number of chats, also when that PC is off. When that PC has been free for two minutes and nobody is asking, the cluster goes back. Without `--copy` it is not watched. A game on this PC ends everything until it is over.
- <a id="tuned-in-the-cluster"></a>**What `rusting tune` found on each PC counts here too** ([#116](https://github.com/BenediktChlopik/bun-engine/issues/116)): each PC takes the settings of its own card that work with several PCs, such as its kernels and which experts it holds.
  Drafts (`--mtp`) and the lent prompt buffer (`STRATA_LEND_PREFILL`) are for one chat: only the PC that writes takes them, and only with `--users 1`. `--bridge` does not work with several PCs. The size of the pieces (`--chunk`) and of the window stay the same on all PCs.
  The start says for each PC what is on, what is not and why (`tuned   :`). `--tuned off` starts without. **Whether it makes the cluster faster is not measured.**
- <a id="tune-lossy"></a>**`cluster tune --lossy`** (off by default) also tries, on all PCs at once, the [settings that change answers](rustingstrata.md#tune-lossy): the engine's switches, `--tail-skip 6` (only with one chat
  at a time), `--short 128` and `--kv q4`; not `--boards`, and `--prefill-cpu` was never checked with several PCs. What is kept stands in the model's entry of the pool file (`"over_pcs"`, `"lossy"`), and the result, every start
  and `status` say which are on. Without the flag nothing of the kind is tried, kept from an earlier run or taken from a PC's own `rusting tune --lossy`. A normal start does take such a PC's settings, and warns.
  For copies (`--copies`) a PC that was not tuned with `--lossy` is tuned again with it. **Never run on real PCs.**
- <a id="hand-over"></a>**Read on all PCs, write on the fastest alone** (`--hand-over`, on the web page "Read together, write on the second PC"; [patch 60](../RUSTING_PATCHES.md)). Writing goes word by word through every PC, so
  one model over several is slower at writing than the fastest card alone. With this option the other PC loads **all** layers: put the RTX 3060 there, as in `cluster --rusting me@gaming --helper me@laptop --hand-over`, started on the server.
  A prompt of 2,048 tokens or more (`STRATA_RPC_HANDOVER=N` there: of N) goes through the PCs like through a pipeline, each computing its layers of another piece at the same time; then the other PCs' part of the window goes to it,
  only the rows it does not have. Shorter prompts and every answer it handles alone.
  **It has to hold the whole model then, on its card and in free RAM**, else it reads the rest from the drive for every word: a real start of three PCs wrote 2 to 6 tok/s with about 9 GiB of RAM free beside an RTX 3060
  ([#101](https://github.com/BenediktChlopik/bun-engine/issues/101)). So the start asks that PC for its free RAM, its card and the size of the model, and where less than 2 GiB would be left it leaves `--hand-over` off,
  says why, and writing goes through all PCs, each with its own layers on its card. `--hand-over-always` does it anyway. A model on a hard drive, on NTFS or on a network share is named for each PC (`drive   :`). With `--hand-over` the RAM for chats put aside (`--cache-ram`) is
  also set by what the model leaves free there, as on one PC.
  **`cluster tune` tries it last** and keeps it where it is faster; what it found for writing through all PCs stays beside it (`--else-split`), so each start of the pool takes the one that the free RAM allows.
  A try on which that PC is short of RAM is no measurement, and the same command tries it again.
  **Expected, not measured:** reading at most the sum of the cards, about 1,600 tok/s from figures of one card each (RTX 3060 about 1,000 by its owner, GTX 1660 and RTX 2060 about 300 each); writing as on that PC alone
  (others report 64 to 72 tok/s for an RTX 3060, with 29 GB of RAM). **Gigabit Ethernet caps it** (calculated): a piece of 512 tokens is 16 MB, two of them pass the server's cable each way with three PCs, about 1,800 tok/s.
  The window goes over once per long prompt, about 1 s for 30,000 new tokens and 8 s for 256K. A game on a helper works as before: the cluster starts anew without it.
  **That PC (not the helpers) needs the model's files on its own disk and is needed for every answer: a game on it is watched only with `--copy` (below), else stop the cluster before playing.** Not with `--endless`.
  Checked on a simulated card only, **never run on real PCs**.
- <a id="three-stages"></a>**Every PC works on its own chats** (`--stages`, on the web page "Three PCs at once"; [patch 66](../RUSTING_PATCHES.md)). Without it, while the server computes a step both helpers wait,
  and only one helper computes at a time. With it a step of the chats, or a piece of a prompt, goes from one PC to the next while the other PCs work on others: `cluster --rusting me@gaming --helper me@laptop --stages --users 3`.
  It needs a helper (three PCs or more) and three chats that write at once; one chat alone writes as before. Same answers. Not with `--endless` or `--hand-over`. `cluster tune` tries it, also with `STRATA_RPC_STAGES=2`, and keeps what is faster.
  **Expected, not measured:** #101 calculated 1.6 to 1.7 times the writing speed with three chats or more. Checked on a simulated card only, **never run on real PCs**.
  To try beside it: `--stages -- --set STRATA_RPC_STAGES=2` ([patch 73](../RUSTING_PATCHES.md)) passes the next step on to the last helper before the writing PC computes. Compare both with the same chats.
- <a id="kv-store"></a>**Chats put aside on one more PC** ([#122](https://github.com/BenediktChlopik/bun-engine/issues/122)). A chat that is put aside and would be dropped because the RAM for such chats (`--cache-ram`) is full
  goes to an RTX 3060 in one more Linux PC and comes back when its next prompt arrives, without being read again. That PC computes nothing and needs no model: only this repository (`git pull` there), the NVIDIA driver and a key login from the server.
  It keeps the chats on its card (all but 1 GiB) and in its RAM (at most 8 GiB, leaving 4 GiB available); the data goes through the server, through SSH, and the store listens on 127.0.0.1 only (port 50070).
  - **By itself:** the start takes a PC with an RTX 3060 that an earlier `cluster --rusting` named and that does not compute in this one (not a helper, not the laptop, not one whose card `share` or the pool uses).
    No other address is asked. A helper keeps computing: to make it the store instead, take it out of the helpers (`cluster pcs me@laptop`).
  - **By hand:** `cluster --rusting me@laptop --kv-store me@gaming` names one and it is remembered; `--kv-store off` starts without.
  - **All engines of the cluster need [patches 70 and 110](../RUSTING_PATCHES.md)** (`rusting build`). Without it, with `--hand-over`, with port 50070 taken on the laptop, or with no such PC, the cluster starts as before and one line `store   : none:` says why. In a pool: `"args": ["--kv-store", "off"]`.
  - **A game there** takes the card: the chats stay as far as they fit in RAM, and after the game they go back to the card. **The loss of that PC stops nothing:** its chats are read again, and once it has answered for two minutes the store is started anew.
    The start says `store   : there, N GiB more for chats put aside`, later `store   : gone:` with the reason if it ends.
  - **Did it help:** `bin/bun-engine logs --day` says how much long chats still read anew (`anew`) and how many chats went to the store and came back (`store`).
  - Only Qwen4. **Never run on real PCs; no speed is measured.**
- **What it expects on the laptop:** an SSH server (NixOS: `services.openssh.enable = true;`), this repository in `~/bun-engine` (else `--repo DIR`), the model where its `rusting run` finds it (else `--dir DIR`).
  It must not go to sleep, and it should be plugged in.
- **Nothing big is stored on the server.** It mounts the laptop's model folder with `sshfs`, read-only, and reads its own layers once, about 5 GB; the first answer waits for that. `--copy DIR` reads a copy from the server's
  own SSD instead (a file that holds only the n-gram table is not needed there).
- **Wired Ethernet, not Wi-Fi:** a piece of 512 tokens is 16 MB on its way back.
- **Chats longer than the window:** `--endless` ([how, and what it costs](long-chats.md#endless-window)).
- <a id="pictures-on-two-pcs"></a>**Pictures** ([patch 48](../RUSTING_PATCHES.md)): `bin/bun-engine download vision` on the PC with the model files, the laptop; it reads the picture and hands the server its rows. The start then finds the
  file by itself, `-- --vision off` leaves it out. A chat with a picture writes without drafts and without guesses, so slower than one with text alone. Checked on a simulated card with made-up pictures, **never with the real file or on two PCs.**
- **Not with it:** saving chats to files, `--boards`, `--loops`, `--fast`, drafts beside several chats (patch 33).
- **Security:** everything goes through SSH, both engines listen on 127.0.0.1 only. `Q4_HOST=0.0.0.0` before the command opens the API on the server to the network, without a key: trusted LAN only.
- **If a PC or the network fails,** everything stops with a message; start it again. Not so for the PC that [keeps chats put aside](#kv-store).
- By hand, without SSH: the engine's `rpc-worker` on one PC and `bin/bun-engine rusting run --rpc HOST:PORT` on the other; both need the same `--kv`. The connection is then not encrypted.

## The gaming PC helps while nobody plays

An RTX 3060 in another Linux PC joins the pool of this one. **While nobody needs that card it answers, as the faster one. When a game starts there, the model leaves the card and the
GTX 1660 or RTX 2060 here goes on**, also in the middle of an answer. After the game the 3060 comes back by itself. One address for all of it: `http://127.0.0.1:8000/v1`.

**On the gaming PC** (Linux, NVIDIA driver; the model is about 28 GB to download, ask first):

```bash
git clone --recurse-submodules https://github.com/BenediktChlopik/bun-engine && cd bun-engine
bin/bun-engine download UD-IQ3_XXS                   # about 28 GB
bin/bun-engine rusting build                         # needs Rust 1.95 and the CUDA toolkit; check: a line starting with "built   :"
bin/bun-engine users add main-pc                     # prints a key: copy it
bin/bun-engine share run --dry-run                   # check: "the card is free"; with a game running: "needed by ..."
Q4_HOST=192.168.1.20 bin/bun-engine start share      # this PC's own address; check: "ready   :"
bin/bun-engine share status                          # check: "qwen answers" after a minute or two
```

Its firewall has to let the main PC in on port 8100 (with ufw: `sudo ufw allow from MAIN-PC to any port 8100 proto tcp`).

**On the main PC:**

```bash
bin/bun-engine cluster add qwen --gpus 0                               # if it is not in the pool yet
bin/bun-engine cluster remote qwen http://192.168.1.20:8100 --key KEY  # check: "answers :"
bin/bun-engine start pool                                           # if it does not run yet
bin/bun-engine cluster                                                 # check: "first: http://192.168.1.20:8100, its card is free"
```

- **What counts as a game:** whatever Steam, Lutris or umu (Heroic, Bottles) start, from the first second. Also any program with 1.5 GB of video memory, or one that uses 15 % of the card
  twice in a row (`--load`), such as Blender. The desktop and an open browser do not count. `--game NAME` and `--ignore NAME` correct it.
- **What is freed:** the whole engine ends, so its video memory, RAM and CPU threads are free too. A running answer gets 5 seconds to finish (`--grace`).
- **To be safe with games that grab all video memory at once,** set this as the launch options in Steam: `/PATH/TO/bun-engine/bin/bun-engine share play %command%`. The game then starts only when
  the card is free.
- **By hand:** `share pause`, `share pause 90` (minutes), `share resume`. The model comes back 2 minutes after a game (`--after`).
- **At every login:** `mkdir -p ~/.config/systemd/user && Q4_HOST=192.168.1.20 bin/bun-engine share unit > ~/.config/systemd/user/bun-engine-share.service`, then
  `systemctl --user enable --now bun-engine-share`. Then without `start share`.
- **Two requests at once:** the 3060 takes one, this PC the other one.
- **Long chats:** what the 1660 has read, the 3060 has to read again. So a long chat stays here for some answers after a game and moves only when it pays off. Short ones move at once.
- **An answer that breaks off** goes on here from the last word, or starts again if there was no text yet. Not possible in the middle of a tool call or of JSON output: then the client gets an error
  and has to ask again.
  - **In the reply itself:** an engine that can is given the unfinished reply, with its thoughts, and writes on in it: RustingStrata (not inside the thoughts, not behind a blank or a new line), llama.cpp and
    Strata (inside the thoughts too). Everywhere else, and when a server refuses it, a new message asks for the rest, the thinking closed after one token (the thinking switches stay, so the chat stays read). Read from the engines' sources; no engine was run.
- **Another engine there:** `start share --engine strata` (after `strata setup`) or `--engine muse` (Muse on llama.cpp); Muse on RustingStrata: `start share -- --muse`. The engine's own options go behind `--`. Use the same model on both PCs.
- **`pool remote qwen off`** ends it. The connection has a key but **no encryption**: only in your own network or through a VPN.

**Speed, estimated:** 54-77 tok/s on the 3060, against 33 tok/s that a user measured on a GTX 1660. **Never run with a real card, a real game or two PCs:** tested with stand-ins for the cards, the
engines and the game (`python3 tests/checks/share_check.py`). How fast a real engine leaves the card is not measured; after 3 seconds it is ended by force.

## One build for all PCs

**An engine is compiled once, on one PC, and the others of the pool take the finished program.** No command of its own, `rusting build` does it:

- **Another PC has this version:** it comes from there through SSH, nothing is compiled.
- **No PC has it:** it is compiled here, and every other PC that lacks it gets it.
- **A start** (`start rusting`, `start pool`, `cluster --rusting`) takes it from another PC too, if it is missing here or older than the repository asks for. It never compiles.

After an update: `git pull` on every PC, then `bin/bun-engine rusting build` on one of them. The same holds for llama.cpp with `bin/bun-engine llama build`.

- **Which PCs:** the one of `cluster --rusting me@laptop` (remembered at the first start), and those whose address is in the pool (`url`, `remote`). `ssh ADDRESS true` has to work without a question
  (`ssh-copy-id`; another user name there: `~/.ssh/config`), and the repository has to be in `~/bun-engine` there (cluster: or in `--repo DIR`). A PC that does not answer is left out after 5 seconds.
- **Different cards are no problem:** RustingStrata compiles its GPU code when it starts, llama.cpp's fits every card from the GTX 10 on. **With other PCs the CPU part** is made for every CPU with AVX2 (Intel
  since 2013, every Ryzen) and not for one model; if that costs speed is not measured. A PC alone compiles for its own CPU, as before.
- **The same kind of Linux:** a program from NixOS does not start on Ubuntu, nor the other way round, and llama.cpp needs the same CUDA version. That PC keeps what it has, and the message says so. `rusting build --again` compiles
  there in any case.
- **What is checked before the old program is replaced:** same commit of the engine and same patches, CPU, and that it starts. A server that runs goes on with the old one until it is started again.
- **Not shared:** Strata (its setup downloads a finished engine), the library and the plugin for FPGA boards (`llama build --again` makes the plugin). `rusting tune` stays a matter of each PC.
- **Security:** programs go from one PC to the other. Whoever controls one of them controls the others' engine: only PCs of your own.
- **Never run between two PCs or with a real engine.** The check with stand-ins for ssh, the compiler and the engine passes (`tests/checks/binaries_check.py`).

## DeepSeek V4.1 Flash on two PCs

For a laptop with the RTX 2060 that has the files on its SSD, and a server with the GTX 1660 that starts it and answers. Both run RustingStrata with
[our patch 28](../patches/rustingstrata/README.md): the server computes the first layers, the laptop the rest and the Engram table. **Checked with a tiny
model on one PC only** (two processes give the logits of one, bit for bit): never with the real model, on a card or between two PCs.

```bash
# both PCs: the same commit of this repository
git pull && git submodule update --init third_party/rustingstrata
nix-shell shell-rusting.nix                   # NixOS only; brings Rust, the CUDA libraries, aria2, ssh and sshfs
bin/bun-engine rusting build                  # check: a line starting with "built   :"

# laptop, once: the only place for the big files (214 GB)
bin/bun-engine download deepseek              # DEEPSEEK_DIR=/folder for another place

# server: the laptop has to let it in without a password (check: "ssh me@laptop true" asks for nothing)
ssh-copy-id me@laptop                         # once; no key yet: ssh-keygen first
bin/bun-engine cluster --deepseek me@laptop --dry-run      # shows the three commands
bin/bun-engine cluster --deepseek me@laptop                # check: "ready   : http://127.0.0.1:8080/v1". Ctrl-C stops both PCs
```

- **What it expects on the laptop:** an SSH server (NixOS: `services.openssh.enable = true;`), this repository in `~/bun-engine` (else `--repo DIR`), the model in its
  `models/deepseek` (else `--dir DIR`). It must not go to sleep, and it should be plugged in.
- **Nothing big is stored on the server.** It mounts the laptop's folder with `sshfs`, read-only, and reads only its own layers. An expert that is in neither its
  RAM nor its card crosses the network: about 0.1 GB/s on Gigabit Ethernet, against several GB/s from an SSD. So it takes only as many layers as fit there:
  with 16 GB of RAM and 6 GB on the card layers 0-7 of 40, about 21 GB. `--layers 2` gives it less, `--layers 14` or `20` more (the model
  can be cut before layer 1, 2, 8, 14 or 20 only).
- **Faster if the server has room:** `--copy DIR` reads the five model files (104 GB, without the Engram table) from the server's own SSD. Then `--layers 20` fits.
- **What to expect, an estimate from the engine's own figures above:** 1-3 tok/s written, 0.5-2 tok/s read, so a prompt of 1,000 tokens takes 8 to 30 minutes. One answer at
  a time; further requests wait. A follow-up question reads only what is new, but two chats in turn read everything again each time. The window is 32,768 tokens (`--ctx N`) and
  takes about 82 KB of RAM a token, four fifths of it on the laptop.
- **Whether two PCs are faster than the laptop alone is open.** They compute one after the other. What is gained is memory: more experts in RAM and on
  cards, less read from the SSD. Compare with `bin/bun-engine rusting run --deepseek` on the laptop.
- **Wired Ethernet, not Wi-Fi.** The first answer is slow, because the server's layers come over the network once.
- **Security:** everything goes through SSH, both engines listen on 127.0.0.1 only. `Q4_HOST=0.0.0.0` before the command opens the API on the server to the
  network, without a key: trusted LAN only.
- **If a PC or the network fails,** everything stops with a message; start it again.
- **A third PC** ([our patch 61](../patches/rustingstrata/README.md)): add `--helper me@gaming`, once for each. The layers go this PC, the helpers, the
  laptop, one after the other: more memory, no more speed. `--split 8,12,20` says how many each computes (`--layers` is for two PCs). The model is
  cut only before layer 1, 2, 8, 14 or 20, so all PCs before the laptop share layers 0-19 at most and the laptop always computes the other half.
  A helper has this repository in `~/bun-engine`, built, and lets this PC in without a password; without the five model files in its
  `models/deepseek` it reads its layers over the network (with `sshfs` there). **Run with stand-ins and a tiny model only, never on three PCs.**
- Without this command, by hand: the engine's `rpc-worker` and `--rpc` (several: `--rpc A,B`). Qwen4 is divided the same way with [`cluster --rusting`](#qwen4-as-one-model-on-two-pcs).
