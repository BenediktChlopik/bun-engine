# A second web interface: CPM-o Desktop

[CPM-o Desktop](https://github.com/OpenBMB/CPM-o-Desktop) of OpenBMB is an agent harness in the browser: talk to it, show it something through the camera, and it hands the work to a second model that calls tools
and runs tasks in the background. `bin/bun-engine harness` starts it with the model of this project as that second model (issue #82). The [dashboard](commands.md#the-dashboard-web-page) of bun-engine is its own page, which took over the look and the way of use of CPM-o Desktop.

**What works today:** it is built, starts, shows its page and reaches our model (tried with a stand-in for the model). **It cannot chat yet:** everything, typed text too, goes through a voice model, MiniCPM-o 5.5,
which this project does not run yet ([#60](https://github.com/BenediktChlopik/bun-engine/issues/60)). Not tried with a voice server, on a real card or on NixOS.

## Fork notice

CPM-o Desktop is © OpenBMB under the Apache License 2.0. It is used as the base of this web interface: `harness build` fetches it from OpenBMB at the commit written in
[`scripts/servers/harness.py`](../scripts/servers/harness.py), and its `LICENSE` and `NOTICE` stay in the copy it compiles (`runs/harness/src/`). Changes of ours are patch files in `patches/cpm-o-desktop/`, so
each one is to be seen on its own; there are none so far.

## Start

It needs Node.js 22 or newer (NixOS: `nix-shell -p nodejs_22 pnpm`, not tried there) and about 1.3 GB of disk.

```bash
bin/bun-engine harness build     # once, and after an update: fetches and compiles
bin/bun-engine start harness     # http://127.0.0.1:46330/   in the background
bin/bun-engine stop harness
```

`bin/bun-engine harness run` starts it in the terminal instead. Options, for both:

| Option | Meaning |
|---|---|
| `--brain URL`, `--model NAME` | the model for the tasks, any OpenAI address. Without it: the [pool](pools.md), else the engine of `start` |
| `--voice URL` | the WebSocket address of a voice server, see below |
| `--queue` | only for ModelBest's platform, which has a waiting line |
| `--port N`, `--dry-run` | another port; only say what would be started |

The model for the tasks does not have to run when the page starts, but a task fails without it. What this command writes into `runs/harness/home/config.json` (the two models) cannot be changed on the settings page of the app.

## Voice

The app expects a realtime server with MiniCPM-o 5.5. [`bun-engine voice`](extras.md#talk-with-the-model-voice), which hears and speaks on the processor, is not one and the app cannot use it; to just talk with the model, take that. [`start duplex`](extras.md#realtime-voice-for-other-programs-duplex) speaks OpenAI's Realtime protocol; whether the app works with it was not tried. OpenBMB's own way on your own PC is [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni) (`llama-omni-server`) behind the
[local bridge of their demo](https://github.com/OpenBMB/MiniCPM-o-Demo/tree/o5.5/cpp) (gateway and worker), then `--voice ws://127.0.0.1:8066/v1/realtime`. **`llama-omni-server` listens on the whole network unless
you give it `--host 127.0.0.1`.** The weights are 21 GB and more, and the model card names English and Chinese; that the voice fits beside our model on a 6 GB card is not to be expected ([#92](https://github.com/BenediktChlopik/bun-engine/issues/92)).

## Before you use it

- **It acts.** The model for the tasks can read and write files, run shell commands and search the web. Its permission level at the start is "standard", which asks before effects outside its folder.
- **It is for this PC only.** It listens on 127.0.0.1 and refuses other host names. From another PC: `ssh -L 46330:127.0.0.1:46330 user@this-pc`, which the microphone needs too.
- **Downloads of its own:** with `--voice` it fetches speech recognition of about 230 MB shortly after the start (`CPM_ASR_AUTO_DOWNLOAD=0` stops that); without `--voice` this command turns it off.
- No German: the app comes in Chinese, English, French, Russian, Japanese and Korean. Its log (`runs/cli/harness.log`) is in Chinese.
