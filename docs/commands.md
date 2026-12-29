# Commands and the web page

Seven commands cover everyday use; `MODEL` is `qwen`, `muse`, `embed`, `speak`, `aitherzeal` or a GGUF file. The older commands still work
(`bin/bun-engine help --all`). The engines behind them have run on users' cards, the web page and the pool only with stand-ins.

```bash
bin/bun-engine                  # status: what runs, what is installed, what limits this PC
bin/bun-engine get muse         # download and prepare; asks first. Without a model: the list
bin/bun-engine start muse       # without a model: the web page
bin/bun-engine stop             # everything, or: stop muse
bin/bun-engine logs muse -f
bin/bun-engine bench muse       # tok/s; --report: all measuring steps; --tune (qwen, cluster)
bin/bun-engine pool             # several models: what is loaded; add, load, unload, swap, remove, plan, mode
```

Everything runs through one tool, `bin/bun-engine`. The dashboard is its web page: it shows what runs and starts and stops it. Building,
downloading, tuning and measuring stay in the terminal.

## Command line guide

```bash
export PATH="$PWD/bin:$PATH"      # once per shell, in this folder (NixOS: inside nix-shell)
bun-engine help                   # every command
bun-engine help strata            # more about one
```

A server runs either **in this terminal** (`bun-engine muse ...`, Ctrl-C ends it) or **in the background**:

```bash
bun-engine start qwen             # returns when it answers
bun-engine status                 # what runs, and where
bun-engine logs qwen -f           # its output
bun-engine stop                   # everything; or: stop qwen
```

**Qwen4 on the GTX 1660:**

```bash
bun-engine hardware               # what on this PC slows it down
bun-engine download UD-IQ3_XXS    # ~28 GB
bun-engine rusting build          # needs Rust 1.95 and the CUDA toolkit
bun-engine rusting tune --quick   # tries settings, keeps the fastest
bun-engine start qwen             # http://127.0.0.1:8080/v1
bun-engine bench                  # tok/s of the running server
```

| Server (`start NAME`) | Port | What it is | Needs first |
|---|---:|---|---|
| `qwen` | 8080 | Qwen4 on RustingStrata | `download UD-IQ3_XXS`, `rusting build` |
| `muse` | 8080 | Muse Glimmer on RustingStrata; `--llama`: on llama.cpp | `rusting build` (`--llama`: `llama build`), `download muse` |
| `share` | | this PC's card for another PC, while nobody plays ([how](two-pcs.md#the-gaming-pc-helps-while-nobody-plays)) | `rusting build`, the model file |
| `bantam` | 8080 | llama.cpp (Bantam) with FPGA boards: `--quant UD-IQ3_XXS` | `llama build` (CUDA), `download` |
| `cluster` | 8080 | one model on several GPUs and boards | `llama build`, `download` |
| `ternary MODEL` | 8080 | a ternary GGUF | `ternary build`, `ternary download ORG/REPO` |
| `fpga` | 8080 | bun-engine's own engine, on FPGA boards or the CPU ([the fourth engine](fpga.md#fpga-the-fourth-engine)) | `fpga build`, its model |
| `embed` | 8081 | embeddings | `llama build`, `download embed` |
| `speak` | 8082 | text to speech | `speak setup`, `download neutts` |
| `diet` | 8088 | long chats, shortened, in front of a running model ([how](long-chats.md#context-diet)) | `llama build`, `download embed`, a model that runs |
| `door` | 8092 | requests wait while the engine behind it loads or restarts ([how](quiet-hours.md)); [preserved thinking per chat](long-chats.md#preserve-per-chat) | nothing; the engine may come later |
| `pool` | 8000 | several models behind one address | `pool add NAME` |

Servers on port 8080 run one at a time, or give the next one `--port N`.

| To do this | Commands |
|---|---|
| See a plan without starting | `start NAME --dry-run` for `muse`, `qwen`, `bantam`, `cluster`, `fpga` |
| Fetch models | `download NAME` (`help download` lists the names) |
| Engines: `rusting`, `llama`, `strata`, `fpga`, `glimmer15` | all with the same words: `ENGINE build`, `run`, `tune`, `check` (`glimmer15`: the first two). `help ENGINE` lists the others. `build ENGINE` works too |
| Tune | `rusting tune` (`--quick`, `--minutes N`, `--prompt`), `pool tune` (several PCs together), `rusting check`, `strata tune`, `llama tune`, `fpga tune` (a board) |
| Measure | `bench [URL]`, `measure rusting\|qwen\|muse`, `rusting load` (how busy card and CPU are), `logs --day` (where a day went), `cpu-speed` |
| Two PCs as one | `cluster --rusting me@laptop` (Qwen4), `cluster --deepseek` |
| Long chats | `start rusting --shelf 8`, `--endless`, `--keep-thinking`, `--drop-thinking`, `--loop-guard act,note`; `start diet`; for one chat while it runs `preserve on\|off\|auto [N]` |
| Several models | `pool`, `pool add\|load\|unload\|use\|switch\|swap\|remove`, `pool mode\|group\|ungroup\|reload\|example\|plan\|up` |
| Share with others | `serve --users N`, `users add\|remove\|list`, `worker ADDRESS` |
| FPGA boards | `fpga plan\|rank\|pack\|tune\|table`, `dual`; behind llama.cpp `split-model`, `pack`, `llama check`, `layers` |
| Extras | `lora`, `trunk4`, `update` |

Settings come from the shell, for example `CARDS=0` (no FPGA board) or `Q4_HOST`: `bun-engine help run` lists them.

**Coming from `scripts/bantam.sh`?** It is gone. Put `bin/bun-engine` in its place; the commands kept their names, only `model` is now
`split-model`. Old `start-tuned.sh` files are updated at the next run.

## The dashboard (web page)

```bash
bun-engine web                    # prints the link: http://127.0.0.1:8090/#...
bun-engine stop web
bun-engine web install            # always there, under the same address
```

![The dashboard: Qwen4 reads a prompt, with its speed, what is left and how full the window is; below it the models to start and the pool](media/web-ui.png)

*Example data: a stand-in server and a made-up GTX 1660, not a real run. The numbers are invented.*

- **Top:** the video memory of each card.
- **Running:** what runs is on top, and what it does right now: reading (tok/s, how much is left), writing (tok/s) or waiting, and how full the window is. While a model loads: the last line of its log.
- **Start a model:** Muse and Qwen4; the other servers of the table above are behind **More servers**. **Options** has a field for your own, **Check** (the plan, without starting) and **Start with the PC**.
- **At the bottom** the answer to your last tap; **Details** shows all of it.
- **Pool:** start, stop, reload its file. Add models (also a copy of one), load, unload, switch and remove them. **Run these** loads the picked ones and unloads the rest, after a question.
- **Card pools:** name a group of cards and use it for models.
- **Below:** the hardware report, what the last command answered, and the logs.
- **Updates with the tool:** the page is built from the command table of `bun-engine`. After `git pull` the running web server and an open page follow by themselves.
- **This PC only,** unless you install it with `--lan`. From another one: `ssh -L 8090:127.0.0.1:8090 USER@THIS-PC` there, then the same link.
- The part after `#` is the key: whoever has the link can start and stop servers and set their options. Do not pass it on. A browser that opened the link once remembers the key; then `http://127.0.0.1:8090` is enough.

### Always there: the dashboard as a systemd service

```bash
bin/bun-engine web install              # this PC only: http://127.0.0.1:8090
bin/bun-engine web install --lan        # also for the phone: http://THIS-PC:8090, with a QR code of the link
bin/bun-engine web                      # the link again
bin/bun-engine web uninstall
```

No root needed: it is a service of your user (`~/.config/systemd/user/bun-engine-web.service`; `web install --dry-run` shows it). Port and key stay the same.

- **It comes back by itself** after a crash and when you log in. Already when the PC starts: `sudo loginctl enable-linger $USER`; the command tries it and says if it is still missing.
- **The models are independent of it.** What you start from the page keeps running when the page restarts or crashes. A plain `stop` ends the models and leaves the page; `stop web` ends the page until the next start.
- **It starts models with the settings of the shell in which you installed it** (`PATH`, `CARDS`, `CUDA_PATH`, ...). Changed something, or updated Python or CUDA? Run `web install` again, with `--lan` if you had it.
- **A model that starts with the PC, too:**

  ```bash
  bin/bun-engine autostart qwen              # or on the page: Options, Start with the PC. With options: autostart qwen --ctx 131072
  bin/bun-engine autostart off qwen
  ```

  It starts once after every start of the PC, not when only the page restarts, and a model you stopped stays stopped. If the PC goes down while the model loads, it is left out the next time, so that a crash cannot
  repeat itself forever; the page says so.
- **NixOS:** run it inside `nix-shell shell-rusting.nix`; the packages of that shell are then kept from the garbage collection. For the start without a login put this into `configuration.nix`,
  because otherwise a rebuild takes it away again if your `system.stateVersion` is [older than 25.11](https://code.ornl.gov/nix/nixpkgs/-/commit/7e0a5a65f4c64acfd6507e7110e6dc6c48232fc0):

  ```nix
  users.users.YOU.linger = true;
  networking.firewall.allowedTCPPorts = [ 8090 ];   # only with --lan
  ```

- **`--lan`:** only private addresses and a VPN such as Tailscale get in, and only with the key. But the connection is **not encrypted**: use it in your own network only. Other firewalls:
  `sudo ufw allow from 192.168.0.0/16 to any port 8090 proto tcp`. So that the address stays the same, let your router always give this PC the same one.
- **Checked** on 29 December 2026 with a real systemd 255 (Ubuntu, a user of its own, a stand-in as the model): crash, restart, update, another port, uninstall; the page in Chrome at the size of a phone. **Not checked:** NixOS, a restart of the PC (only imitated), a real phone.

### Where the live values come from

`status` and the page ask the engine itself, without changing anything in it. A server with keys tells nothing.

| Engine | Reading | Writing | Window |
|---|---|---|---|
| RustingStrata | tok/s, how much, how long still | tok/s | yes |
| Strata | only that it reads | tok/s | yes |
| llama.cpp | how much | tok/s | yes |

**"about" and "up to":** RustingStrata does not say how much of a prompt its cache already holds. If a chat goes on, the page takes the last one as known and says "about". In a test it said 90 where 122 tokens were new.
Read from the real RustingStrata (a tiny model, simulated card) and the real llama.cpp (a tiny model, CPU); Strata only with a stand-in.

[More about it](#bun-engine-start-stop-status-and-a-web-page)

## bun-engine: start, stop, status and a web page
[`bin/bun-engine`](../bin/bun-engine) is the one command line of the repo. `start` runs a server of the sections above in the background; build and
download first, as described there. It took over from `scripts/bantam.sh`, which is gone: the commands have the same names (only `model` is now
`split-model`), and `bun-engine help NAME` explains one. Tried with stand-ins only (`python3 tests/checks/cli_check.py`), and the background
servers also with llama-server and a tiny model on the CPU; not with a card or a real model file.
On NixOS run it inside `nix-shell`.

```bash
export PATH="$PWD/bin:$PATH"          # once per shell, in the repo
bun-engine start muse --ctx 16384     # check: "ready   : http://127.0.0.1:8080/v1"
bun-engine status                     # check: "muse   ready"
bun-engine logs muse -f               # the server's output; Ctrl-C ends only the watching
bun-engine stop                       # check: "muse   stopped"
```

| Command | What it does |
|---|---|
| `start muse\|qwen\|rusting\|bantam\|cluster\|ternary\|fpga\|embed\|speak [options]` | starts and returns when the server answers; options as for `rusting run --muse`, `rusting run` (both names), `run`, `cluster`, `ternary run`, `fpga`, `embed`, `speak`. `qwen` and `muse`: `--llama` takes llama.cpp, `--engine NAME` [another one](plan.md#which-engine-start-takes). `--port N`; `--no-wait` returns at once; `--dry-run` only prints the plan. `qwen` uses `runs/rusting/start-tuned.sh` of `rusting tune` if it is there |
| `start pool [--llama]` | all loaded models behind one address, port 8000 ([below](pools.md#hardware-pools-several-models)). `--llama`: this time Qwen4 on llama.cpp |
| `stop [NAME]` | ends the server and everything it started; without a name all of them, the web page too unless it is a service |
| `status [--json]` | state (`loading`, `ready`, `stopped`), address, process, running time, video memory |
| `logs [NAME] [-f] [-n N]` | the server's output, also after it ended |
| `web [--port N]` | the web page, port 8090 |
| `web install [--port N] [--lan]`, `web uninstall` | the web page as a [systemd service](#always-there-the-dashboard-as-a-systemd-service): always there; `--lan`: for the phone, too |
| `autostart NAME [options]`, `autostart off NAME` | this server starts with the PC; needs `web install` |
| `help [NAME]`, `help --json` | all commands, or more about one; `--json` is what the web page is built from |
| `strata`, `muse`, `run`, `cluster`, `download`, `build...`, `bench`, `measure`, ... | run in this terminal; `help` lists them all |

`muse` and `qwen` both use port 8080: run one of them, or give the second `--port`. State, logs and the web page's key are in `runs/cli/`.
Nothing starts by itself after a reboot, except the web page after [`web install`](#always-there-the-dashboard-as-a-systemd-service) and what you gave [`autostart`](#always-there-the-dashboard-as-a-systemd-service).

**Web page.** `bun-engine web` prints a link like `http://127.0.0.1:8090/#...`. The page shows the servers, the pool and the logs, and its buttons run
the commands above. The part after `#` is the key: whoever has the link can start and stop servers and set their options, so do not pass it on.
The page listens on this PC only; from another one, run `ssh -L 8090:127.0.0.1:8090 USER@THIS-PC` there and open the same link. Servers started from
the page get the environment (`CARDS`, `Q4_HOST`, ...) of the shell that ran `bun-engine web`.

**Updates.** The page has no list of commands of its own: its servers, buttons and forms come from the table in `bin/bun-engine`. After an update
(`git pull`) the running web server takes over the new table, restarts itself in place if `scripts/web.py` changed, and an open page loads itself
again; the link stays the same. A web server started before 26 December 2026 cannot do that yet: `bun-engine stop web`, then `bun-engine web`, once.
A running pool server keeps its old code until it is stopped and started.
