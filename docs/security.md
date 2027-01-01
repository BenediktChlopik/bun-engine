# Security

<a id="security"></a>A review of our own code on 29 December 2026: the servers, the commands they start, downloads, keys and the GitHub job. **Not reviewed:** the inside of the engines (Rust, C++, the llama.cpp patches), the FPGA code and known faults
of the packages we use. Nothing was attacked for real; the findings come from reading the code and from stand-ins.

| Found | What it allowed | State |
|---|---|---|
| `rusting ahead` and `diet` passed everything on to the engine as if it came from the PC itself | a web page of another site (under a name that points at 127.0.0.1), or with `diet` on the network anyone with a user's key, reached what RustingStrata keeps for its owner: saved chats, a chat's files, MCP tools, commands in its Docker sandbox | **fixed:** only the API goes on (`/v1/...`, `/health`, `/props`), marked as forwarded |
| Servers of ours without a key (they listen on this PC only) did not look at where a request came from | a web page could keep the model busy and, with such a name, read its answers | **fixed** for the gate of `serve`, the pool, `share`, `diet` and `rusting ahead`: the `Host` has to be this PC and an `Origin` too. `BUN_ENGINE_ALLOWED_HOSTS=name,name` adds names |
| A compiled engine was taken through SSH from every PC whose address is in the pool file | whoever controls such a PC runs a program here | **fixed:** only from a PC you named in `cluster --rusting PC`, which then counts as yours. `BUN_ENGINE_TAKE_BUILDS=0`: from nobody |
| `bun-engine-server` (our own engine) let every web page read its answers and had no key unless one was set | a web page used the model and could stop the server | **fixed** by another session the same day ([patch 06](../patches/tritfabric/06-server-access.patch) of TritFabric): `Host` and `Origin` are checked, no CORS header unless asked for, the shutdown is guarded |
| The quality benchmark ran code that the model wrote with your rights, in a folder of its own only | a bad answer could delete or send your files | **fixed** by another session the same day: `grade` runs it in a `bubblewrap` jail without network, which sees only Python and writes only to one folder, with limits. Without `bwrap` it stops, unless you give `--no-jail` |
| The pool talks to servers on other PCs through plain `http` | keys and chats can be read in that network | **told at the start,** with the way through an SSH tunnel; `https` addresses work. Not encrypted by us |
| The GitHub job named its actions by a version that can be moved | a changed action would run with the job's rights | **fixed:** exact commits |
| Logs of a tester in `logs/` held the addresses of his home network | little; the repository is private | **masked** (`lan-1` ...); the history keeps them |

**What the web page can do since 29 December 2026:** whoever has its key can also start downloads, only from huggingface.co and into the model folders, and the jobs of `scripts/cli/cli_jobs.py`; the page passes on no other program or address.

**`telemetry send`** (off unless switched on) is the one thing here that pushes by itself, as soon as there is something new and at most once a minute: filtered numbers and rewritten log lines, as a new commit on a branch
`telemetry/<random>` of `origin`, never forced, never `main`, without asking for a password ([what goes](install.md#measurements-for-the-project)). Whoever reads
the repository reads them, and whoever has the key of the web page can switch it on. Not part of the review above.

What stays as it is, by design: an engine opened with `Q4_HOST=0.0.0.0` has **no key and no encryption** (trusted LAN only; the gates with keys are `serve`, the pool and `share`). `start voice --lan` is https with a key; its certificate is made on this PC and the browser cannot check it. The web page with `--lan` asks for its key, but the key
crosses the home network unencrypted, and with it servers can be started and stopped. In order were: the web page on this PC (key, `Host` check, no foreign scripts), the downloads (all with a checksum), the files of the keys
(readable by you only), two PCs as one model (everything through SSH) and the rights of the GitHub job; a search for keys in the files and the history found none.
