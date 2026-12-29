# Using the quiet hours: front door, later, night

Tools for the time in which [nobody asks](speed.md#free-resources). None starts by itself. **Checked with stand-in servers only, not with an engine or a card.**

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
- After the first comment line an answer has the status 200. An error then comes inside the stream.
- `GET /health` at the door says `ok` while the engine is away too, because the door takes requests then.
- **The pool is different:** it answers 503 at once for a model that is not loaded, so that a program can take another one. To let requests for the pool wait: `start door --engine http://127.0.0.1:8000`.
- It listens on this PC only. With `Q4_HOST=0.0.0.0` it wants a [key](commands.md).

## When was nothing to do?

`bin/bun-engine logs --day` says it in one line, here for [that day on the GTX 1660](speed.md#free-resources):

```
free     : 14.4 of 21.6 h, 4 pauses over 30 min (12.8 h), 120 shorter ones (1.5 h)
```

- It works for Strata and RustingStrata. Both write times in whole seconds, so gaps of up to one second do not count; counted with them it was 200 shorter pauses.
- RustingStrata writes the time without the date. A pause of more than a day therefore looks shorter than it was.
- `--json` (`benchmarks/server_day.py LOG --json`) has the same figures by length.

## Tasks for later: the model works while you do not

```bash
bin/bun-engine later "Write tests for this file, as text" --file src/app.py
bin/bun-engine later run            # does the list, each task after 120 quiet seconds
bin/bun-engine later list
bin/bun-engine later show 1
```

- **A real request comes first.** It ends the running task at once, and the task begins from the start in the next quiet time. RustingStrata 1.9.1 cannot go on with a half answer of a chat. What was written stays readable with `later show`.
- **It only writes text.** No command is run, no file of yours is changed, and the model gets no tools.
- `later run` needs the front door, with your programs behind it. It ends when the list is done; `--stay` waits for new tasks.
- The list is in `runs/later/`, for your eyes only. A task with `--file` holds a copy of that text.

## The night shift: tuning while nobody asks

```bash
bin/bun-engine night --dry-run      # only says what it would stop and start
bin/bun-engine night                # stays in this terminal; Ctrl-C ends it
```

After 30 quiet minutes it stops the server, runs `rusting tune --minutes 20`, and starts the server again with the same options. The next slice goes on where this one stopped, until everything is tried.

- **Somebody asks meanwhile:** the front door holds the request, the tuning ends, the server starts. On a laptop with the model still in RAM a start took 10 seconds (one start in its log); from the disk it takes longer.
- **The server comes back whatever happens:** after an error, Ctrl-C or `kill`. After `kill -9` or a power cut the next `night` starts it.
- **What it costs:** chats put aside in RAM are gone after a slice, and the next message reads its chat anew. [`--shelf 8`](long-chats.md#chats-on-the-ssd) keeps them on the SSD.
- A program that uses port 8080 itself, past the door, finds nobody there during a slice.
- Only for Qwen4 on RustingStrata, started with `start qwen`. It never starts with the PC.
