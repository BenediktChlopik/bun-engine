# Swarm: several small models instead of one

`bin/bun-engine swarm TASK` asks models of the [pool](pools.md): a **router** names the roles that a task needs, the **workers** of these roles
answer it, a **judge** makes one answer of theirs. **Off** until the pool file has a `"swarm"` part. Tested only with stand-ins for the models.
Whether it is better or faster than one large model is not measured ([#67](https://github.com/BenediktChlopik/bun-engine/issues/67)).

## Set up

Add the models to the pool as always (`bin/bun-engine cluster add`), then add by hand to `runs/pools.json`, beside `"pools"`, with your names:

```json
"swarm": {
  "router": "small",
  "judge": "qwen",
  "roles": {
    "code":      {"model": "coder", "about": "writes and fixes program code", "system": "You are a programmer."},
    "translate": {"model": "small", "about": "translates between languages"}
  }
}
```

| Key | Means |
|---|---|
| `roles` | at least one. `model` (needed): a model of the pool file; `about`: what the router is told; `system`: the system text of this worker |
| `router` | the model that picks the roles. Without it every task needs `--role` |
| `judge` | the model that checks the answers and writes one. Without it the answers are printed as they are |

Then:

```bash
bin/bun-engine start pool
bin/bun-engine swarm "Write a Python function that finds duplicates, and explain it in German"
bin/bun-engine swarm --role code --tokens 800 "..."     # these roles, without the router
```

## What happens

- The router is asked once, without thinking, with temperature 0. Its answer counts only if it holds nothing but names of roles; else nobody
  works, and you are told to say `--role`.
- Every worker gets the **whole task and nothing else** (no file, no chat history). All are asked at once; the pool makes them wait where it has
  to. With `cluster auto on` a model that is not loaded is started when there is room, else the pool refuses it.
- A worker that fails is named and left out. If the judge fails, the workers' answers are printed and the command ends with an error.
- Task, answers and times go to `runs/swarm/`.

## Open

None of this is built; most of it is not decided yet.

- Splitting a task into parts, and what of the context a worker then gets.
- Routing by rules or embeddings instead of a model; how often the router is wrong and what that costs.
- Roles that are not chat: pictures, speech, embeddings.
- Which small models to take, and how much memory each needs. The command downloads nothing.
- A place on the web page.
- The comparison itself: the same tasks with one Qwen4 and with a swarm, quality and time, and a run over several PCs.
