# FreeLLM: free models of providers on the internet

**What you ask there leaves this PC.** Prompts, code, file contents and tool results go to the provider that answers. Some free plans keep them or train on
them. The answers come from strangers' models, and so do the tool calls in them. Everything is off until you switch it on; the local models stay the normal
case. Tried only with a stand-in for the providers: **no real provider, account or key** ([#144](https://github.com/BenediktChlopik/bun-engine/issues/144)).

FreeLLM is [kaiser-data/free-llm-proxy-router](https://github.com/kaiser-data/free-llm-proxy-router) (MIT, v0.1.24, `third_party/freellm-proxy` with
[our patches](../patches/freellm-proxy)): one address on this PC (port 8095) that hands a chat to a free model of a provider, and to the next one when that
one is full or fails.

## Set it up

```sh
bin/bun-engine freellm build            # once; needs Go 1.25 or newer (NixOS: nix-shell shell-freellm.nix --run 'bin/bun-engine freellm build')
bin/bun-engine freellm on groq          # per provider; says where your prompts go
bin/bun-engine freellm key groq         # asks for a key of your own, or reads it from a pipe
bin/bun-engine start freellm
bin/bun-engine freellm cluster          # several chats and agents at once, as the model "freellm" of the cluster
bin/bun-engine start pool
```

The web page has the same in its tab **FreeLLM**, only when opened on the PC itself. `bin/bun-engine freellm` shows what is on, `freellm check groq` asks the
provider whether it takes the key, `freellm off groq` and `freellm key groq --remove` take it back. A running proxy starts anew after each change.
With `web install --lan`, other devices get nothing of FreeLLM from the page: not the tab, and no command that names it.

The build fetches Go's modules from `proxy.golang.org` and checks them against the project's `go.sum`. There is no other way built in: where that address
is blocked, `freellm build` fails.

## Several keys of one provider

One key per provider is the normal case. A provider can have up to nine, each with a label of your choice:

```sh
bin/bun-engine freellm key groq --label work     # one more key; without --label it is called "key 1", "key 2", ...
bin/bun-engine freellm check groq --label work   # without --label: every key of it
bin/bun-engine freellm key groq --label work --remove
```

The tab has the same: a label and a key to add, and **Check** and **Remove key** for each saved one. The page and `freellm` show the labels, how many
there are and what the last check said, never a key. The label is not the key and never goes to a provider.

The proxy gets them the way upstream takes several keys (`GROQ_API_KEY`, `GROQ_API_KEY_2`, ...) and tries them in the order in which you saved them:
when one is refused (401, 403) or over its limit (429), it rests and the next one is asked. That is upstream's own way of changing keys, nothing of ours.

**Limits hold per account.** Save only keys that are yours to use: several keys of one account (which share its limit), own keys of several people who
work on this PC, or paid keys. Several free accounts of one person to multiply a limit break the terms of many providers and can get all of them closed.
Nothing here hides that the keys belong together: they go out through one proxy from one address, without a mark of their own. And nothing makes an
account for you.

## Providers

`openrouter`, `groq`, `gemini` (Google AI Studio), `cerebras`, `nvidia-nim`, `huggingface`, `modelscope`, `llm7`, `unorouter`. Only the models that the list
of the pinned version calls free are asked; what is free changes without notice, and a provider may charge. **Their terms (training, storage, country,
commercial and automatic use, age) are not checked by us: read them before you switch one on.** By the proxy's notes, Cerebras wants a payment method since
August 2026 and some of UnoRouter's free models keep what you send. Hugging Face gives a small monthly credit; the token of `hf login` is never used for it.

## With agents and the cluster

- It answers `/v1/chat/completions` only: programs that speak the Messages or Responses API cannot use it.
- `"model": "freellm"` picks a model by itself (`auto`). `freellm:coding` (or `speed`, ...) and `freellm:PROVIDER/MODEL` go on to the proxy.
- It is **never** the model by itself: a request without `model`, `start`, "among", an agent's `usual`, `later`, the voice assistant and `cluster talk` do not
  take it. An agent gets it only with `--model freellm`.
- **4 chats at once** (`freellm cluster --chats 1..8`). Limits count per account: more agents get no more of them, and when all are used up the answer is 429
  or 503.
- **Waiting instead of the error** (off unless set): `freellm cluster --wait 120`, or "When all are full" on the tab. The proxy says 503 with `Retry-After`
  when every free model rests; the cluster then waits that long and asks again, for at most that many seconds per request (up to 600). A streamed request
  gets a comment line meanwhile. A longer `Retry-After` is passed on at once, as before. Not for requests that the cluster answers tool calls for itself
  (your own sources, memory), nor for requests sent to port 8095.
- **What rests after a 429** is shown per provider on the tab and by `bun-engine freellm`, with the time left. It is read from the running proxy's log.
- Only programs on this PC may ask it (with the cluster listening on another address than 127.0.0.1, nobody). With keys (`users add`), only those named:
  `freellm cluster --for NAME`.
- Through [`bun-engine tunnel`](commands.md) (your own SSH login) a program at home counts as one of this PC: it may ask FreeLLM through the cluster and
  open the tab. The proxy's own port 8095 is not carried.
- The cluster's log says `from the internet: PROVIDER MODEL` for each answer. Requests and tokens (where the provider names them) are counted per provider,
  key (its label), model and agent, and shown in the tab. Requests sent to port 8095 directly are not counted.
- **Where the count is rough:** when the cluster itself answers tool calls in between ([your own sources](extras.md#your-own-sources), memory), a chat is
  several requests to providers but is counted as one, with `?` for provider and model and no key.

## What is kept, and where

In `~/.config/bun-engine/freellm` (`$BUN_ENGINE_FREELLM`), readable for you alone: what is switched on, your keys (not encrypted), the proxy's token, the
counts and the configuration made from them. The proxy runs with its own home folder and a clean environment: it does not see your other keys or `.env`
files. It gets the keys that you saved here and no others: `.env` and `.secrets` files in its folders are removed before each start. Keys and the token
are blanked in its log. The log can hold the first 200 characters of a provider's error message, which may repeat a part of what you sent.

Not tried: streaming, tool calls and the harness with real providers, and how many requests fail.
