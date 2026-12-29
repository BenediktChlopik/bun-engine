# What the server log of issue #48 shows about `preserve_thinking=False`

Source: `tower/run.log`, branch `logs/rawdata-20261229` of this repository (gredo11dev's GTX 1660 with 31 GiB of RAM, Strata, window 256K; his measurement, not ours). Counted by script on 29 December 2026.

- Line 1363 of 5,824: after a restart the server says `other apps use the Chat settings: preserve_thinking=False`. Before that line the setting was not reported.
- Every one of the reads that went back to the first 16,896 tokens comes after that line, none before it. There are 11 of them in requests that finished or were cut while reading.
- Each took 115 to 644 seconds (some were cut off by the program). The prompt was mostly 600 to 7,800 tokens shorter than the request before it plus its reply: something was taken out of the chat.
- Not proven: the log does not say whether each of these requests began with a new user message, nor what was taken out. The setting fits all of it; a program that shortens its own chat would look the same. Before the switch the log mostly holds a test prompt that was sent again and again, not a chat of an agent, so it is no clean comparison.
- What the setting does (Strata, `terminal/serve/chat_template.jinja`): the thinking of a reply is printed only behind the last user message. So a new user message removes the thinking of the whole turn before it at once.

## What RustingStrata 1.9.1 does (read in the source, patches 01 to 41 applied)

- `--preserve-thinking` is on by default; a request can turn it off. With it on nothing has to be read again, unless the program itself leaves the thinking out.
- With one chat at a time the engine keeps the state after the reply and the one before it. Our patch 31 adds the starts of the last two requests. In a loop of tool calls the state at the user's message is therefore gone after about three calls.
