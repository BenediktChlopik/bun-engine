"""The cases of "bun-engine featuretest": one function for each feature. Each starts what it needs, uses the feature the way a program would, and looks for
its trace in the answer or in the engine's log. t.works(): the feature itself; t.good(): what the model made of it, which may be wrong without a fault."""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time

from featuretest_tools import PATIENCE, ROOT, Broken, Client, LeftOut, Program, filler, free_port, health, holds, red_picture, secret

QUESTIONS = (("What is the capital of France? One word.", "paris"), ("How much is 17 + 25? Only the number.", "42"), ("Which planet is the third from the sun? One word.", "earth"))
TOOLS = [{"type": "function", "function": {"name": "status", "description": "The state of the build. Call it whenever you are asked for the state.",
                                           "parameters": {"type": "object", "properties": {"part": {"type": "string", "description": "which part"}}, "required": ["part"]}}}]


def sane(t, e, what="simple questions are answered"):
    """does the engine still make sense with these options? Two wrong answers of three are no bad luck"""
    right = [a in e.ask(q, 60).text.lower() for q, a in QUESTIONS]
    return t.works(what, sum(right) >= 2, "%d of %d right" % (sum(right), len(right)))


def grown(chat, a, question, thinking=False):
    return chat + [a.message(thinking), {"role": "user", "content": question}]


# ---- the engine as it starts by itself

def usual(t):
    with t.engine() as e:
        sane(t, e)
        text, pieces = e.stream("Name five colours, separated by commas.", 60)
        t.works("an answer comes in pieces", pieces >= 3 and len(text) > 10, "%d pieces: %s" % (pieces, text))
        t.good("umlauts and signs survive", all(x in e.ask("Repeat exactly: Grüße, 5 €, 日本, 🙂", 40).text for x in ("Grüße", "€", "日本", "🙂")))
        a = e.ask("Count from 1 to 500, one number per line.", 40)
        t.works("max_tokens ends an answer", a.finish == "length" and a.wrote <= 41, (a.finish, a.wrote))
        a = e.ask("Is the build done? Use the tool, for the part \"kernel\".", 200, tools=TOOLS)
        t.good("the model calls a tool", bool(a.calls), a.text)
        if a.calls:
            f = a.calls[0].get("function") or {}
            t.works("a tool call is whole: name, id and JSON", f.get("name") == "status" and a.calls[0].get("id") and isinstance(json.loads(f["arguments"]), dict) and a.finish == "tool_calls", a.calls)
        status, d = e.post("/v1/messages", {"model": e.model, "max_tokens": 300, "messages": [{"role": "user", "content": "Say the word ready."}]})
        t.works("the Messages API answers (Claude Code)", status == 200 and any(c.get("text") or c.get("thinking") for c in d.get("content", [])), str(d)[:300])
        status, d = e.post("/v1/chat/completions", {"model": e.model, "messages": "nonsense"})
        t.works("a wrong request is refused", 400 <= status < 500, (status, d))
        e.stream("Write a story of 3000 words about a lighthouse.", 4000, stop_after=15)
        began = time.monotonic()
        a = e.ask("Say yes.", 10)
        t.works("a program that hangs up frees the engine", time.monotonic() - began < 90, "%.0f s until the next answer" % (time.monotonic() - began))
        t.works("... and it still answers", bool(a.text))


def long_prompt(t):
    with t.engine() as e:
        facts = [secret("long %d" % i) for i in range(3)]
        parts = [filler(8000, i) for i in range(3)]
        text = "\n".join(part + "\nThe code of the %s is %s.\n" % fact for part, fact in zip(parts, facts))
        chat, first = [{"role": "system", "content": "Answer from this list:\n" + text}, {"role": "user", "content": "What is the code of the %s? Only the number." % facts[0][0]}], None
        for i, (thing, number) in enumerate(facts):
            chat[1] = {"role": "user", "content": "What is the code of the %s? Only the number." % thing}
            a = e.ask(chat, 40)
            t.good("found at the %s of a long text" % ("start", "middle", "end")[i], holds(a.text, number), "%s instead of %s" % (a.text, number))
            first = first or a
        t.told("the long prompt", "%d tokens, read in %.0f s" % (first.prompt, first.seconds))
        t.works("the next question about the same text does not read it again", a.new < a.prompt / 5, "%d of %d read anew" % (a.new, a.prompt))


def same_answers(options=(), needs=None):
    """a way to draft: the answers must stay what they are without it"""
    prompts = ("Explain in about 120 words how a bicycle stays upright.",
               "Repeat this code and rename the variable total to amount:\n" + "\n".join("total = total + item_%d" % i for i in range(25)),
               "Write the numbers from 40 to 80 as words, separated by commas.")

    def run(t):
        if needs:
            needs()
        with t.engine("--no-prefill-cpu", *options) as e:
            sane(t, e)
            got = [e.ask(p, 400) for p in prompts]
            speed = [a.timings.get("predicted_per_second") for a in got]
            t.told("tok/s", ", ".join("%.1f" % x for x in speed if x))
        file = t.out + "/reference.json"
        if not options:
            with open(file, "w") as f:
                json.dump([a.text for a in got], f)
            return t.works("three longer answers, kept to compare with", all(len(a.text) > 100 for a in got))
        try:
            with open(file) as f:
                before = json.load(f)
        except (OSError, ValueError):
            return t.told("comparison", "left out, the case \"reference\" has not run")
        for i, (a, b) in enumerate(zip(got, before)):
            n = len(os.path.commonprefix([a.text, b]))
            t.good("answer %d is the one without this option" % (i + 1), a.text == b, "the same for %d of %d characters; rounding can do that, look at both in talk.jsonl" % (n, len(b)))
    return run


def own_drafts(run):
    """--lookup writes down what it gathers and what replies teach it: in the case's folder, not in the user's"""
    def inside(t):
        before = os.environ.get("RUSTING_LOOKUP_DIR")
        os.environ["RUSTING_LOOKUP_DIR"] = t.path("lookup")
        try:
            return run(t)
        finally:
            os.environ.pop("RUSTING_LOOKUP_DIR") if before is None else os.environ.update(RUSTING_LOOKUP_DIR=before)
    return inside


# ---- thinking

def thinking(options, sends_back):
    """does the next message of a chat read the last thinking again?"""
    def run(t):
        with t.engine(*options) as e:
            chat = [{"role": "user", "content": "A farmer has 17 sheep, all but 9 run away. How many are left? Think first."}]
            a = e.ask(chat, 1500, think=True)
            if not t.good("the model thinks", len(a.thinking) > 20, a.text):
                return
            b = e.ask(grown(chat, a, "And if 3 come back?", sends_back), 1500, think=True)
            t.works("the model sees its earlier thinking again", b.prompt > a.prompt + 0.8 * a.wrote, "the chat grew by %d tokens, the last answer had %d" % (b.prompt - a.prompt, a.wrote))
            t.works("the next message reads only what is new", b.new < 60 + 0.25 * a.wrote, "%d tokens read anew, the last answer had %d" % (b.new, a.wrote))
            t.good("the chat goes on sensibly", "12" in b.text, b.text)
    return run


def drop_thinking(t):
    with t.engine("--drop-thinking") as e:
        fact, number = secret("drop")
        chat = [{"role": "user", "content": "The code of the %s is %s. How many prime numbers are there below 40? Think first." % (fact, number)}]
        a = e.ask(chat, 3000, think=True)
        t.told("thinking", "%d tokens of the answer" % a.wrote)
        time.sleep(20 * PATIENCE)
        t.works("the shorter chat is read while nobody asks", "read ahead:" in e.program.said(), "no line \"read ahead:\" in engine.log")
        b = e.ask(grown(chat, a, "What was the code of the %s? Only the number." % fact), 3000, think=True)
        t.works("the earlier thinking has left the chat", b.prompt < a.prompt + 60 + 0.5 * a.wrote, "the chat grew by %d tokens, the last answer had %d" % (b.prompt - a.prompt, a.wrote))
        t.works("the next message reads only what is new", b.new < 60 + 0.25 * a.wrote, "%d tokens read anew" % b.new)
        t.good("what you said before is still known", holds(b.text, number), b.text)


# ---- chats that stay, grow, rest

def shelf(t):
    folder = t.path("shelf")
    shutil.rmtree(folder, ignore_errors=True)
    options = ("--set", "STRATA_SHELF=" + folder, "--set", "STRATA_SHELF_GB=4")
    thing, number = secret("shelf")
    chat = [{"role": "system", "content": "The code of the %s is %s.\n%s" % (thing, number, filler(12000, 7))}, {"role": "user", "content": "Say ready."}]
    try:
        with t.engine(*options) as e:
            a = e.ask(chat, 10)
        t.works("the chat lies on the SSD after a stop", sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(folder) for f in files) > 1e6)
        with t.engine(*options) as e:
            b = e.ask(grown(chat, a, "What is the code of the %s? Only the number." % thing), 40)
            t.works("after a restart it comes from the SSD", "from the SSD" in e.program.said(), "no line \"from the SSD\" in engine.log")
            t.works("... and only what is new is read", b.cached > 0.6 * b.prompt, "%d of %d cached, %.1f s instead of %.1f s" % (b.cached, b.prompt, b.seconds, a.seconds))
            t.good("the chat is the right one", holds(b.text, number), "%s instead of %s" % (b.text, number))
            print("shelf: %d of %d tokens not read again, %.1f s after a restart instead of %.1f s" % (b.cached, b.prompt, b.seconds, a.seconds), flush=True)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def kv_store(t):
    """patch 70 with the store on this PC and in RAM only: the engine's side and the store, not the network and not a second card"""
    port, at = free_port(), free_port()
    cut = t.extra.index("--") if "--" in t.extra else len(t.extra)
    args = ["rusting", "run", "--port", str(port), "--ctx", "32768", "--set", "STRATA_KV_STORE=127.0.0.1:%d" % at, *t.extra[:cut], "--", *t.extra[cut + 1:], "--cache-ram", "256"]
    chats = [[{"role": "system", "content": "The code of the %s is %s.\n%s" % (*secret("kv%d" % i), filler(12000, 20 + i))}, {"role": "user", "content": "Say ready."}] for i in range(3)]
    thing, number = secret("kv0")
    store = subprocess.Popen([sys.executable, os.path.join(ROOT, "scripts", "servers", "kv_store.py"), "--port", str(at), "--gib", "0", "--ram-gib", "4", "--ram-keep-gib", "2"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with t.serve(args, port, "engine") as e:
            first = e.ask(chats[0], 10)
            for chat in chats[1:]:
                e.ask(chat, 10)
            b = e.ask(grown(chats[0], first, "What is the code of the %s? Only the number." % thing), 40)
            t.works("a chat that RAM had to drop comes back and is not read again", b.cached > 0.6 * b.prompt, "%d of %d cached" % (b.cached, b.prompt))
            t.good("the chat is the right one", holds(b.text, number), "%s instead of %s" % (b.text, number))
            print("kv-store: %d of %d tokens not read again, %.1f s instead of %.1f s" % (b.cached, b.prompt, b.seconds, first.seconds), flush=True)
    finally:
        store.terminate()
        store.wait()


def handover(t):
    """does a handed-over prompt give the same tokens as this PC alone? Without the CPU's help, which rounds differently"""
    if not t.pc:
        raise LeftOut("name the other PC: --pc me@laptop")
    chat = [{"role": "user", "content": "%s\nSum up the text above in five sentences." % filler(5000, 31)}]
    with t.engine("--no-prefill-cpu", ctx=65536) as e:
        alone = e.ask(chat, 120).text
    port = free_port()
    with t.serve(["cluster", "--rusting", t.pc, "--port", str(port), "--ctx", "65536", "--hand-over", "--yes"], port, "cluster", limit=2400) as e:
        if "hand-over: off for this start" in e.program.said():
            raise LeftOut("--hand-over was left off: the other PC has too little RAM free")
        over = e.ask(chat, 120).text
    same = next((i for i, (a, b) in enumerate(zip(alone, over)) if a != b), min(len(alone), len(over)))
    t.good("a hand-over writes what this PC writes alone", alone == over, "the same for %d of %d characters" % (same, len(alone)))
    print("handover: %d of %d characters the same as on one PC" % (same, len(alone)), flush=True)


def endless(t):
    window = 8192
    with t.engine("--endless", ctx=window) as e:
        name, (thing, number) = secret("endless system")[1], secret("endless early")
        chat = [{"role": "system", "content": "You are the archivist. Your number is %s." % name}, {"role": "user", "content": "The code of the %s is %s. Say noted." % (thing, number)}]
        a, top, late = e.ask(chat, 20), 0, True
        for i in range(24):
            latest = str(1000 + 37 * i)
            chat = grown(chat, a, "%s\nRemember the ticket %s. Then: how much is %d + %d? Only the number." % (filler(900, 100 + i), latest, i + 11, i + 20))
            a = e.ask(chat, 60)
            top = max(top, a.prompt)
            late = late and str(2 * i + 31) in a.text
            if a.prompt > 2.6 * window:
                break
        t.works("a chat grows to more than twice its window without an error", top > 2 * window, "%d tokens in a window of %d" % (top, window))
        t.works("the engine made room by itself", "endless: chat of" in e.program.said(), "no line \"endless: chat of\" in engine.log")
        t.good("every answer on the way was right", late)
        a = e.ask(grown(chat, a, "Which ticket did I name last? Only the number."), 40)
        t.good("the latest is known", latest in a.text, "%s instead of %s" % (a.text, latest))
        a = e.ask(grown(chat, a, "What is your number as the archivist? Only the number."), 40)
        t.good("the system prompt is known", holds(a.text, name), "%s instead of %s" % (a.text, name))
        a = e.ask(grown(chat, a, "What is the code of the %s? Only the number." % thing), 40)
        t.told("a detail from the very start, which may be lost", "%s (right: %s)" % (a.text.strip()[:60], number))
        sane(t, e, "a new chat is answered as before")


def rest(t):
    folder = t.path("shelf")
    shutil.rmtree(folder, ignore_errors=True)
    thing, number = secret("rest")
    chat = [{"role": "system", "content": "The code of the %s is %s.\n%s" % (thing, number, filler(9000, 9))}, {"role": "user", "content": "Say ready."}]
    try:
        with t.engine("--smooth", "--set", "STRATA_REST=20", "--set", "STRATA_SHELF=" + folder, "--set", "STRATA_SHELF_GB=4") as e:
            a, before = e.ask(chat, 10), e.program.rss()
            end = time.monotonic() + 120 * PATIENCE
            while "rest:" not in e.program.said() and time.monotonic() < end:
                time.sleep(2 * PATIENCE)
            t.works("the chats leave the RAM when nobody asks", "on the SSD only" in e.program.said(), "no line \"rest: ... on the SSD only\" in engine.log")
            t.told("the engine's own RAM", "%d MB before, %d MB after" % (before, e.program.rss()))
            b = e.ask(grown(chat, a, "What is the code of the %s? Only the number." % thing), 40)
            t.works("the first message afterwards reads only what is new", b.cached > 0.6 * b.prompt, "%d of %d cached, %.1f s" % (b.cached, b.prompt, b.seconds))
            t.good("the chat is the right one", holds(b.text, number), b.text)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# ---- loops, several people

def circling(rounds):
    """the chat of an agent that asks the same thing over and over"""
    chat = [{"role": "system", "content": "You repair the build. Use the tool."}, {"role": "user", "content": "Find out when the kernel is done."}]
    for i in range(rounds):
        chat += [{"role": "assistant", "content": None, "tool_calls": [{"id": "call_%d" % i, "type": "function", "function": {"name": "status", "arguments": '{"part": "kernel"}'}}]},
                 {"role": "tool", "tool_call_id": "call_%d" % i, "content": "still building, no end in sight"}]
    return chat


def loop_guard(t):
    again = "Write the line \"round and round we go\" 400 times, each on its own line. Do not stop early."
    with t.engine("--loop-guard", "act,note", "--count-term", "1") as e:
        sane(t, e)
        a = e.ask(circling(5), 300, tools=TOOLS)
        t.works("an agent in circles is noticed", bool(a.timings.get("cycle")), "no \"cycle\" in the answer's timings: %s" % a.timings)
        same = [c for c in a.calls if json.loads(c["function"]["arguments"] or "{}") == {"part": "kernel"}]
        t.good("it does something else than before", not same, a.calls)
        a = e.ask(circling(1), 300, tools=TOOLS)
        t.works("a first call is no circle", not a.timings.get("cycle"), a.timings)
        a = e.ask(again, 6000)
        t.works("an answer that repeats itself is ended", bool(a.timings.get("loop_guard")) and a.wrote < 5000, "%d tokens, %s" % (a.wrote, a.timings.get("loop_guard")))
        a = e.ask(filler(600, 3) + "\nCopy the first 15 entries word for word.", 900)
        t.works("a list that only looks alike is not cut", not a.timings.get("loop_guard"), a.timings.get("loop_guard"))


def several(t):
    people = 3
    with t.engine("--parallel", str(people), ctx=65536) as e:
        wrong, broken = [], []

        def person(n):
            try:
                thing, number = secret("person %d" % n)
                chat = [{"role": "user", "content": "I am visitor %d. The code of my %s is %s. Say noted." % (n, thing, number)}]
                a = e.ask(chat, 20)
                for i in range(5):
                    chat = grown(chat, a, "%s\nWhat is the code of my %s? Only the number." % (filler(300 * (n + 1), 10 * n + i), thing))
                    a = e.ask(chat, 40)
                    if not holds(a.text, number):
                        others = [m for m in range(people) if m != n and holds(a.text, secret("person %d" % m)[1])]
                        wrong.append((n, i, a.text[:80], others))
            except Broken as x:
                broken.append(str(x)[:300])
        crowd = [threading.Thread(target=person, args=(n,)) for n in range(people)]
        [x.start() for x in crowd]
        [x.join() for x in crowd]
        t.works("%d people at once, 5 rounds each, no request fails" % people, not broken, broken)
        t.works("nobody gets the number of somebody else", not [w for w in wrong if w[3]], wrong)
        t.good("everybody gets the own number", not wrong, wrong)
        long = threading.Thread(target=lambda: e.ask(filler(12000, 77) + "\nSay ready.", 10))
        long.start()
        time.sleep(3 * PATIENCE)
        a = e.ask("Say yes.", 10)
        still = long.is_alive()
        long.join()
        t.works("a short message does not wait for the whole long prompt of another", still, "it came after %.0f s, when the long one was through" % a.seconds)
        t.told("the short message behind a long prompt waited", "%.1f s" % a.seconds)


def plain_start(*options, needs=None, ctx=None):
    """an option that changes the answers a little: it starts, makes sense, and holds a long text"""
    def run(t):
        if needs:
            needs()
        with t.engine(*options, **({"ctx": ctx} if ctx else {})) as e:
            sane(t, e)
            thing, number = secret("plain")
            a = e.ask("%s\nThe code of the %s is %s.\n%s\nWhat is the code of the %s? Only the number." % (filler(2500, 4), thing, number, filler(2500, 5), thing), 40)
            t.good("a detail in 5000 tokens is found", holds(a.text, number), "%s instead of %s" % (a.text, number))
            t.told("tok/s", "%.1f" % (e.ask("Write 150 words about rain.", 250).timings.get("predicted_per_second") or 0))
    return run


def vision(t):
    from_disk = [ROOT + "/models/%s/mmproj-Qwen4-35B-A3B-Q8_0.gguf" % x for x in ("vision", "qwen4-ternary")]
    if not any(map(os.path.isfile, from_disk)) and not os.environ.get("RUSTING_VISION"):
        raise LeftOut("no picture model: bin/bun-engine download vision (614 MB)")
    with t.engine() as e:
        a = e.ask([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": red_picture()}}, {"type": "text", "text": "Which colour is this picture? One word."}]}], 40)
        t.works("a picture is read", a.prompt > 30, a.prompt)
        t.good("the model sees that it is red", "red" in a.text.lower(), a.text)
        sane(t, e, "text works as before after a picture")


# ---- the servers in front of the engine

def diet(t):
    model = os.path.isfile(os.environ.get("EMBED_MODEL") or ROOT + "/models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf")
    built = os.access((os.environ.get("Q4_BIN") or ROOT + "/runs/llama.cpp/build/bin") + "/llama-server", os.X_OK)  # "embed" is llama.cpp's server
    embed = (model and built) or bool(os.environ.get("DIET_EMBED"))
    if not embed:
        missing = "the model (bin/bun-engine download embed)" if not model else "llama.cpp (bin/bun-engine llama build)"
        t.told("the embedding model", "cannot run without %s, so passages are only found by their words" % missing)
    budget, port = 6000, free_port()
    with t.engine(ctx=32768) as e:
        with t.program(["diet", "--url", "http://127.0.0.1:%d/v1" % e.port, "--port", str(port), "--budget", str(budget), "--db", t.path("memory.sqlite"), "--embed-port", str(free_port()), "--no-sources"]
                       + ([] if embed else ["--no-embed"]), port, "diet", limit=300):
            d, (thing, number) = Client(t, port), secret("diet")
            d.model = e.model
            chat = [{"role": "system", "content": "You help in an archive."}, {"role": "user", "content": "Please note: the code of the %s is %s." % (thing, number)}, {"role": "assistant", "content": "Noted."}]
            a = d.ask(chat + [{"role": "user", "content": "Say ready."}], 10)
            t.works("a short chat goes through", bool(a.text))
            for i in range(16):
                chat += [{"role": "user", "content": filler(1100, 200 + i)}, {"role": "assistant", "content": "Entered."}]
            chat.append({"role": "user", "content": "What is the code of the %s? Only the number." % thing})
            a = d.ask(chat, 40)
            t.works("a chat of about 18,000 tokens is shortened to the budget", 500 < a.prompt < 1.4 * budget, "%d tokens arrived, the budget is %d" % (a.prompt, budget))
            t.good("the old passage that matters comes along", holds(a.text, number), "%s instead of %s" % (a.text, number))
            b = d.ask(grown(chat, a, "Thank you. Say done."), 20)
            t.works("the next message keeps what the engine has read", b.cached > 0.5 * b.prompt, "%d of %d cached" % (b.cached, b.prompt))
            status, _ = d.post("/api/chats", {})
            t.works("the engine's own pages are not reachable through it", status == 404, status)


def door(t):
    port, at, got = free_port(), free_port(), {}
    env = {"BUN_ENGINE_PRESERVE": t.path("preserve.json"), "LATER_DIR": t.path("later")}
    with t.program(["door", "--port", str(port), "--engine", "http://127.0.0.1:%d" % at, "--wait", "1800"], port, "door", env):
        d = Client(t, port)

        def early():
            try:
                got["answer"] = d.ask("Say yes.", 10).text
            except Broken as x:
                got["error"] = str(x)[:300]
        waits = threading.Thread(target=early)
        waits.start()
        time.sleep(2 * PATIENCE)
        t.works("a request waits while there is no engine", waits.is_alive(), got)
        with t.engine(ctx=65536, port=at) as e:
            waits.join(300)
            t.works("... and is answered as soon as there is one", bool(got.get("answer")), got)
            d.model = e.model
            chat = [{"role": "user", "content": "How much is 6 times 7? Think first."}]
            a = d.ask(chat, 1500, think=True)
            b = d.ask(grown(chat, a, "#preserve off", True), 50)
            t.works("\"#preserve off\" is answered by the door", "preserved thinking" in b.text, b.text)
            c = d.ask(grown(grown(chat, a, "#preserve off", True), b, "And times 2?"), 1500, think=True)
            t.good("the chat goes on afterwards", "84" in c.text, c.text)
            code, out = t.run(["preserve", "--door", "http://127.0.0.1:%d" % port], env)
            t.works("\"preserve\" lists the chat", code == 0 and "off" in out, out)
            code, out = t.run(["later", "Write one sentence about the sea."], env)
            code2, out2 = t.run(["later", "run", "--quiet", "3", "--door", "http://127.0.0.1:%d" % port], env)
            code3, out3 = t.run(["later", "show", "1"], env)
            t.works("a task for later is done once nobody asks", (code, code2, code3) == (0, 0, 0) and len(out3.strip()) > 20, out2 + out3)


def ahead(t):
    port = free_port()
    with t.engine() as e:
        with t.program(["rusting", "ahead", "--port", str(port), "--engine", "http://127.0.0.1:%d" % e.port], port, "ahead"):
            d, chat, calls = Client(t, port), [{"role": "system", "content": "You watch a build. For every question call the tool status with the part \"kernel\" first."}], 0
            d.model = e.model
            for i in range(6):
                chat.append({"role": "user", "content": "Question %d: what is the state now?" % (i + 1)})
                a = d.ask(chat, 300, tools=TOOLS)
                chat.append(a.message(True))
                if a.calls:
                    calls += 1
                    time.sleep(3 * PATIENCE)  # the tool runs; now is the time to read
                    chat += [{"role": "tool", "tool_call_id": c["id"], "content": "The kernel is building. " + filler(400, 5)} for c in a.calls]
                    chat.append(d.ask(chat, 200, tools=TOOLS).message(True))
                    if chat[-1].get("tool_calls"):  # it calls again: answer, so that the chat stays valid
                        chat += [{"role": "tool", "tool_call_id": c["id"], "content": "no change"} for c in chat[-1]["tool_calls"]]
            count = health(port, "/ahead") or {}
            t.told("what it counted", json.dumps(count))
            if not t.good("the model used the tool often enough", calls >= 4, "%d of 6 times" % calls):
                return
            t.works("it guesses what the tool will say", (count.get("guesses") or 0) >= 1, count)
            t.works("... and is right", (count.get("right") or 0) >= 1 and (count.get("right") or 0) >= (count.get("wrong") or 0), count)


# ---- JEPA and mathematics

def mathematics(t):
    code, out = t.run(["math", "status"])
    if "not installed" in out.split("\n")[0]:
        raise LeftOut("no SymPy: bin/bun-engine math setup")
    func = "not installed" not in out
    t.told("Func-JEPA", "is here" if func else "is not here (bin/bun-engine math setup), so SymPy alone is tested")
    for args, want in ((["integrate", "x*cos(3x)"], "proven"), (["solve", "x^2-5x+6=0"], "2"), (["ode", "y''+y=sin(x)", "--at", "y(0)=1, y'(0)=0"], "proven"), (["limit", "sin(x)/x", "--to", "0"], "1"),
                       (["sum", "1/n^2", "--from", "1", "--to", "oo"], "pi"), (["check", "sin(x)^2+cos(x)^2", "1"], "proven"), (["integrate", "exp(-x^2)", "--from", "-oo", "--to", "oo"], "sqrt(pi)")):
        code, out = t.run(["math", *args], limit=300)
        t.works("math " + " ".join(args), code == 0 and want in out, out)
    code, out = t.run(["math", "check", "x^2", "x^3"], limit=300)
    t.works("a wrong formula is not called proven", "not equal" in out and "proven" not in out, out)
    if func:
        with open(t.path("points.csv"), "w") as f:
            f.write("x,y\n" + "\n".join("%g,%g" % (x / 5, 3 * (x / 5) ** 2 + 2) for x in range(1, 40)))
        code, out = t.run(["math", "formula", t.path("points.csv")], limit=900)
        t.works("Func-JEPA proposes a formula for points of 3x^2+2, and it is checked", code == 0 and "result" in out, out)
        t.good("it is the right one", bool(re.search(r"3(\.0+)?\s*\*?\s*x\s*(\^|\*\*)\s*2", out)), out)
    with t.engine(ctx=65536) as e:
        code, out = t.run(["math", "bench", "--url", "http://127.0.0.1:%d/v1" % e.port], limit=3 * 3600)
        t.works("Qwen4 uses the tool in twelve questions, to the end", code == 0, out)
        t.told("math bench", " / ".join(out.strip().split("\n")[-4:]))


def talk(t):
    embed = os.path.isfile(os.environ.get("EMBED_MODEL") or ROOT + "/models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf")
    env, script = {"TALK_DIR": t.path("talks")}, [sys.executable, ROOT + "/scripts/pool/talk.py"]
    with t.engine(ctx=65536) as e:
        url = "http://127.0.0.1:%d/v1" % e.port
        sides = ["--side", "a", url, e.model, "--side", "b", url, e.model]
        code, out = t.run(script + sides + ["--check", "."], env, 3600, raw=True)
        t.works("the engine takes messages as vectors", "vectors : none" not in out, out)
        t.good("Qwen4 understands them", code == 0, "text is used instead")
        for how in ([], ["--text"]):
            code, out = t.run(script + sides + ["--turns", "4", "--words", "60", *how, "Tea or coffee for a small office?"], env, 3600, raw=True)
            t.works("a talk of two, %s, comes to its end" % ("as text" if how else "as the check found best"), code == 0 and len(out) > 300, out[-400:])
        if not embed:
            return t.told("the JEPA that listens", "left out, it needs bin/bun-engine download embed")
        port = free_port()
        with t.program(["embed", "--port", str(port)], port, "embed", limit=300):
            code, out = t.run(script + sides + ["--encoder", "http://127.0.0.1:%d/v1" % port, "embed", "--turns", "6", "--words", "60", "Should a town plant fruit trees in its streets?"], env, 3600, raw=True)
            t.works("a talk with the JEPA that listens comes to its end", code == 0, out[-400:])
            t.works("it says what it hears", "jepa" in out.lower() and "off, " not in out, out[-400:])


def torch_there():
    code = Program([sys.executable, "-c", "import torch, transformers"], os.devnull)
    if code.p.wait(300):
        raise LeftOut("needs Python with torch and transformers")


def step_jepa(t):
    torch_there()
    code, out = t.run(["rusting", "tune", "--jepa"], limit=12 * 3600)
    t.works("StepJEPA against written thinking, to the end", code == 0 and "not complete" not in out, out[-400:])
    t.told("result", " / ".join(out.strip().split("\n")[-3:]))


def arm(t):
    torch_there()
    code, out = t.run([sys.executable, ROOT + "/research_notes/jepa_vla/jepa_vla.py", "all"], limit=6 * 3600, raw=True)
    t.works("the simulated arm learns and is tried, to the end", code == 0, out[-400:])
    t.told("result", " / ".join(out.strip().split("\n")[-3:]))


# ---- two PCs, hours, and our own checks

def cluster(t):
    if not t.pc:
        raise LeftOut("name the other PC: --pc me@laptop")
    port = free_port()
    with t.serve(["cluster", "--rusting", t.pc, "--port", str(port), "--ctx", "65536", "--endless", "--yes"], port, "cluster", limit=2400) as e:
        sane(t, e)
        thing, number = secret("cluster")
        chat = [{"role": "system", "content": "The code of the %s is %s.\n%s" % (thing, number, filler(6000, 11))}, {"role": "user", "content": "Say ready."}]
        a = e.ask(chat, 10)
        a = e.ask(grown(chat, a, "What is the code of the %s? Only the number." % thing), 40)
        t.good("a long prompt over two PCs is understood", holds(a.text, number), a.text)
        t.told("tok/s", "%.1f" % (e.ask("Write 200 words about rain.", 300).timings.get("predicted_per_second") or 0))


def endurance(t):
    r, end, count, errors, wrong, stop = random.Random(1), time.monotonic() + 60 * t.soak, [0], [], [0], threading.Event()
    with t.engine("--parallel", "2", "--endless", "--loop-guard", "act", ctx=16384) as e:
        def person(n):
            chat, a, i = [], None, 0
            while time.monotonic() < end and not stop.is_set():
                i += 1
                try:
                    x, y = r.randint(10, 99), r.randint(10, 99)
                    ask = "%s\nHow much is %d + %d? Only the number." % (filler(r.choice((20, 200, 900, 2500)), 1000 * n + i), x, y)
                    if r.random() < 0.08:
                        e.stream(ask + " Then write a long story.", 2000, stop_after=r.randint(1, 30))
                        continue
                    chat = grown(chat, a, ask) if chat and r.random() < 0.85 else [{"role": "user", "content": ask}]
                    a = e.ask(chat, r.choice((20, 60, 200)))
                    count[0] += 1
                    wrong[0] += str(x + y) not in a.text
                    if a.prompt > 40000:
                        chat = []
                except (Broken, OSError) as x:
                    errors.append(str(x)[:300])
                    chat = []
                    if e.program.p.poll() is not None or len(errors) > 5:
                        stop.set()
        crowd = [threading.Thread(target=person, args=(n,)) for n in range(2)]
        [x.start() for x in crowd]
        [x.join() for x in crowd]
        t.works("two chats for %d minutes, %d answers, no error" % (t.soak, count[0]), not errors and count[0] > 0, errors)
        t.good("the sums were right", wrong[0] <= 0.1 * max(count[0], 1), "%d of %d wrong" % (wrong[0], count[0]))
        ram = [row[3] for row in e.watch.rows]
        if len(ram) >= 12:
            early, late = sorted(ram[len(ram) // 4:len(ram) // 2])[-1], sorted(ram[-len(ram) // 4:])[-1]
            t.works("the engine's RAM does not grow and grow", late < early + 1500, "%d MB in the first half, %d MB at the end" % (early, late))
        sane(t, e, "it still makes sense afterwards")


def own_checks(t):
    """the repository's checks with stand-ins, on this PC"""
    folder = ROOT + "/tests/checks"
    skip = ("featuretest_check.py", "lora_check.py", "iq3_kernel_check.py", "muse_draft_check.py", "e2e_check.py", "mtp_check.py")  # these need more than Python
    for name in sorted(x for x in os.listdir(folder) if x.endswith("_check.py") and x not in skip):
        try:
            code, out = t.run([sys.executable, folder + "/" + name], limit=1500, raw=True)
        except Broken as x:
            code, out = 1, str(x)
        bad = [x for x in out.split("\n") if x.startswith(("FAIL", "[FAIL]", "Traceback"))]
        t.works(name, code == 0, "; ".join(bad[:4]) or out[-300:])


def file_there(path, how):
    def look():
        if not os.path.exists(path):
            raise LeftOut("not here: bin/bun-engine " + how)
    return look


LOOPS = (os.environ.get("RUSTING_LOOPS") or ROOT + "/models/loops") + "/2"


def dflash_there():
    sys.path.insert(0, ROOT + "/scripts")
    __import__("script_folders")  # every folder of scripts/ is on the import path from here on
    import rusting_options
    if not rusting_options.dflash_file():
        raise LeftOut("not here: bin/bun-engine download dflash2")


# name, what it is about, minutes (a guess), what runs, only without --short
def tool_check(t):
    with t.engine("--tool-check") as e:
        a = e.ask("Is the build done? Use the tool, for the part \"kernel\".", 200, tools=TOOLS)
        t.good("the model calls a tool", bool(a.calls), a.text)
        if a.calls:
            f = a.calls[0].get("function") or {}
            t.works("the call names the tool and only its parameters", f.get("name") == "status" and set(json.loads(f["arguments"])) <= {"part"}, a.calls)


CASES = [
    ("checks", "the repository's own checks, with stand-ins", 25, own_checks, True),
    ("usual", "RustingStrata as it starts by itself: answers, tools, Messages API, hanging up", 8, usual, False),
    ("long-prompt", "24,000 tokens, details from its start, middle and end", 8, long_prompt, False),
    ("thinking", "thinking that the program sends back is not read again (patch 34)", 5, thinking((), True), False),
    ("keep-thinking", "--keep-thinking: also when the program leaves it out", 5, thinking(("--keep-thinking",), False), False),
    ("drop-thinking", "--drop-thinking: the shorter chat is read in the pause (patch 44)", 6, drop_thinking, False),
    ("shelf", "--shelf: a chat survives a restart on the SSD (patch 37)", 8, shelf, False),
    ("endless", "--endless: a chat longer than its window (patch 47)", 12, endless, False),
    ("rest", "--smooth: chats leave the RAM while nobody asks (patch 51)", 7, rest, False),
    ("loop-guard", "--loop-guard act,note and --count-term (patch 43)", 8, loop_guard, False),
    ("trim-loops", "--trim-loops on: thinking that went in circles leaves the chat (patch 52)", 5, plain_start("--trim-loops", "on"), True),
    ("chat-modes", "--chat-modes endless: a request may name the mode of its chat (patch 77)", 5, plain_start("--chat-modes", "endless"), True),
    ("tool-check", "--tool-check: tool calls stay with the request's tools (patch 64)", 4, tool_check, False),
    ("kv-store", "chats that RAM drops go to a store and come back (patch 70)", 8, kv_store, False),
    ("handover", "a hand-over writes the same tokens as one PC (needs --pc)", 10, handover, False),
    ("several", "--parallel 3: three people at once, nothing gets mixed up (patches 33, 50)", 10, several, False),
    ("diet", "the context diet: long chats, shortened", 10, diet, False),
    ("door", "the front door, #preserve, and tasks for later", 8, door, False),
    ("ahead", "rusting ahead: tool results are read early", 8, ahead, False),
    ("math", "mathematics: SymPy, Func-JEPA, and Qwen4 with the tool", 45, mathematics, True),
    ("talk", "pool talk: two Qwen4 in vectors, JEPA listens", 25, talk, True),
    ("reference", "answers to compare the next ones with", 6, same_answers(), True),
    ("bridge", "--bridge: longer drafts from the text", 6, same_answers(("--bridge",)), True),
    ("specfit", "--specfit: as many drafts as pay off", 6, same_answers(("--specfit",)), True),
    ("draft-min-p", "--draft-min-p 0.5: drafts while sure (patch 40)", 6, same_answers(("--draft-min-p", "0.5")), True),
    ("draft-skip", "--draft-skip 20-35: drafts without the middle layers (patch 42)", 6, same_answers(("--draft-skip", "20-35")), True),
    ("dflash", "--dflash: drafts by DFlash2 (patch 46)", 6, same_answers(("--dflash",), dflash_there), True),
    ("lookup", "--lookup: drafts also from the text of a folder", 6, own_drafts(same_answers(("--lookup", ROOT + "/docs"))), True),
    ("fast", "--fast", 5, plain_start("--fast"), True),
    ("route-near", "experts on the card preferred, the two strongest stay (patch 42)", 5, plain_start("--set", "STRATA_ROUTE_NEAR=1.5,2"), True),
    ("plain", "--plain: without our switches", 6, plain_start("--plain", ctx=32768), True),
    ("loops", "--loops 2: twice through the middle layers (patch 27)", 7, plain_start("--loops", "2", needs=file_there(LOOPS, "download loops")), True),
    ("vision", "a picture in the chat", 6, vision, True),
    ("cluster", "two PCs as one model, endless (only with --pc)", 25, cluster, True),
    ("endurance", "two chats for a long time: errors, RAM, sense", 65, endurance, False),
    ("step-jepa", "StepJEPA: thinking in vectors, a tiny model on the CPU", 240, step_jepa, True),
    ("arm", "JEPA and a simulated arm, on the CPU", 75, arm, True)]
