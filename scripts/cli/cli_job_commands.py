"""bin/bun-engine: the commands "job ..." (work in the background, cli_jobs.py), "hf LINK" (what a link of Hugging Face holds),
"hf login | check | logout" (the user's token, scripts/tools/hf_login.py), "jepa", "jspace", "telemetry" and "tuneupdate"."""

import getpass
import shlex
import sys
import time

import cli_autoupdate
import cli_idle
import cli_remote
import cli_voice
from cli_base import alive, die, load, one_at_a_time, ON_GPU, ROOT, say, SERVERS
from cli_build import become, need_submodule
from cli_fetch import models
from cli_jobs import job_info, job_name, job_words, JOBS, LANES, last_lines, night_gives_way, nightshift_lossy, nightshift_on, nightshift_runs, run_job, start_job, start_nightshift, steps_of, stop_job, switch_nightshift, switch_nightshift_lossy
from cli_jepa import jepa_overview
from cli_jspace import jspace_convert, jspace_overview, jspace_read
from cli_qwen4 import EXTRAS
from cli_start import keep_updating
from cli_table import arg, command, opt


@command("voice save", "keep settings of the voice assistant (runs/voice/settings.json): every \"voice\" command takes them from then on; without options: show them",
         options=[opt(f["id"], "|".join(c[0] for c in f["choices"]) if f["choices"] else "X", f["label"]) for f in cli_voice.FIELDS], label="Save", own=True)
def voice_save(names, got, extra):
    if got:
        try:
            cli_voice.save(got)
        except ValueError as e:
            die(str(e))
        say("saved   : the voice settings")
    for name, value in cli_voice.settings().items():
        say("%-11s %s" % (name, value or "-"))
    for p in cli_voice.parts(cli_voice.settings()):
        say("%-11s %s: %s" % ("here" if p["ready"] else "missing", p["label"], p["note"]))


@command("job", "what runs in the background: downloads, building, tuning, measuring", web=False)
def job(names, got, extra):
    info = job_info()
    if not info:
        say("no job. Start one: bun-engine job start %s" % " | ".join(JOBS))
    for lane, i in info.items():
        say("%-9s %s" % (lane, job_words(i)))


def downloads(name, build):
    """(title, words, the files that grow, their size) of a download: one of EXTRAS, a link, or a name of "download" """
    if "/" not in name:
        e = EXTRAS.get(name)
        return e["label"] if e else name, ["download", name], e["files"]() if e else [], e["bytes"] if e else 0
    import hugging_face
    repo, _, path, short = hugging_face.parse(name)  # a wrong link ends here, not in the background
    if repo == hugging_face.UNSLOTH:
        need_submodule()  # its files lie in that folder, which has to be there first
    build = build or short or path.rsplit("/", 1)[-1]
    return "%s from %s" % (build or "the model", repo), ["get", name] + (["--file", build] if build and not path.endswith(".gguf") else []), [], 0


@command("job start", "start work in the background: %s. download NAME or LINK [--file BUILD]; setup [LINK --file BUILD]: that model and the engine; words behind \"--\" go to rusting build | tune | check" % " | ".join(JOBS),
         args=[arg("KIND"), arg("NAME", required=False)], options=[opt("file", "BUILD", "which build of the link"), opt("new", label="also in place of an earlier version of the file"), opt("restart", label="stop Qwen4 for it and start it again afterwards")],
         extra="engine", own=True)
def job_start(names, got, extra):
    kind = names[0]
    if kind not in JOBS:
        die("job start what? %s" % ", ".join(JOBS))
    j = JOBS[kind]
    named = kind in ("download", "setup") or j.get("name")
    if len(names) > 1 and not named or "file" in got and kind not in ("download", "setup") or "new" in got and (kind != "download" or "/" not in names[-1]) or extra and not j.get("options") or "restart" in got and j.get("needs") != "card":
        die("%s does not take that" % kind)
    if j.get("needs") in ("card", "server"):
        night_gives_way()  # what you start goes before a run of the night shift
    if j.get("name") and len(names) < 2:
        die("%s wants a text: bun-engine job start %s \"...\"" % (kind, kind))
    if kind == "setup":
        import hugging_face
        need_submodule()
        link, build = (names[1], got.get("file")) if len(names) > 1 else (hugging_face.PINNED, hugging_face.USUAL)
        hugging_face.parse(link)  # a wrong link ends here, not in the background
        todo = models()["qwen"][2]
        steps = ([["get", link] + (["--file", build] if build else [])] if len(names) > 1 or any(s[0] == "download" for s in todo) else []) + [s for s in todo if s[0] != "download"]
        if not steps:
            die("nothing to do: Qwen4 and its engine are here")
        return start_job(kind, j["title"], [{"words": s} for s in steps])
    if kind == "download":
        if len(names) < 2:
            die("job start download what? A link of Hugging Face, or: %s" % ", ".join(k for k, e in EXTRAS.items() if e["job"][0] == "download"))
        title, words, files, size = downloads(names[1], got.get("file"))
        return start_job(kind, j["title"].replace("{0}", title), [{"words": words + (["--new"] if "new" in got else [])}], files, size)
    if kind == "get":  # what "bun-engine get MODEL" does, in the background
        known = models()
        if names[1] not in known:
            die("job start get what? %s" % ", ".join(known))
        return start_job(kind, j["title"].replace("{0}", names[1]), [{"words": s} for s in known[names[1]][2]])
    title = j["title"].replace("{0}", names[-1]) + (" (%s)" % shlex.join(extra) if extra else "")
    with one_at_a_time():  # no "start" between the look at the card and the job being there
        start_job(kind, title, steps_of(kind, names[-1] if j.get("name") else "", extra, "restart" in got))


@command("job stop", "stop a job; what it has done so far stays. A finished one is taken off the list", args=[arg("LANE", hint=" | ".join(LANES))], own=True)
def job_stop(names, got, extra):
    if names[0] not in LANES:
        die("job stop what? %s" % ", ".join(LANES))
    if names[0] == "night" and nightshift_runs():
        switch_nightshift(False)  # or it would start again a minute later
    stop_job(names[0])


@command("nightshift", "tune, then test, while nobody asks: on unless you say off; auto: starts it if it is due (the web page does that); lossy off: keep the answers",
         args=[arg("WHAT", hint="on | off | auto | lossy", required=False), arg("TO", hint="after lossy: on | off", required=False)], own=True)
def nightshift(names, got, extra):
    what, to = (names + ["", ""])[:2]
    if what not in ("", "on", "off", "auto", "lossy") or to not in (("on", "off") if what == "lossy" else ("",)):
        die("nightshift on | off | auto | lossy on | lossy off")
    if what == "auto":
        return start_nightshift()
    if what == "lossy":
        switch_nightshift_lossy(to == "on")
    elif what:
        switch_nightshift(what == "on")
    if what in ("off", "lossy") and nightshift_runs():
        stop_job("night")  # after "lossy" the web page starts it anew within a minute
    say("nightshift: %s%s" % ("on" if nightshift_on() else "off", ", running (bun-engine job)" if nightshift_runs() else ""))
    say("answers   : can differ: its tuning also takes settings that change them (bin/bun-engine nightshift lossy off)" if nightshift_lossy() else
        "answers   : its tuning runs without --lossy (bin/bun-engine nightshift lossy on: faster settings that change answers, too)")


@command("autoupdate", "updates by themselves while this PC is unused: off unless you say on; auto: starts one if it is due; watch: asks for that while a server runs",
         args=[arg("WHAT", hint="on | off | auto | run | watch", required=False)], own=True)
def autoupdate(names, got, extra):
    what = names[0] if names else ""
    if what not in ("", "on", "off", "auto", "run", "watch"):
        die("autoupdate on | off | auto | run | watch")
    if what in ("auto", "run", "watch"):
        return getattr(cli_autoupdate, what)()
    if what:
        cli_autoupdate.switch(what == "on")
        updating = alive(job_name("update")) and (load(job_name("update")) or {}).get("kind") == "autoupdate"
        if what == "off" and updating and not cli_autoupdate.notes().get("restarting"):  # a restart is finished, not killed
            stop_job("update")
    n = cli_autoupdate.info()
    say("autoupdate: %s%s%s" % ("on" if n["on"] else "off", ", " + n["note"] if n["note"] else "",
                              "" if not n["on"] or cli_idle.watched() or alive("web") else " (only while a server or the web page of bun-engine runs)"))


def log_names():
    """whose logs "telemetry" reads: servers and jobs that this tool names, never one that the user named, and none that holds what you or a model
    wrote (harness, talk, later)"""
    return [n for n in SERVERS if n not in ("web", "harness")] + ["job-" + lane for lane in LANES if lane not in ("talk", "later")] + ["night"]


@command("telemetry", "what you may send the project: every switch is off until you say on", web=False)
def telemetry_status(names, got, extra):
    import telemetry
    import telemetry_send
    for kind in telemetry.KINDS:
        say("telemetry %-7s: %s" % (kind, "on" if telemetry.on(kind) else "off"))
    say_sending()
    if telemetry_send.branch():
        say("goes to          : the branch %s of \"origin\"" % telemetry_send.branch())
    say("see it: bin/bun-engine telemetry preview (what is sent next); by hand: telemetry show, telemetry export")


def say_sending():
    import telemetry_send
    sending = telemetry_send.info()
    say("telemetry send   : %s%s" % ("on" if sending["on"] else "off", ", " + sending["note"] if sending["note"] else ""))


@command("telemetry send", "send by itself, as a push to a branch of its own on \"origin\", as soon as there is something new: off unless you say on; now: try at once",
         args=[arg("WHAT", hint="on | off | now | auto", required=False)], own=True)
def telemetry_sending(names, got, extra):
    import telemetry_send
    what = names[0] if names else ""
    if what not in ("", "on", "off", "now", "auto"):
        die("telemetry send on | off | now")
    if what == "auto":
        telemetry_send.send(log_names(), auto=True)
        return
    if what in ("on", "off"):
        telemetry_send.switch(what == "on")
    if what == "on" and cli_idle.running():
        keep_updating()  # the process beside the servers also asks for sending
    if what == "now":
        return say("telemetry send: %s" % telemetry_send.send(log_names()))
    say_sending()


@command("telemetry preview", "the file that is sent next, exactly; sends nothing", label="Show what is sent next", reads=True)
def telemetry_preview(names, got, extra):
    import telemetry_send
    data = telemetry_send.waiting(log_names())
    say(data.decode().rstrip("\n") if data else "nothing: \"telemetry metrics\" and \"telemetry logs\" are both off, or there is nothing yet")


def telemetry_switch(kind, names):
    import telemetry
    what = names[0] if names else ""
    if what not in ("", "on", "off"):
        die("telemetry %s on | off" % kind)
    if what:
        telemetry.switch(kind, what == "on")
    say("telemetry %s: %s" % (kind, "on" if telemetry.on(kind) else "off"))


@command("telemetry metrics", "numbers of this PC and its requests may go into a package: off unless you say on", args=[arg("WHAT", hint="on | off", required=False)], own=True)
def telemetry_metrics(names, got, extra):
    telemetry_switch("metrics", names)


@command("telemetry logs", "known lines of logs, written anew from their numbers, may go into a package: off unless you say on",
         args=[arg("WHAT", hint="on | off", required=False)], own=True)
def telemetry_logs(names, got, extra):
    telemetry_switch("logs", names)


@command("telemetry show", "all that a package would hold, with the switches as they are", label="Show what a package would hold", reads=True)
def telemetry_show(names, got, extra):
    import telemetry
    say(telemetry.shown(log_names()) or "nothing: both switches are off (bin/bun-engine telemetry metrics on, telemetry logs on), or there is nothing yet")


@command("telemetry export", "write the package to runs/cli/telemetry/; you send it yourself, if you want", label="Write a telemetry package", reads=True)
def telemetry_export(names, got, extra):
    import telemetry
    path = telemetry.export(log_names())
    if not path:
        die("both switches are off, so nothing is collected: telemetry metrics on, telemetry logs on")
    say("written : %s\nNot sent by this command. Look first: bin/bun-engine telemetry show" % path)


def card_taken():
    """why "tuneupdate" may not have the card now; "": it may"""
    running = next((n for n in ON_GPU if alive(n)), None)
    if running:
        return "%s runs" % running
    import share
    other = share.game([]) or cli_idle.engine_process(None, set())  # also an engine that was started in a terminal, between two tries
    return "%s runs" % other if other else ""


def tuneupdate_auto():
    """asked every minute by the web page's server: at most once a day, and only while nothing here is in use and no model holds the card"""
    import tune_values
    noted = tune_values.notes()
    if noted.get("on") is not True or time.time() - noted.get("checked", 0) < 86400 or alive(job_name("update")):
        return
    why = cli_idle.busy() or card_taken()
    if why:
        return tune_values.keep(note="waits: " + why)
    tune_values.keep(checked=time.time())
    with one_at_a_time():
        start_job("tuneupdate", JOBS["tuneupdate"]["title"], [{"words": ["tuneupdate", "run"]}])


@command("tuneupdate", "recommended tuning values from this repository, tried here before they count: off unless you say on; now: try them; back: as before",
         args=[arg("WHAT", hint="on | off | show | now | back", required=False)], own=True)
def tune_update(names, got, extra):
    import tune_values
    what = names[0] if names else ""
    if what not in ("", "on", "off", "show", "now", "back", "auto", "run"):
        die("tuneupdate on | off | show | now | back")
    if what in ("on", "off"):
        tune_values.keep(on=what == "on", checked=0)
    if what == "auto":
        return tuneupdate_auto()
    if what in ("", "on", "off"):
        noted = tune_values.info()
        return say("tuneupdate: %s%s" % ("on" if noted["on"] else "off", ", " + noted["note"] if noted["note"] else ""))
    import tuneupdate
    if what == "show":
        return tuneupdate.show()
    why = cli_idle.busy() or card_taken()
    if why:
        tune_values.keep(note="waits: " + why)
        return say("tuneupdate: not now, %s" % why)
    if what == "back":
        return tuneupdate.back()
    tuneupdate.run(forced=what == "now", held=card_taken)


@command("releases", "take RustingStrata from this repository's GitHub releases instead of compiling it: off unless you say on",
         args=[arg("WHAT", hint="on | off", required=False)], own=True)
def from_releases(names, got, extra):
    import releases
    what = names[0] if names else ""
    if what not in ("", "on", "off"):
        die("releases on | off")
    if what:
        releases.switch(what == "on")
    say("releases: %s" % ("on: \"update\" and \"rusting build\" take a release made of this source, if one is there; it needs \"gh\" with a login"
                          if releases.on() else "off: RustingStrata is compiled, or comes from another PC of yours"))


@command("job run", "a job's own process; \"job start\" starts it", args=[arg("LANE")], web=False)
def job_run(names, got, extra):
    if names[0] not in LANES or alive(job_name(names[0])):
        die("this job runs already, or there is no such lane")
    run_job(names[0])


def token_from_terminal():
    """typed or pasted without being shown, or piped in; never a word of the command line"""
    if not sys.stdin.isatty():
        return sys.stdin.readline()
    say("A token with read access: https://huggingface.co/settings/tokens. What you paste is not shown.")
    try:
        return getpass.getpass("token: ")
    except (EOFError, KeyboardInterrupt):
        die("nothing was saved")


@command("hf login", "save your own token of Hugging Face, for models that want their terms accepted; it is asked for, or read from a pipe",
         extra="all", web=False)
def hf_sign_in(names, got, extra):
    if extra:  # whatever it is, it is not repeated here
        die("the token does not go on the command line, where the shell's history and the process list show it: run \"bun-engine hf login\" and paste it when asked. "
            "If that was your token, revoke it at https://huggingface.co/settings/tokens and make a new one")
    import hf_login
    saved, message, name = hf_login.sign_in(token_from_terminal())
    if not saved:
        die(message)
    say(message + (" (account %s)" % name if name else ""))


@command("hf check", "is a token saved, does Hugging Face accept it; with OWNER/MODEL: can that model's files be fetched", args=[arg("MODEL", required=False, hint="OWNER/MODEL")], web=False)
def hf_check(names, got, extra):
    import hf_login
    import hugging_face
    ok, message, name = hf_login.status(hugging_face.parse(names[0])[0] if names else "")
    say(message + (" (account %s)" % name if name else ""))
    if ok is False and (names or hf_login.token()):
        raise SystemExit(1)


@command("hf logout", "remove the saved token from this PC", web=False)
def hf_sign_out(names, got, extra):
    import hf_login
    done, message = hf_login.remove()
    if not done:
        die(message)
    say(message)


@command("hf", "what a link of Hugging Face holds: its GGUF files, their size, what is here already", args=[arg("LINK")],
         options=[opt("json", label="as JSON")], reads=True, own=True)
def hf(names, got, extra):
    import hugging_face
    hugging_face.show(names[0], "json" in got)


@command("job log", "what a job has said so far", args=[arg("LANE")], reads=True, own=True)
def job_log(names, got, extra):
    if names[0] not in LANES:
        die("job log what? %s" % ", ".join(LANES))
    say("\n".join(last_lines(job_name(names[0]), 200000)) or "nothing yet")


@command("jepa", "everything about JEPA here: what uses it, what is there on this PC, numbers, plans", options=[opt("json", label="as JSON, with the chapters of the documents")],
         reads=True, web=False)
def jepa(names, got, extra):
    jepa_overview("json" in got)


@command("jepa bench", "does \"jepa\" find the right sources more often? Made-up sources and chats of the repository, without and with it, asked of a server that runs (benchmarks/jepa_sources.py)",
         options=[opt("url", "URL", "where the server listens"), opt("embed-port", "N", "where the embedding server listens, or is started")], web=False)
def jepa_bench(names, got, extra):
    become([sys.executable, ROOT + "/benchmarks/jepa_sources.py"] + [w for name, value in got.items() for w in ("--" + name, value)])


@command("claude-remote on", "Claude Code's own Remote Control: reach a session on this PC from claude.ai/code or the Claude app. Off unless started, never at boot",
         args=[arg("FOLDER", required=False, hint="the folder of bun-engine")], own=True)
def claude_remote_on(names, got, extra):
    cli_remote.start(names[0] if names else None)


@command("claude-remote off", "stop Remote Control", own=True)
def claude_remote_off(names, got, extra):
    cli_remote.stop()


@command("claude-remote status", "is Remote Control on, in which folder, what a connected device may do", options=[opt("json", label="as JSON")], reads=True, own=True)
def claude_remote_status(names, got, extra):
    cli_remote.status("json" in got)


@command("claude-remote run", "the process beside \"claude remote-control\" (claude-remote on starts it)", args=[arg("FOLDER")], web=False)
def claude_remote_run(names, got, extra):
    cli_remote.supervise(names[0])


@command("jspace", "J-Space (the J-Lens): what was built, what is there on this PC, what is missing", options=[opt("json", label="as JSON")], reads=True, web=False)
def jspace(names, got, extra):
    jspace_overview("json" in got)


@command("jspace convert", "a J-Lens of torch (.pt) as our flat file in runs/jlens", args=[arg("LENS.pt")], web=False)
def jspace_converted(names, got, extra):
    jspace_convert(names[0])


@command("jspace read", "ask the running Qwen4 (started with --jlens) and print what the lens read", args=[arg("TEXT")],
         options=[opt("layers", "N,N", "the layers to read"), opt("port", "N", "where the server listens")], web=False)
def jspace_reading(names, got, extra):
    jspace_read(names[0], got.get("layers"), got.get("port"))
