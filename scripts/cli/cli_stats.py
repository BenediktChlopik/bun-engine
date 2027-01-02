"""bin/bun-engine stats: every figure that the running engines, the pool and the other servers give at their statistics addresses (RustingStrata:
/api/stats, /metrics, /slots, /props; llama.cpp: /metrics, /slots, /props; Strata: /status, /v1/status; the pool: /v1/cluster; the door: /door), and the
numbers that the tool keeps itself. The web page "Statistics" (scripts/page/stats.js) shows what "stats --json" says.

It only reads, sends no key, and shows no text of a chat and no key: a number or a yes/no is shown unless its name says that it is a secret; a text only
if its name is in TEXTS. A new field of an engine shows by itself; a new text field shows with its name, without its text."""

import concurrent.futures
import http.client
import json
import re
import time
import urllib.error
import urllib.request

import embed_models
import ports
from cli_base import alive, boot, LOCAL, address, load, pool_state, say, server_runs, SERVERS
from cli_table import command, opt

WAIT = 1.5  # seconds for one address
ENGINE_PATHS = ("/health", "/api/stats", "/metrics", "/slots", "/props", "/status", "/v1/status")
# servers that pass requests on to an engine: only their own addresses are asked, or an engine would be counted twice
FRONTS = {"pool": ("/health", "/v1/cluster"), "door": ("/health", "/door"), "diet": ("/health",), "share": ("/health",), "thoughts": ("/health",),
          "ahead": ("/health",), "freellm": ("/health",)}
SECRET = re.compile(r"secret|passw|api_?key|authori[sz]|cookie|credential|bearer|^keys?$|^owner$|^person$|^people$|^pc$|^for$|messages|content|^text$|^query$|question|^reply$|^sent$|^answer$", re.I)
# texts that are names or states, never something a person wrote
TEXTS = {"state", "status", "model", "model_alias", "model_path", "file", "backend", "device", "engine", "name", "kind", "finish", "draft_kind", "card",
         "longest", "role", "build_info", "cpu", "cpu_model", "service", "object", "type", "way", "route", "guess", "quantization", "kv", "dtype", "arch", "names",
         "title", "server", "version", "where", "unit"}
# name of a field -> (group, label, unit)
KNOWN = {
    "state": ("Engine", "State", ""), "status": ("Engine", "Status", ""), "model": ("Engine", "Model", ""), "model_alias": ("Engine", "Model name", ""),
    "model_path": ("Engine", "Model file", ""), "backend": ("Engine", "Backend", ""), "device": ("Engine", "Device", ""), "loading": ("Engine", "Model is loading", ""),
    "unloaded": ("Engine", "Model was freed while idle", ""), "uptime_s": ("Engine", "Running for", "s"), "last_error": ("Engine", "Last error", ""),
    "notes": ("Engine", "Notes of the engine", ""), "build_info": ("Engine", "Build", ""), "ctx": ("Engine", "Context window", "tokens"),
    "n_ctx": ("Engine", "Context window", "tokens"), "n_ctx_train": ("Engine", "Context the model was trained with", "tokens"),
    "max_context": ("Engine", "Largest context", "tokens"), "total_slots": ("Engine", "Slots (chats at once)", ""), "slots": ("Engine", "Slots (chats at once)", ""),
    "n_slots": ("Slots", "Slots", ""), "id": ("Slots", "Number", ""), "is_processing": ("Slots", "Working", ""), "n_prompt_tokens": ("Slots", "Prompt", "tokens"),
    "n_prompt_tokens_processed": ("Slots", "Of it read", "tokens"), "n_decoded": ("Slots", "Written so far", "tokens"), "n_cache_tokens": ("Slots", "Kept in the cache", "tokens"),
    "n_ctx_processed": ("Slots", "Window in use", "tokens"),
    "busy": ("Now", "Replies being made", ""), "waiting": ("Now", "Requests waiting", ""), "live_prompt": ("Now", "Prompt being answered", "tokens"),
    "live_prompt_read": ("Now", "Of it read", "tokens"), "live_prefill_tok_s": ("Now", "Reading speed", "tok/s"), "live_tokens": ("Now", "Written so far", "tokens"),
    "tokens_per_s": ("Now", "Writing speed", "tok/s"), "quiet": ("Now", "Since the last request", "s"),
    "requests": ("Requests and tokens", "Requests answered", ""), "prompt_tokens": ("Requests and tokens", "Prompt tokens", "tokens"),
    "cached_tokens": ("Requests and tokens", "Prompt tokens taken from the cache", "tokens"), "completion_tokens": ("Requests and tokens", "Reply tokens", "tokens"),
    "prompt_n": ("Requests and tokens", "New prompt tokens of the last request", "tokens"), "predicted_n": ("Requests and tokens", "Reply tokens of the last request", "tokens"),
    "prompt_per_second": ("Requests and tokens", "Reading speed of the last request", "tok/s"), "predicted_per_second": ("Requests and tokens", "Writing speed of the last request", "tok/s"),
    "ram_cap": ("Memory", "RAM limit of the engine", "B"), "ram_total": ("This PC", "RAM", "B"), "ram_used": ("This PC", "RAM in use", "B"),
    "rss": ("This PC", "RAM of the engine process", "B"), "cpu": ("This PC", "Processor", ""), "cpu_pct": ("This PC", "Processor load", "%"),
    "threads": ("This PC", "Processor threads", ""), "cpu_secs": ("CPU work", "Processor time computing", "s"), "cpu_prefill_secs": ("CPU work", "Of it while reading prompts", "s"),
}
# a list of two numbers of /api/stats -> its two lines
PAIRS = {"vram": (("Memory", "Card memory in use", "B"), ("Memory", "Card memory", "B")),
         "experts": (("Caches", "Experts found on the card", ""), ("Caches", "Experts computed on the processor", "")),
         "drafts": (("Drafting", "Draft tokens proposed", ""), ("Drafting", "Draft tokens accepted", ""))}
# what gets a curve on the page
CHARTS = {"live_prefill_tok_s", "tokens_per_s", "live_tokens", "busy", "waiting", "vram.0", "ram_used", "cpu_pct", "requests", "completion_tokens",
          "llamacpp:predicted_tokens_seconds", "llamacpp:prompt_tokens_seconds", "llamacpp:requests_processing", "llamacpp:kv_cache_usage_ratio"}
GROUPS = {"/slots": "Slots", "/props": "Settings of the server", "/metrics": "Metrics", "/health": "Health", "/v1/cluster": "Pool", "/door": "Front door"}


def unit_of(name):
    for end, unit in (("_ms", "ms"), ("_seconds", "s"), ("_secs", "s"), ("_s", "s"), ("_bytes", "B"), ("_pct", "%"), ("tok_s", "tok/s"), ("_per_second", "/s"),
                      ("_mib", "MiB"), ("_ratio", "0 to 1"), ("tokens", "tokens"), ("_tokens_total", "tokens")):
        if name.endswith(end):
            return unit
    return ""


def words(name):
    return re.sub(r"[_:]+", " ", name).strip().capitalize() or name


def row(path, value, where, unit=None, label=None, group=None):
    name = next((p for p in reversed(path) if not p.isdigit()), "value")
    at = ".".join(path)
    known = KNOWN.get(name) if where in ("/api/stats", "/props", "/status", "/v1/status", "/health", "/slots", "/v1/cluster", "/door") else None
    if not known:
        known = (GROUPS.get(where, "More from the engine"), words(name), unit_of(name))
    around = []
    for p in path[:-1]:
        if p.isdigit() and around and around[-1] == "Slots":
            around[-1] = "Slot %d" % (int(p) + 1)
        elif p not in ("system", "default_generation_settings", "params"):  # these say nothing to the reader
            around.append(words(p) if not p.isdigit() else str(int(p) + 1))
    return {"id": at, "group": group or (GROUPS.get(where) if where in ("/slots", "/v1/cluster", "/door", "/metrics") else None) or known[0],
            "label": label or " · ".join(around + [known[1]]), "value": value, "unit": known[2] if unit is None else unit, "chart": at in CHARTS}


def shown_text(name, value):
    if name == "at" and re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d", value):  # when something was measured
        return value
    if name not in TEXTS:
        return "(text, not shown)"
    if name in ("model_path", "file", "model", "model_alias"):
        value = value.replace("\\", "/").rstrip("/").split("/")[-1] if value.startswith(("/", "\\", ".")) or value.endswith(".gguf") else value
    return value[:120]


def rows(value, where, path=()):
    """the lines of one answer: every leaf, but no secret and no free text"""
    name = next((p for p in reversed(path) if not p.isdigit()), "")
    if name and SECRET.search(name):
        return []
    if name in PAIRS and where == "/api/stats" and isinstance(value, list) and len(value) == 2:
        return [row(list(path) + [str(i)], v, where, unit, label, group) for i, (v, (group, label, unit)) in enumerate(zip(value, PAIRS[name]))
                if isinstance(v, (int, float))]
    if isinstance(value, dict):
        if len(value) > 60 or len(path) > 5:
            return [row(list(path), "%d entries" % len(value), where, "")]
        return [r for k, v in value.items() for r in rows(v, where, path + (str(k)[:60],))]
    if isinstance(value, list):
        if value and len(value) <= 32 and len(path) <= 5 and all(isinstance(v, dict) for v in value):
            return [r for i, v in enumerate(value) for r in rows(v, where, path + (str(i),))]
        if name == "names":
            return [row(list(path), ", ".join(str(v)[:60] for v in value[:20]), where, "")]
        return [row(list(path), "%d %s" % (len(value), "entry" if len(value) == 1 else "entries"), where, "")] if path else []
    if not path or value is None:
        return []
    if isinstance(value, str):
        return [row(list(path), shown_text(name, value), where, "")]
    return [row(list(path), value, where)]


def prometheus(text):
    """the lines of a Prometheus page; of the labels only the model's name stays"""
    helps, out = {}, []
    for line in text.splitlines():
        if line.startswith("# HELP "):
            name, _, about = line[7:].partition(" ")
            helps[name] = about[:120]
            continue
        m = re.match(r"([A-Za-z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)", line)
        if not m or SECRET.search(m[1]):
            continue
        try:
            v = float(m[3])
        except ValueError:
            continue
        if v != v or v in (float("inf"), float("-inf")):
            continue
        model = re.search(r'model="([^"]*)"', m[2] or "")
        label = helps.get(m[1], words(m[1])).rstrip(".")
        label += " (%s)" % shown_text("model", model[1]) if model else ""
        short = re.sub(r"_total$", "", m[1])
        out.append(row([m[1]], int(v) if v == int(v) else v, "/metrics", unit_of(short) or unit_of(m[1]), label))
    return out


def requests_of(stats):
    """the latest requests that RustingStrata keeps, numbers only; the two speeds are computed from them"""
    out = []
    for r in (stats.get("recent") or [])[-40:] if isinstance(stats, dict) else []:
        if not isinstance(r, dict):
            continue
        got = {k: v for k, v in r.items() if isinstance(v, (int, float)) and not SECRET.search(k)}
        new = got.get("prompt_tokens", 0) - got.get("cached_tokens", 0)
        got["read_tok_s"] = round(1000 * new / got["prefill_ms"], 1) if new > 0 and got.get("prefill_ms") else None
        got["write_tok_s"] = round(1000 * got["completion_tokens"] / got["decode_ms"], 1) if got.get("completion_tokens") and got.get("decode_ms") else None
        got["finish"] = str(r.get("finish", ""))[:30]
        out.append(got)
    return out


def ask(url, page):
    """(what happened, the text of the answer): "ok", "needs key", "not switched on", "busy", "gone" (nothing listens) or None (no such address)"""
    try:
        with LOCAL.open(url + page, timeout=WAIT) as r:
            return "ok", r.read(2_000_000).decode(errors="replace")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return "needs key", None
        if e.code == 501 and page == "/metrics":
            return "not switched on", None
        return ("not ready", None) if e.code == 503 else (None, None)
    except (OSError, urllib.error.URLError) as e:
        late = isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)
        return ("busy" if late else "gone"), None
    except http.client.HTTPException:  # something listens, but what it sends is no whole HTTP answer
        return "not ready", None


def source(target):
    """one server: {"id", "title", "state", "addresses": {address: what happened}, "rows", "requests"}"""
    key, title, url, paths = target
    out = {"id": key, "title": title, "state": "no answer", "addresses": {}, "rows": [], "requests": []}
    for page in paths:
        what, text = ask(url, page)
        if what == "gone":
            break
        if what is None:
            continue
        out["state"] = "busy" if what == "busy" and out["state"] != "answers" else "answers"
        out["addresses"][page] = what
        if what != "ok":
            continue
        if page == "/metrics":
            out["rows"] += prometheus(text)
            continue
        try:
            value = json.loads(text)
        except ValueError:
            continue
        if page == "/api/stats":
            out["requests"] = requests_of(value)
            value = {k: v for k, v in value.items() if k != "recent"} if isinstance(value, dict) else value
        if page == "/slots" and isinstance(value, list):
            value = {"slots": value}
        out["rows"] += rows(value, page)
    # the same figure from two addresses (such as the window in /health and /props) stands once
    seen = set()
    out["rows"] = [r for r in out["rows"] if (k := (r["group"], r["label"], str(r["value"]))) not in seen and not seen.add(k)]
    return out


def targets():
    found, taken = [], set()
    for name, server in SERVERS.items():
        s = load(name)
        if name == "web" or not s or not (server_runs(name) or s.get("terminal") and s.get("boot") == boot() and alive(name)):
            continue
        paths = FRONTS.get(name, ENGINE_PATHS if server["path"].startswith("/v1") else ("/health",))
        found.append((name, name, s["url"], paths))
        taken.add(s.get("port"))
    models = (pool_state(load("pool")) or {}).get("models", {}) if server_runs("pool") else {}
    for name, m in models.items():
        if isinstance(m.get("port"), int) and m.get("state") != "ended":
            found.append(("pool:" + name, name + " (model of the pool)", "http://127.0.0.1:%d" % m["port"], ENGINE_PATHS))
            taken.add(m["port"])
    if ports.ENGINE not in taken:
        found.append(("port:%d" % ports.ENGINE, "Engine on port %d (not started here)" % ports.ENGINE, address(ports.ENGINE), ENGINE_PATHS))
    return found


def card_figures(card):
    """one line of nvidia-smi ("123 MiB", "5 %") as numbers; what the driver does not say is left out"""
    out = {"name": card.get("name", "")}
    for key, name in (("used", "memory_used_mib"), ("total", "memory_total_mib"), ("util", "load_pct")):
        number = card.get(key, "").split(" ")[0]
        if number.isdigit():
            out[name] = int(number)
    return out


def records():
    """the numbers that the tool keeps itself, also while no server runs"""
    import cli_pool
    import diet_area
    import pools_judge

    out = []

    def add(key, title, value):
        got = rows(value, "record") if value else []
        for r in got:
            r["group"] = title
        out.append({"id": key, "title": title, "rows": got})

    add("cards", "Graphics cards of this PC", [card_figures(c) for c in cli_pool.gpu_cards()])
    try:
        with open(diet_area.file()) as f:
            last = json.load(f)
        if isinstance(last.get("at"), int):
            last["at"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(last["at"]))
        add("diet", "Context diet: put into the last request", last)
    except (OSError, ValueError, AttributeError):
        add("diet", "Context diet: put into the last request", None)
    try:
        got = pools_judge.sums()
        add("judge", "Claude calls (Confidence)", {k: got[k] for k in ("today", "month")} if got["month"]["calls"] else None)
    except (OSError, ValueError, KeyError, TypeError):
        add("judge", "Claude calls (Confidence)", None)
    add("embedbench", "Embeddings: measurements", {k: v for k, v in embed_models.read("bench.json").items() if isinstance(v, dict)})
    add("embedtune", "Embeddings: tuned", embed_models.read("tune.json"))
    return out


def gathered():
    found = targets()
    with concurrent.futures.ThreadPoolExecutor(max(len(found), 1)) as work:
        got = list(work.map(source, found))
    # the engine's usual port is only a server if something answers there
    return {"sources": [s for s in got if not s["id"].startswith("port:") or s["state"] != "no answer"], "records": records()}


def stats(names, got, extra):
    found = gathered()
    if "json" in got:
        return say(json.dumps(found))
    if not found["sources"]:
        say("no engine or server runs: nothing to ask (bun-engine start qwen)")
    for s in found["sources"] + found["records"]:
        if not s["rows"] and "state" not in s:
            continue
        say("\n%s%s" % (s["title"], ": " + s["state"] if "state" in s else ""))
        for page, what in s.get("addresses", {}).items():
            if what != "ok":
                say("  %s: %s" % (page, what))
        for r in sorted(s["rows"], key=lambda r: r["group"]):
            say("  %-22s %-48s %s %s" % (r["group"], r["label"], r["value"], r["unit"]))


command("stats", "every figure of the engines, the pool and the other servers, from their statistics addresses; no chat text, no key",
        options=[opt("json", label="as JSON")], own=True, reads=True, label="Statistics")(stats)
