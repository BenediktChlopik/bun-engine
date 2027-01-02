"""FreeLLM (#144): free tiers of providers on the internet as one more server, through kaiser-data/free-llm-proxy-router (third_party/freellm-proxy, MIT, with
patches/freellm-proxy/). What is asked there LEAVES THIS PC: prompts, code, file contents and tool results go to the provider that answers. So everything is off:
a provider is used only after the user has switched it on and saved a key of their own for it.

Here: the providers, what is switched on, the keys, the build, the run of the proxy and the counts. The commands are in scripts/cli/cli_freellm.py, what the
cluster does with it is in scripts/pool/pools_plan.py and pools_server.py, the web page's tab in scripts/page/freellm.js.

Switched on and keys are kept outside the repository, readable for their owner only (~/.config/bun-engine/freellm, or $BUN_ENGINE_FREELLM). The proxy gets
a clean environment, its own home folder and a configuration made from what is switched on, so that no key, .env file or configuration of yours reaches it
otherwise.

A provider can have several keys, each with a label (MOST of them): the proxy gets them as upstream takes them (NAME, NAME_2, ...) and goes on to the next one
when one is refused or over its limit. Limits hold per account: the keys are to be ones the user is entitled to. Nothing here hides that they belong
together (one proxy, one address, no mark per key), and nothing makes an account."""
import http.client
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import engines

NAME = "freellm-proxy"
BUILD = engines.ROOT + "/runs/freellm"  # the copy that is compiled, and the program
SOURCE = BUILD + "/src"
PROGRAM = BUILD + "/free-llm-proxy"
GO_LEAST = (1, 25)  # what its go.mod asks for
KEPT_DAYS = 31
MOST = 9  # keys of one provider: what upstream takes (NAME and NAME_2 ... NAME_9, pkg/config/provider.go)
A_KEY = r"[!-~]{8,500}"
A_LABEL = r"[\w.@+][\w .@+-]{0,23}"  # short, so that a key pasted in its place does not fit

TERMS_READ = "2027-01-01"  # when "cost", "says" and "terms" below were read at the providers: short, not complete, not legal advice, and it changes
# The providers of upstream's config.example.yaml whose free models are in its list of models (configs/catalog.json) at the pinned release. Hetzner and
# Api.Airforce have none there, Mistral is not free any more: left out. "public": the list of models answers without a key, so it does not check one.
PROVIDERS = {
    "openrouter": {"title": "OpenRouter", "url": "https://openrouter.ai/api/v1", "env": "OPENROUTER_API_KEY", "timeout": "30s",
                   "keys": "https://openrouter.ai/settings/keys", "public": True, "note": "passes requests on to further companies, each with rules of its own",
                   "cost": "free models: 50 requests a day, 1000 a day once 10 credits were bought",
                   "says": "18 or older; whether a model keeps or trains on what you send is in that model's terms; no further accounts to get round a limit",
                   "terms": ("https://openrouter.ai/terms", "https://openrouter.ai/docs/faq")},
    "groq": {"title": "Groq", "url": "https://api.groq.com/openai/v1", "env": "GROQ_API_KEY", "timeout": "15s", "keys": "https://console.groq.com/keys", "note": "",
             "cost": "free within limits, counted for your whole organisation (the free plan's own figures: on your account's limits page)",
             "says": "18 or older, not for consumers; does not train on what you send; keeps nothing by default, logs for faults and abuse up to 30 days, in the USA",
             "terms": ("https://console.groq.com/docs/legal/services-agreement", "https://console.groq.com/docs/your-data", "https://console.groq.com/docs/rate-limits")},
    "gemini": {"title": "Google AI Studio", "url": "https://generativelanguage.googleapis.com/v1beta/openai", "env": "GEMINI_API_KEY", "timeout": "30s",
               "keys": "https://aistudio.google.com/app/apikey", "note": "",
               "cost": "a free quota (the \"unpaid service\"), more is paid",
               "says": "18 or older, for developers, not consumers; free use: Google uses what you send to improve its products and people may read it, but in the "
                       "EEA, Switzerland and the UK the terms of paid use apply to it; programs that you offer to users there need the paid service",
               "terms": ("https://ai.google.dev/gemini-api/terms",)},
    "cerebras": {"title": "Cerebras", "url": "https://api.cerebras.ai/v1", "env": "CEREBRAS_API_KEY", "timeout": "15s", "keys": "https://cloud.cerebras.ai",
                 "note": "", "cost": "not free for long: 5 $ of trial credit once a payment method is added, gone after 30 days",
                 "says": "13 or older; does not train on what you send; no reselling of keys, no use for benchmarks",
                 "terms": ("https://www.cerebras.ai/terms-of-service", "https://inference-docs.cerebras.ai/console/account-billing")},
    "nvidia-nim": {"title": "NVIDIA NIM", "url": "https://integrate.api.nvidia.com/v1", "env": "NVIDIA_API_KEY", "timeout": "30s",
                   "keys": "https://build.nvidia.com/settings/api-key", "public": True, "note": "",
                   "cost": "a free trial, limited in time or in the number of requests",
                   "says": "testing and evaluation only, not for real use; no confidential or personal data; NVIDIA may use what you send and get to improve its "
                           "products, AI models too",
                   "terms": ("https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf",)},
    "huggingface": {"title": "Hugging Face", "url": "https://router.huggingface.co/v1", "env": "HF_API_KEY", "timeout": "120s",
                    "keys": "https://huggingface.co/settings/tokens", "public": True,
                    "note": "passes requests on to further companies. The token of \"hf login\" is not used",
                    "cost": "paid: free accounts have no credit included (a PRO account: 2 $ a month)",
                    "says": "Hugging Face stores no request or answer, its logs (without them) up to 30 days; the company that answers has rules of its own",
                    "terms": ("https://huggingface.co/docs/inference-providers/en/security", "https://huggingface.co/docs/inference-providers/pricing.md")},
    "modelscope": {"title": "ModelScope", "url": "https://api-inference.modelscope.cn/v1", "env": "MODELSCOPE_API_KEY", "timeout": "30s",
                   "keys": "https://modelscope.cn", "note": "its address is in China (.cn)",
                   "cost": "free; 2000 requests a day by another program's guide, not confirmed at ModelScope",
                   "says": "its terms were not read (its pages gave no text); it calls the service a non-commercial one",
                   "terms": ("https://www.modelscope.cn/docs/model-service/API-Inference/limits",)},
    "llm7": {"title": "LLM7", "url": "https://api.llm7.io/v1", "env": "LLM7_API_KEY", "timeout": "30s", "keys": "https://dash.llm7.io", "note": "",
             "cost": "not found", "says": "its project has a terms file that was not read yet: what happens to what you send is not known",
             "terms": ("https://github.com/chigwell/llm7.io/blob/main/TERMS.md",)},
    "unorouter": {"title": "UnoRouter", "url": "https://api.unorouter.com/v1", "env": "UNOROUTER_API_KEY", "timeout": "60s", "keys": "https://unorouter.com",
                  "note": "", "cost": "has free models",
                  "says": "13 or older (under 18 with a parent's consent); UnoRouter does not train on what you send, the companies behind a model may, free or "
                          "paid, and it cannot delete it there; it may ask your consent for each of them first",
                  "terms": ("https://unorouter.com/en/terms", "https://unorouter.com/en/blog/consent-for-free-models")},
}
PASSED_ON = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy", "SSL_CERT_FILE",
             "SSL_CERT_DIR", "BUN_ENGINE_SERVER")  # of the shell, and nothing else: no key, no HOME. The last one lets "stop" find the proxy
LOCK = threading.Lock()


class Wrong(Exception):
    """what cannot be done, in words for the user"""


# ---- what is kept: switched on, keys, the proxy's token, the counts

def home():
    return os.environ.get("BUN_ENGINE_FREELLM") or os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "bun-engine", "freellm")


def private(folder):
    """a folder for its owner only"""
    os.makedirs(folder, mode=0o700, exist_ok=True)
    os.chmod(folder, 0o700)
    return folder


def write(file, text):
    """readable for its owner only, and whole at any moment"""
    private(os.path.dirname(file))
    new = "%s.%s" % (file, secrets.token_hex(4))
    fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(text)
    os.replace(new, file)


def kept(file, otherwise):
    try:
        with open(home() + "/" + file) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else otherwise
    except (OSError, ValueError):
        return otherwise


def known(name):
    if name not in PROVIDERS:  # the word is not repeated: it may be a key in the wrong place
        raise Wrong("no such provider; there are: " + ", ".join(PROVIDERS))
    return PROVIDERS[name]


def consented():
    """{provider that the user has switched on: the day}"""
    on = kept("settings.json", {}).get("on")
    return {n: on[n] for n in PROVIDERS if isinstance(on, dict) and n in on}


def switch(name, on):
    known(name)
    got = consented()
    if on:
        got.setdefault(name, time.strftime("%Y-%m-%d"))
    else:
        got.pop(name, None)
    write(home() + "/settings.json", json.dumps({"on": got}, indent=1) + "\n")


def keys(name):
    """[{"label", "key", "checked": [good, when, what was said] or None}] of a provider, in the order in which the proxy tries them"""
    try:
        with open("%s/keys/%s.json" % (home(), name)) as f:
            got = json.load(f)["keys"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    out = []
    for k in got if isinstance(got, list) else []:
        if (isinstance(k, dict) and isinstance(k.get("label"), str) and isinstance(k.get("key"), str) and re.fullmatch(A_KEY, k["key"])
                and re.fullmatch(A_LABEL, k["label"]) and k["label"] not in [o["label"] for o in out]):
            checked = k.get("checked")
            out.append({"label": k["label"], "key": k["key"], "checked": checked if isinstance(checked, list) and len(checked) == 3 else None})
    return out[:MOST]


def key(name):
    """the first key of a provider, or \"\""""
    return (keys(name) or [{"key": ""}])[0]["key"]


def labels(name):
    return [k["label"] for k in keys(name)]


def keep_keys(name, got):
    file = "%s/keys/%s.json" % (home(), name)
    if got:
        private(home())
        return write(file, json.dumps({"keys": got}, indent=1) + "\n")
    try:
        os.remove(file)
    except FileNotFoundError:
        pass


def a_label(label):
    label = " ".join(label.split())
    if not re.fullmatch(A_LABEL, label):  # not repeated: it may be a key in the wrong place
        raise Wrong("a label is a short name of your choice for the key, such as \"work\": up to 24 letters, digits, spaces and . @ + -, never the key itself")
    return label


def save_key(name, text, label=""):
    """one more key of a provider, or a new one under a label that is there already; -> its label"""
    known(name)
    text, got = text.strip(), keys(name)
    if not re.fullmatch(A_KEY, text):
        raise Wrong("that is no key: one word of 8 to 500 letters, digits and signs, without spaces. Nothing was saved")
    label = a_label(label) if label.strip() else next("key %d" % n for n in range(1, MOST + 2) if "key %d" % n not in [k["label"] for k in got])
    if text in label:
        raise Wrong("the label must not be the key. Nothing was saved")
    same = [k["label"] for k in got if k["key"] == text and k["label"] != label]
    if same:
        raise Wrong("this key is saved already, as \"%s\". Nothing was saved" % same[0])
    new = {"label": label, "key": text, "checked": None}
    if label in [k["label"] for k in got]:
        got = [new if k["label"] == label else k for k in got]
    elif len(got) >= MOST:
        raise Wrong("%s has %d keys already, and the proxy takes no more: remove one first. Nothing was saved" % (PROVIDERS[name]["title"], MOST))
    else:
        got.append(new)
    keep_keys(name, got)
    return label


def one_of(name, label):
    """the label that is meant: the one named, or the only one"""
    got = labels(name)
    if label.strip():
        label = " ".join(label.split())
        if label not in got:
            raise Wrong("%s has no key with this label; there are: %s" % (PROVIDERS[name]["title"], ", ".join('"%s"' % x for x in got) or "none"))
        return label
    if len(got) > 1:
        raise Wrong("%s has %d keys: say which one with --label (%s)" % (PROVIDERS[name]["title"], len(got), ", ".join('"%s"' % x for x in got)))
    return got[0] if got else ""


def remove_key(name, label=""):
    """-> the label of the key that went, or \"\" if there was none"""
    known(name)
    label = one_of(name, label)
    keep_keys(name, [k for k in keys(name) if k["label"] != label])
    return label


def token():
    """what the proxy asks of those who use it: made once, kept beside the keys"""
    file = home() + "/token"
    try:
        with open(file) as f:
            text = f.read().strip()
        if len(text) >= 32:
            return text
    except OSError:
        pass
    text = secrets.token_hex(24)
    private(home())
    write(file, text + "\n")
    return text


def ready():
    """the providers that requests can go to: switched on, and with a key"""
    return [n for n in consented() if keys(n)]


# ---- the program

def mark():
    """which program the recorded commit and the patches make"""
    return engines.pin(NAME) + " " + engines.digest(NAME)


def built():
    """"ok", "old" (other patches or another commit) or "missing" """
    if not os.access(PROGRAM, os.X_OK):
        return "missing"
    try:
        with open(BUILD + "/built") as f:
            return "ok" if f.read() == mark() else "old"
    except OSError:
        return "old"


def go_program():
    go = os.environ.get("GO") or shutil.which("go")
    try:
        said = subprocess.run([go, "env", "GOVERSION"], capture_output=True, text=True, env=dict(os.environ, GOTOOLCHAIN="local")).stdout if go else ""
    except OSError:  # $GO names what is not there, or no program
        said = ""
    found = re.match(r"go(\d+)\.(\d+)", said)
    if not found or (int(found[1]), int(found[2])) < GO_LEAST:
        raise Wrong("the proxy is written in Go: it needs Go %d.%d or newer from your system or https://go.dev/dl (NixOS: nix-shell shell-freellm.nix "
                    "--run 'bin/bun-engine freellm build')" % GO_LEAST)
    return go


def build_environment():
    """Go's own, with every module checked against go.sum and the public checksum database, and no other toolchain fetched"""
    env = {k: v for k, v in os.environ.items() if k not in ("GOFLAGS", "GONOSUMDB", "GONOSUMCHECK", "GOPRIVATE", "GONOPROXY", "GOINSECURE")}
    return dict(env, GOENV="off", GOWORK="off", GOTOOLCHAIN="local", CGO_ENABLED="0", GOPROXY="https://proxy.golang.org", GOSUMDB="sum.golang.org")


def build(say=print):
    go = go_program()
    engines.ready(NAME)
    engines.checkout(NAME, SOURCE)
    if built() == "ok":
        return say("built   : as before (%s)" % engines.pin(NAME)[:10])
    say("building: free-llm-proxy %s with %d patches; Go fetches its modules from proxy.golang.org and checks them against go.sum"
        % (engines.pin(NAME)[:10], len(engines.patches(NAME))))
    new = PROGRAM + ".new"
    r = subprocess.run([go, "build", "-mod=readonly", "-trimpath", "-o", new, "./cmd/free-llm-proxy"], cwd=SOURCE, env=build_environment())
    if r.returncode:
        raise Wrong("go build failed (exit code %d)" % r.returncode)
    os.replace(new, PROGRAM)
    with open(BUILD + "/built", "w") as f:
        f.write(mark())
    say("built   : %s" % os.path.relpath(PROGRAM, engines.ROOT))


# ---- the run

def configuration(names, port):
    """what the proxy reads: only the providers that are switched on and have a key. JSON, which is YAML too"""
    providers = [{"id": n, "name": PROVIDERS[n]["title"], "base_url": PROVIDERS[n]["url"], "enabled": True, "timeout": PROVIDERS[n]["timeout"],
                  "api_key_env": PROVIDERS[n]["env"]} for n in names]
    return {"proxy": {"host": "127.0.0.1", "port": port, "cache_ttl": 0, "log_level": "warn", "strategy": "adaptive", "error_log": ""},
            "providers": providers, "fallback": {"max_attempts": 5, "request_timeout": "90s", "first_token_timeout": "20s"},
            "catalog": {"path": home() + "/run/catalog.json", "max_age_hours": 100000, "git_sync": {"enabled": False}}}


def prepare(names, port):
    """the folder that the proxy runs in, anew from what is switched on; -> the configuration's path"""
    run = private(home() + "/run")
    private(run + "/home/.config")
    private(run + "/empty")
    for folder in ("", "/empty", "/home/.config/free-llm-proxy-router", "/home/.free-llm-proxy-router"):  # where upstream reads further keys from files:
        for file in (".env", ".secrets"):  # its keys are those saved here, and no others
            if os.path.lexists(run + folder + "/" + file):
                os.remove(run + folder + "/" + file)
    write(run + "/slots.json", json.dumps({n: labels(n) for n in names}))  # which label the proxy's "key slot N" is, for the counts
    with open(SOURCE + "/configs/catalog.json") as f:
        catalog = json.load(f)
    catalog["entries"] = [e for e in catalog["entries"] if e.get("provider_id") in names and e.get("is_free") is True]
    write(run + "/catalog.json", json.dumps(catalog))
    for file in ("families.yaml", "capabilities.yaml"):
        shutil.copyfile(SOURCE + "/configs/" + file, run + "/" + file)
    write(run + "/config.json", json.dumps(configuration(names, port), indent=1))
    return run + "/config.json"


def environment(names):
    run = home() + "/run"
    env = {k: os.environ[k] for k in PASSED_ON if k in os.environ}
    env.update(HOME=run + "/home", XDG_CONFIG_HOME=run + "/home/.config", PROXY_AUTH_TOKEN=token())
    for n in names:  # as upstream takes several keys: NAME, NAME_2, ... NAME_9, tried in this order
        env.update({PROVIDERS[n]["env"] + ("_%d" % (i + 1) if i else ""): k["key"] for i, k in enumerate(keys(n))})
    return env


def serve(port):
    """runs the proxy until it ends or this process is told to; every key and the token are blanked in what it prints"""
    names = ready()
    if not names:
        raise Wrong("no provider is switched on that has a key: nothing is started. See: bin/bun-engine freellm")
    if built() != "ok":
        raise Wrong("the proxy is not built (or the patches changed). First: bin/bun-engine freellm build")
    config = prepare(names, port)
    env = environment(names)
    hidden = [env["PROXY_AUTH_TOKEN"]] + [k["key"] for n in names for k in keys(n)]
    print("freellm : requests to http://127.0.0.1:%d/v1 LEAVE THIS PC and go to: %s" % (port, ", ".join(names)), flush=True)
    child = subprocess.Popen([PROGRAM, "-c", config, "--host", "127.0.0.1", "--port", str(port)], cwd=home() + "/run/empty", env=env,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: child.terminate())
    for line in child.stdout:
        text = line.decode(errors="replace")
        for secret in hidden:
            text = text.replace(secret, "***")
        sys.stdout.write(text)
        sys.stdout.flush()
    return child.wait()


# ---- is a key good, what went wrong, how much was used

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):  # the key is for this address alone
        return None


def ask_with(p, secret):
    """(good, what to say) of one key: asks the provider for its list of models; nothing of yours is sent but the key"""
    request = urllib.request.Request(p["url"] + "/models", headers={"Authorization": "Bearer " + secret, "User-Agent": "bun-engine"})
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=20) as r:
            r.read(1)
    except urllib.error.HTTPError as e:
        return False, "HTTP %d%s" % (e.code, ": the key was refused" if e.code in (401, 403) else "")
    except (OSError, http.client.HTTPException, ValueError) as e:
        return False, "no answer (%s)" % type(e).__name__
    if p.get("public"):
        return True, "answers, but its list of models is open to everybody: that says nothing about the key"
    return True, "answers with this key"


def check(name, label=""):
    """(does the provider answer with every saved key that was asked about, what to say). One key with label, else all; what came of it is kept"""
    p = known(name)
    if name not in consented():
        return False, "%s is switched off: nothing is sent there" % p["title"]
    got = keys(name)
    if not got:
        return False, "no key saved for %s" % p["title"]
    asked = [one_of(name, label)] if label.strip() else [k["label"] for k in got]
    found = {k["key"]: ask_with(p, k["key"]) for k in got if k["label"] in asked}
    now = keys(name)  # what was saved or removed meanwhile stays so
    for k in now:
        if k["key"] in found:
            k["checked"] = [found[k["key"]][0], time.strftime("%Y-%m-%d %H:%M"), found[k["key"]][1]]
    keep_keys(name, now)
    said = ["%s%s %s" % (p["title"], ", key \"%s\":" % k["label"] if len(got) > 1 else "", found[k["key"]][1]) for k in got if k["key"] in found]
    return all(ok for ok, _ in found.values()), "\n".join(said)


def log_lines(log):
    """the end of the proxy's log, [] if there is none"""
    try:
        with open(log, "rb") as f:
            f.seek(max(os.path.getsize(log) - 200000, 0))
            return f.read().decode(errors="replace").split("\n")
    except OSError:
        return []


# what the proxy logs when a 429 puts something to rest (pkg/proxy/fallback.go, cooldown429): one model or key, one key's models, or the whole provider
RESTS = re.compile(r"(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d) fallback: ([a-z0-9-]+)(/\S+)? "
                   r"(?:rate limited on every key \S+ provider cooldown|quota spent on key slot (\d+) \S+ cooling \d+ models for|rate limited \S+ cooldown) ((?:\d+[hms])+)")


def resting(log, now=None):
    """{provider: what rests after a 429, and for how long yet}, from the log of the running proxy. What rested before its last start is forgotten"""
    now = time.time() if now is None else now
    ends = {}  # (provider, what of it): until when
    for line in log_lines(log):
        if line.startswith("freellm : requests to "):  # started anew
            ends = {}
        found = RESTS.match(line)
        if not found or found[2] not in PROVIDERS:
            continue
        seconds = sum(int(n) * {"h": 3600, "m": 60, "s": 1}[unit] for n, unit in re.findall(r"(\d+)([hms])", found[5]))
        what = (found[3] or "").lstrip("/") or ("key %s" % found[4] if found[4] else "")
        until = time.mktime(time.strptime(found[1], "%Y/%m/%d %H:%M:%S")) + seconds
        ends[found[2], what] = max(until, ends.get((found[2], what), 0))
    out = {}
    for name in PROVIDERS:
        left = sorted((until, what) for (n, what), until in ends.items() if n == name and until > now)
        if not left:
            continue
        whole = next((until for until, what in left if not what), 0)
        until = whole or left[0][0]
        what = "all of it" if whole else left[0][1] if len(left) == 1 else "%d of its models or keys, the first" % len(left)
        out[name] = "after 429, %s rests %d s more (until %s)" % (what, until - now + 0.999, time.strftime("%H:%M:%S", time.localtime(until + 0.999)))
    return out


def last_words(log):
    """{provider: the last thing the proxy's log says against it, without the provider's own text}"""
    out = {}
    for line in log_lines(log):
        found = re.match(r"(?:\d{4}/\d\d/\d\d (\d\d:\d\d:\d\d) )?fallback: ([a-z0-9-]+)(?:/\S+)? (.+)", line)
        if found and found[2] in PROVIDERS:
            why = re.sub(r" \(.*", "", found[3])
            out[found[2]] = ("%s %s" % (found[1] or "", why)).strip()[:160]
    return out


def clean(text):
    """a provider's word for a model, as a label"""
    return re.sub(r"[^\w./:@+-]", "?", str(text or "?"))[:80]


def label_of(provider, slot):
    """the label of the proxy's key number slot (from 1), as they were when it started; "-" if it is not known"""
    try:
        return kept("run/slots.json", {})[provider][int(slot) - 1] if int(slot) > 0 else "-"
    except (KeyError, IndexError, TypeError, ValueError):
        return "-"


def count(provider, model, agent, read=None, written=None, slot=None):
    """one answered request. read, written: tokens, where the provider names them. slot: which of the provider's keys, as the proxy numbers them"""
    with LOCK:
        data = kept("usage.json", {})
        days, total = data.setdefault("days", {}), data.setdefault("total", {})
        row_of = "\t".join((clean(provider), clean(model), str(agent or "-")[:80].replace("\t", " "), label_of(provider, slot)))
        for table in (days.setdefault(time.strftime("%Y-%m-%d"), {}), total):
            row = table.setdefault(row_of, [0, 0, 0, 0])  # requests, of them with tokens, read, written
            row[0] += 1
            if read is not None and written is not None:
                row[1], row[2], row[3] = row[1] + 1, row[2] + read, row[3] + written
        for day in sorted(days)[:-KEPT_DAYS]:
            del days[day]
        try:
            write(home() + "/usage.json", json.dumps(data))
        except OSError:  # a count that cannot be written must not break the answer it counts
            pass


def usage():
    """{"today", "total": [{"provider", "model", "agent", "key" (its label), "requests", "counted", "read", "written"}]}, the most used first"""
    data = kept("usage.json", {})
    rows = lambda table: sorted((dict(zip(("provider", "model", "agent", "key", "requests", "counted", "read", "written"), (k.split("\t") + ["-"])[:4] + v)) for k, v in table.items()),
                                key=lambda r: -r["requests"])[:100]
    return {"today": rows(data.get("days", {}).get(time.strftime("%Y-%m-%d"), {})), "total": rows(data.get("total", {}))}
