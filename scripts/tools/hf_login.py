"""The user's own token of Hugging Face, for the few models that want a login: where it is kept, who gets it, and what to say when Hugging Face refuses.

It is kept where Hugging Face's own programs keep it ($HF_TOKEN_PATH, else $HF_HOME/token, else ~/.cache/huggingface/token), so that "hf auth login"
and "bin/bun-engine hf login" mean the same file; the variable HF_TOKEN goes before it, as there. Only its owner can read the file.

This tool asks without the token first, and sends it only if Hugging Face refuses, only to huggingface.co (not to HF_ENDPOINT, not to the server that a
redirect names). It is never printed, never part of an address or of a command line."""
import configparser
import http.client
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

SITE = "https://huggingface.co"  # the only place the token is sent to; not from the environment. The checks put a stand-in here
TOKENS = SITE + "/settings/tokens"
VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")  # as huggingface_hub reads them
FORM = re.compile(r"hf_[A-Za-z0-9_-]{8,500}")
LOGIN = "bin/bun-engine hf login (or the web page: Models, \"Hugging Face login\")"
BAD = "Hugging Face does not accept your token (wrong, expired or revoked). Make a new one with read access at %s and save it: %s" % (TOKENS, LOGIN)


def token_file():
    given = os.environ.get("HF_TOKEN_PATH")
    cache = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    home = os.environ.get("HF_HOME") or os.path.join(cache, "huggingface")
    return os.path.expandvars(os.path.expanduser(given or os.path.join(home, "token")))


def variable():
    """the name of the variable that holds a token, "" if none does"""
    return next((n for n in VARIABLES if os.environ.get(n, "").strip()), "")


def token():
    """the token, "" if there is none. Something that cannot be a header counts as none: Python's error would show it"""
    name = variable()
    if name:
        text = os.environ[name]
    else:
        try:
            with open(token_file(), encoding="ascii") as f:
                text = f.read(4096)
        except (OSError, ValueError):
            return ""
    text = text.strip()
    return text if re.fullmatch(r"[\x21-\x7e]+", text) else ""


def save(key):
    """into the token file, readable for its owner only, in one step"""
    file = token_file()
    os.makedirs(os.path.dirname(file) or ".", mode=0o700, exist_ok=True)
    new = "%s.new-%d" % (file, os.getpid())
    try:
        with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(key)
        os.replace(new, file)
    finally:
        if os.path.exists(new):
            os.remove(new)


def forget_copies(key):
    """"hf auth login" keeps each token a second time, by its name, in "stored_tokens" beside the file"""
    file = os.environ.get("HF_STORED_TOKENS_PATH") or os.path.join(os.path.dirname(token_file()), "stored_tokens")
    stored = configparser.ConfigParser(interpolation=None)
    try:
        stored.read(file)
        gone = [s for s in stored.sections() if stored[s].get("hf_token") == key]
        for name in gone:
            stored.remove_section(name)
        if gone:
            with open(file, "w") as f:
                stored.write(f)
    except (OSError, configparser.Error):
        return False
    return True


def remove():
    """(done, message)"""
    try:
        with open(token_file(), encoding="ascii", errors="replace") as f:
            key = f.read(4096).strip()
        os.remove(token_file())
    except FileNotFoundError:
        key = ""
    except OSError as e:
        return False, "the token file cannot be removed: %s" % e.strerror
    clean = not key or forget_copies(key)
    text = "your token is removed from this PC" if key else "no token was saved on this PC"
    if not clean:
        text += ". A copy may be left in the file \"stored_tokens\" of Hugging Face: \"hf auth logout\" removes it"
    if variable():
        text += ". The variable %s of this shell still holds one: unset it" % variable()
    return clean, text + ". It stays valid until you revoke it at " + TOKENS


def origin(url):
    parts = urllib.parse.urlsplit(url)
    return parts.scheme.lower(), (parts.hostname or "").lower(), parts.port


class _Redirects(urllib.request.HTTPRedirectHandler):
    """a redirect on the same server keeps the token (Hugging Face sends small files that way); one to another server does not get it"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)  # it leaves out what was added as "unredirected"
        key = req.unredirected_hdrs.get("Authorization")
        if new is not None and key and origin(newurl) == origin(req.full_url):
            new.add_unredirected_header("Authorization", key)
        return new


def send(url, key="", headers=None, timeout=60):
    """one request; the key goes along only if the address is Hugging Face's own"""
    req = urllib.request.Request(url, headers={"User-Agent": "bun-engine", **(headers or {})})
    if key and origin(url) == origin(SITE):
        req.add_unredirected_header("Authorization", "Bearer " + key)
    return urllib.request.build_opener(_Redirects).open(req, timeout=timeout)


def urlopen(url, headers=None, timeout=60):
    """as urllib's: without the token first; if Hugging Face refuses (401, 403) and the user has one, once more with it"""
    try:
        return send(url, "", headers, timeout)
    except urllib.error.HTTPError as e:
        key = token()
        if e.code not in (401, 403) or not key or origin(url) != origin(SITE):
            raise
    return send(url, key, headers, timeout)


def why(status, headers, repo, gated=False):
    """in plain words why Hugging Face refused; gated: it is known that this model wants its terms accepted"""
    get = headers.get if headers is not None else {}.get
    code, said, page = get("X-Error-Code") or "", get("X-Error-Message") or "", "%s/%s" % (SITE, repo)
    if "Invalid credentials" in said:
        return BAD
    if status in (401, 403) and (gated or code == "GatedRepo" or status == 403):
        if not token():
            return ("%s opens only to somebody who has accepted its terms with an own Hugging Face account, and no token is saved here.\n"
                    "  1. Open %s, log in and accept the terms.\n  2. Make a token with read access: %s\n  3. Save it: %s" % (repo, page, TOKENS, LOGIN))
        return ("Hugging Face does not open %s to your token. Accept the terms at %s with the account the token belongs to. A \"fine-grained\" token also needs "
                "\"Read access to contents of all public gated repos you can access\": %s" % (repo, page, TOKENS))
    if status in (401, 404) and code in ("", "RepoNotFound"):
        return "Hugging Face has no such model, or it is private%s: %s" % ("" if not token() else " and your token may not see it", page)
    if status == 404:
        return "that file or version is not there any more: %s" % page
    return "Hugging Face answers with error %d for %s" % (status, page)


def refused(repo, path="config.json", revision="main"):
    """"" if this PC can fetch that file of a model, else why not. Asks for one byte"""
    url = "%s/%s/resolve/%s/%s" % (SITE, repo, revision, urllib.parse.quote(path))
    try:
        with urlopen(url, {"Range": "bytes=0-0"}, 30):
            return ""
    except urllib.error.HTTPError as e:
        return why(e.code, e.headers, repo)
    except (OSError, http.client.HTTPException) as e:
        return "Hugging Face does not answer: %s" % getattr(e, "reason", e)


def whoami(key):
    """(True: accepted, False: not, None: nobody can say; account name; what the token may do)"""
    try:
        with send(SITE + "/api/whoami-v2", key, timeout=30) as r:
            got = json.load(r)
        return True, str(got.get("name") or ""), str(((got.get("auth") or {}).get("accessToken") or {}).get("role") or "")
    except urllib.error.HTTPError as e:
        return (False if e.code in (401, 403) else None), "", ""
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return None, "", ""


def sign_in(text):
    """saves a token that Hugging Face does not reject: (saved, message, account name)"""
    key = text.strip()
    if not FORM.fullmatch(key):
        return False, "that is not a token of Hugging Face (it starts with \"hf_\"); nothing was saved. Make one with read access: " + TOKENS, ""
    ok, name, role = whoami(key)
    if ok is False:
        return False, "Hugging Face does not accept this token; nothing was saved. Make one with read access: " + TOKENS, ""
    try:
        save(key)
    except OSError as e:
        return False, "the token file cannot be written: %s" % e.strerror, ""
    note = "" if ok else ". Hugging Face could not be asked whether it is valid"
    note += ". It may also write to your account; for downloads, read access is enough" if role == "write" else ""
    if variable():
        note += ". But the variable %s of this shell goes before it: unset it" % variable()
    return True, "token saved on this PC, only your user can read it" + note, name


def status(repo=""):
    """(True: all good, False: not, None: nobody can say; message; account name). repo: also whether that model's files can be fetched"""
    key = token()
    if not key:
        ok, text, name = False, "no token is saved. Public models need none; a model with terms does: " + LOGIN, ""
    else:
        ok, name, _ = whoami(key)
        text = BAD if ok is False else "a token is saved; Hugging Face could not be asked whether it is valid" if ok is None else "a token is saved and Hugging Face accepts it"
        if variable():
            text += " (from the variable %s)" % variable()
        else:
            try:
                if os.stat(token_file()).st_mode & 0o077:  # "hf auth login" may leave it readable for others
                    os.chmod(token_file(), 0o600)
                    text += ". Other users of this PC could read its file; now only yours can"
            except OSError:
                pass
    if repo:
        reason = refused(repo)
        ok, text = not reason, text + ("\n" + reason if reason else "\n%s: its files can be fetched" % repo)
    return ok, text, name
