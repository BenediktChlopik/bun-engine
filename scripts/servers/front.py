#!/usr/bin/env python3
"""What every server of ours has in common that stands in front of an engine: the gate of "serve" (users.py), the pool (pools.py, also for
"share"), diet.py and "rusting ahead" (read_ahead.py). One place for who may ask, what goes on to the engine, how a refusal looks and how an
answer is passed back, because a rule that each of them writes for itself is a rule that one of them forgets: on 29 December 2026 two of them
passed everything on to the engine as if it came from the owner at the PC itself (docs/security.md).

A new server in front of an engine calls shut() first in every request, asks key_name() where keys are in force, and passes on with
pass_back() or, if it has a way of its own, with the headers of forwarded()."""
import hmac
import http.client
import json
import os
import re
import select
import socket
import time
from urllib.parse import urlsplit

MAX_BODY = 64 * 2**20  # bytes of one request


def watch_peer(connection):
    """a client that went away without hanging up (power, cable, WLAN) counts as gone after about two minutes"""
    for level, name, value in ((socket.SOL_SOCKET, "SO_KEEPALIVE", 1), (socket.IPPROTO_TCP, "TCP_KEEPIDLE", 60), (socket.IPPROTO_TCP, "TCP_KEEPINTVL", 15),
                               (socket.IPPROTO_TCP, "TCP_KEEPCNT", 4), (socket.IPPROTO_TCP, "TCP_USER_TIMEOUT", 120000)):
        if hasattr(socket, name):
            connection.setsockopt(level, getattr(socket, name), value)


def gone(connection):
    """did the client hang up?"""
    try:  # select first: recv would wait for the socket's timeout
        return bool(select.select([connection], [], [], 0)[0]) and connection.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


def answer_for(connection, upstream):
    """the answer of the server behind us. None: the client hung up before it began; closing upstream then ends the work there"""
    end = time.monotonic() + (upstream.sock.gettimeout() or 7200)
    while not select.select([upstream.sock], [], [], 1)[0]:
        if gone(connection):
            return None
        if time.monotonic() > end:
            raise TimeoutError("no answer")
    return upstream.getresponse()


FOREIGN = "this server answers programs on this PC, not a web page of another site: use http://127.0.0.1, or make keys (bin/bun-engine users add NAME)"


def this_pc(headers):
    """Is this a program on this PC, and not a web page of another site open in a browser here? For a server that asks for no key, because it
    listens on this PC only: a browser reaches that too. The Host has to name this PC (a foreign name that points at 127.0.0.1 is how such a page
    reads the answers: DNS rebinding), and an Origin, which a browser adds to what a page sends, has to be of this PC as well.
    BUN_ENGINE_ALLOWED_HOSTS=name,name: further names of this PC, for a tunnel or a container that reaches it by another one"""
    more = {x.strip().lower() for x in os.environ.get("BUN_ENGINE_ALLOWED_HOSTS", "").split(",") if x.strip()}

    def local(netloc):
        try:
            return (urlsplit("//" + netloc).hostname or "").rstrip(".") in {"127.0.0.1", "localhost", "::1"} | more
        except ValueError:
            return False

    host, origin = headers.get("Host"), headers.get("Origin")  # no Host at all: an old program, not a browser
    return (host is None or local(host)) and (origin is None or (origin.startswith(("http://", "https://")) and local(origin.split("//", 1)[1])))


def from_this_pc(handler):
    """a request of a program on this PC to a server that listens on this PC only, also through servers of ours in front of it (every X-Forwarded-For
    counts, so that one a client made up does not help). For what others must not reach even with a key: your sources (diet_sources.py)"""
    came = [handler.server.server_address[0], handler.client_address[0]]
    came += [a.strip() for v in handler.headers.get_all("X-Forwarded-For") or [] for a in v.split(",") if a.strip()]
    return all(a.startswith("127.") or a == "::1" for a in came) and this_pc(handler.headers)


def passes(path):
    """May a server of ours in front of an engine pass this on? Only the API. To the engine a request from such a server looks like one of its
    owner at the PC itself, and its own pages (tools, the sandbox that runs commands, saved chats) are for the owner alone"""
    p = path.split("?")[0]
    return p in ("/health", "/props") or p.startswith("/v1/")


def forwarded(client, headers=None):
    """the header that tells an engine a request came through a server: RustingStrata then keeps its owner's pages shut. headers: those of the request,
    so that the addresses of servers before this one stay: from_this_pc() of a server behind sees them all"""
    before = headers.get_all("X-Forwarded-For") or [] if headers else []
    return {"X-Forwarded-For": ", ".join([*before, client])}


def given_key(headers):
    """the key a request brings: x-api-key, or Authorization: Bearer"""
    return headers.get("x-api-key") or re.sub(r"^Bearer\s+", "", headers.get("Authorization") or "", flags=re.I).strip()


def key_name(headers, keys):
    """whose key a request brings, None if nobody's. keys: {key: name}. Every key is compared, in a time that does not tell how far one matched"""
    given, name = given_key(headers).encode(), None
    for key, who in keys.items():
        if hmac.compare_digest(key.encode(), given):
            name = who
    return name


def refuse(handler, code, text, kind="invalid_request_error", code_too=False):
    """a refusal as the OpenAI API words it; the connection ends with it, so that an unread body is not taken for the next request"""
    body = json.dumps({"error": dict({"code": code} if code_too else {}, message=text, type=kind)}).encode()
    handler.close_connection = True
    try:
        handler.send_response(code)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError):  # the program hung up before it got the refusal
        pass


def shut(handler, open_door, api_only=False, refuse=refuse):
    """True, and the refusal sent, for a request that must not get in: a web page of another site where no key is asked for (open_door), and,
    for a server that passes on whatever path it is given (api_only), everything of the engine but its API"""
    if open_door and not this_pc(handler.headers):
        refuse(handler, 403, FOREIGN)
    elif api_only and not passes(handler.path):
        refuse(handler, 404, "only the API goes through here (/v1/..., /health, /props); the engine's own pages are at its own address")
    else:
        return False
    return True


def brief_thinking(body):
    """the chat request with its thinking closed after one token, for an answer that is wanted now. The thinking switches stay as they were: they
    stand at the start of the prompt, and one changed has the engine read the whole chat again. RustingStrata reads thinking_budget, llama.cpp
    and Strata reasoning_budget_tokens; 0 would mean "no limit" to RustingStrata and Strata"""
    return dict(body, thinking_budget=1, reasoning_budget_tokens=1)


class NoAnswer(Exception):
    """the server behind us gave no answer, and the program has been sent nothing yet"""


def pass_back(handler, upstream, method, path, body, headers, piece=None):
    """Sends a request on through `upstream` (an http.client connection that the caller closes) and the answer back to the program as it comes.
    piece(bytes): called with every part of the answer. Returns the status of the answer; None if the program hung up, before the answer or in
    the middle (closing upstream then stops the engine). Raises NoAnswer if nothing came and nothing was sent back."""
    started = False
    try:
        upstream.request(method, path, body, headers)
        r = answer_for(handler.connection, upstream)
        handler.close_connection = True
        if not r:
            return None
        handler.send_response(r.status)
        handler.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
        handler.send_header("Connection", "close")
        handler.end_headers()
        started = True
        while part := r.read1(65536):
            handler.wfile.write(part)
            handler.wfile.flush()
            if piece:
                piece(part)
        return r.status
    except (BrokenPipeError, ConnectionResetError):
        return None
    except (OSError, http.client.HTTPException) as e:
        if started:
            return None
        raise NoAnswer(str(e)) from e
