"""The pool, the servers on other PCs that a name stands for: how one is asked whether it answers, and what happens to the requests that wait for one that
stopped doing so. A part of pools.py, which is the file to start and to import.

A PC that hangs (not off: its connections stay open) sends nothing and closes nothing. Without this, a request that was handed to it before waited up to an
hour (the time limit of its connection). Here it is cut off once the server has not answered /health for GONE seconds and has sent the request nothing for
as long; the request then goes to another server of the name, or ends with the reason. A request whose answer still comes is left alone."""

import http.client
import json
import os
import socket
import threading
import time

GONE = float(os.environ.get("POOLS_GONE", 60))  # seconds; the tests take less
SILENT = "does not answer"  # how probe()'s reason begins if nothing came back at all


def connect(where, timeout=3600):
    """an open connection to a server: a port of this PC, or an entry of servers_of()"""
    if isinstance(where, int):
        c = http.client.HTTPConnection("127.0.0.1", where, timeout=timeout)
    else:
        c = (http.client.HTTPSConnection if where[0] else http.client.HTTPConnection)(where[1], where[2], timeout=5)  # a PC that sleeps does not refuse
    c.connect()
    c.sock.settimeout(timeout)
    return c


def probe(where):
    """(how many chats the server on another PC answers at once, why it is asked for none). A server that does not say how many: 1. A pool there says
    it for each of its models (Desk.at_once); that of the model which is asked for there counts"""
    c = None
    try:
        c = connect(where, 5)
        c.request("GET", "/health")
        r = c.getresponse()
        try:
            said = json.loads(r.read(65536))
        except ValueError:
            said = None
        said = said if isinstance(said, dict) else {}
        # "degraded" comes with 503: RustingStrata's last request failed, and only the next one that works ends that, so it has to be sent (door.py)
        if r.status != 200 and said.get("status") != "degraded":
            return 0, "is still loading" if said.get("status") == "loading" else "answers /health with HTTP %d" % r.status
        slots, places = said.get("slots"), said.get("places")
        if slots is None and isinstance(places, dict):
            slots = places.get(where[4].split(":")[0])
        return slots if isinstance(slots, int) and 0 < slots < 256 else 1, ""
    except (OSError, http.client.HTTPException) as e:
        return 0, "%s (%s)" % (SILENT, type(e).__name__)
    finally:
        if c:
            c.close()


class Flight:
    """one request that a server on another PC has"""

    def __init__(self, sock):
        self.sock, self.last, self.cut = sock, time.monotonic(), None  # last: when it sent something; cut: why we ended it

    def heard(self):
        self.last = time.monotonic()


class Flights:
    """the requests that the servers on other PCs have now"""

    def __init__(self):
        self.lock, self.open, self.silent = threading.Lock(), {}, {}  # silent: {server: since when it does not answer}

    def add(self, server, sock):
        flight = Flight(sock)
        with self.lock:
            self.open.setdefault(server, set()).add(flight)
        return flight

    def drop(self, server, flight):
        with self.lock:
            self.open.get(server, set()).discard(flight)

    def asked(self, server, why):
        """after each probe() of a server, with its reason. -> how many requests to it were cut off now"""
        now = time.monotonic()
        with self.lock:
            if not why.startswith(SILENT):
                self.silent.pop(server, None)
                return 0
            since = self.silent.setdefault(server, now)
            if now - since < GONE:
                return 0
            late = [f for f in self.open.get(server, ()) if not f.cut and now - f.last >= GONE]
            for flight in late:
                flight.cut = "nothing came from it for %d s and it does not answer /health" % (now - flight.last)
                try:
                    flight.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        return len(late)
