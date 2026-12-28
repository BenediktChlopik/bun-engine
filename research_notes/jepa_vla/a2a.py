"""The contract between a planner agent and the agent that moves the robot (README.md, "Agent to agent"). Needs numpy only.

  Task       planner -> executor: task embedding with mask, horizon, confidence, fallback action
  Feedback   executor -> planner: what became of a task
  Contract   what one executor accepts; check() names every violation
  Mailbox    newest message wins, reading never waits: the control loop does not depend on the planner's speed
  Executor   one action per control tick, from the policy or, when there is no usable task, a fallback

On the wire: b"A2A1", header length (uint32, little endian), JSON header, raw little-endian arrays. No pickle, so reading runs no code.
"""
import dataclasses
import json
import math
import struct
import threading
import time
from collections import deque

import numpy as np

SCHEMA = 1
MAGIC = b"A2A1"
MAX_BYTES = 16 << 20
DTYPES = ("float32", "float16")


class ContractError(ValueError):
    """a message that must not be acted on"""


@dataclasses.dataclass
class Task:
    task_id: str
    embedding: np.ndarray      # (tokens, dim)
    mask: np.ndarray           # (tokens,), True: a real token
    space: str                 # fingerprint of the encoder that made the embedding: equal shapes do not mean equal meaning
    horizon: int               # control steps this task may run
    dt: float                  # seconds per control step the planner assumes
    confidence: float          # 0..1
    fallback: np.ndarray       # (action dim,): what to do when the task cannot be followed (any more)
    action_space: str          # name and unit of the actions, e.g. "joint_delta/rad"
    frame: str                 # frame of reference of the actions, e.g. "robot_base" (not "camera")
    sent: float                # time.time() of the planner
    ttl: float = 5.0           # seconds after `sent` in which the task may start
    schema: int = SCHEMA


@dataclasses.dataclass
class Feedback:
    task_id: str
    state: str                 # accepted, rejected, finished, fallback
    step: int                  # control tick
    reason: str = ""
    sent: float = 0.0
    schema: int = SCHEMA


def encode(msg):
    head, blobs = {"type": type(msg).__name__, "arrays": {}}, []
    for f in dataclasses.fields(msg):
        v = getattr(msg, f.name)
        if isinstance(v, np.ndarray):
            v = np.ascontiguousarray(v)
            head["arrays"][f.name] = [v.dtype.name, list(v.shape)]
            blobs.append(v.astype(v.dtype.newbyteorder("<")).tobytes())
        else:
            head[f.name] = v
    text = json.dumps(head, allow_nan=False).encode()
    return MAGIC + struct.pack("<I", len(text)) + text + b"".join(blobs)


def decode(data):
    """bytes -> Task or Feedback; ContractError for anything malformed"""
    if len(data) > MAX_BYTES or len(data) < 8 or data[:4] != MAGIC:
        raise ContractError("not an A2A message")
    end = 8 + struct.unpack("<I", data[4:8])[0]
    try:
        head = json.loads(data[8:end])
        cls = {"Task": Task, "Feedback": Feedback}[head.pop("type")]
        arrays = head.pop("arrays")
        names = {f.name: f.type for f in dataclasses.fields(cls)}
        for name, (dtype, shape) in arrays.items():
            if names.get(name) is not np.ndarray or dtype not in DTYPES + ("bool",) or any(type(n) is not int or n < 0 for n in shape):
                raise ContractError("array %s: %s %s" % (name, dtype, shape))
            kind = np.dtype(dtype).newbyteorder("<")
            size = math.prod(shape) * kind.itemsize
            if end + size > len(data):
                raise ContractError("array %s is cut off" % name)
            head[name] = np.frombuffer(data[end:end + size], kind).reshape(shape).astype(dtype)
            end += size
        if end != len(data):
            raise ContractError("%d bytes too many" % (len(data) - end))
        for name, v in head.items():
            want = names[name]
            good = (float, int) if want is float else (want,)
            if not isinstance(v, good) or (isinstance(v, bool) and want is not bool):
                raise ContractError("%s is a %s" % (name, type(v).__name__))
        return cls(**head)
    except ContractError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as e:
        raise ContractError("malformed header: %s" % e)


@dataclasses.dataclass
class Contract:
    dim: int
    max_tokens: int
    space: str
    action_dim: int
    action_space: str
    frame: str
    dt: float
    max_horizon: int = 1000
    max_action: float = math.inf   # largest allowed value of the fallback action
    max_ahead: float = 0.5         # seconds a planner's clock may run ahead

    def check(self, t, now=None):
        """list of violations; empty: the task may run"""
        now = time.time() if now is None else now
        bad = []

        def need(ok, text):
            if not ok:
                bad.append(text)

        if not isinstance(t, Task) or t.schema != SCHEMA:
            return ["schema %s, this side speaks %d" % (getattr(t, "schema", "?"), SCHEMA)]
        e, m, f = t.embedding, t.mask, t.fallback
        need(e.dtype.name in DTYPES, "embedding dtype %s" % e.dtype)
        need(e.ndim == 2 and e.shape[1] == self.dim and 1 <= e.shape[0] <= self.max_tokens,
             "embedding shape %s, wanted (1..%d, %d)" % (e.shape, self.max_tokens, self.dim))
        need(m.dtype == bool and m.shape == e.shape[:1] and m.any(), "mask %s %s for embedding %s" % (m.dtype, m.shape, e.shape))
        need(np.isfinite(e).all(), "embedding has NaN or infinity")
        need(t.space == self.space, "embedding space %s, this policy was trained with %s" % (t.space, self.space))
        need(1 <= t.horizon <= self.max_horizon, "horizon %d, wanted 1..%d" % (t.horizon, self.max_horizon))
        need(math.isfinite(t.dt) and abs(t.dt - self.dt) <= 0.01 * self.dt, "dt %g s, this loop runs with %g s" % (t.dt, self.dt))
        need(0 <= t.confidence <= 1, "confidence %g" % t.confidence)
        need(f.dtype.name in DTYPES and f.shape == (self.action_dim,) and np.isfinite(f).all() and np.abs(f).max(initial=0) <= self.max_action,
             "fallback action %s %s" % (f.dtype, f.shape))
        need(t.action_space == self.action_space, "action space %s, wanted %s" % (t.action_space, self.action_space))
        need(t.frame == self.frame, "frame of reference %s, wanted %s" % (t.frame, self.frame))
        need(math.isfinite(t.sent) and t.sent <= now + self.max_ahead, "sent %.1f s in the future" % (t.sent - now))
        need(math.isfinite(t.ttl) and now - t.sent <= t.ttl, "%.1f s old, valid for %g s" % (now - t.sent, t.ttl))
        return bad


class Mailbox:
    """put() from any thread; take() returns the newest message or None and never waits for a sender"""

    def __init__(self, keep=1):
        self.box, self.lock = deque(maxlen=keep), threading.Lock()

    def put(self, data):
        with self.lock:
            self.box.append(data)

    def take(self):
        with self.lock:
            return self.box.popleft() if self.box else None


class Executor:
    """policy(observation, embedding, mask) -> chunk (steps, action dim); tick() gives one action per control step

    Runs `replan` steps of a chunk, then asks the policy again. Without a usable task it repeats the fallback action of the last
    accepted task, and before the first task `safe` (default: zeros).
    """

    def __init__(self, contract, policy, replan, min_confidence=0.5, safe=None, clock=time.time):
        self.contract, self.policy, self.replan, self.min_confidence, self.clock = contract, policy, replan, min_confidence, clock
        self.safe = np.zeros(contract.action_dim, np.float32) if safe is None else np.asarray(safe, np.float32)
        self.inbox, self.outbox = Mailbox(), Mailbox(keep=64)
        self.task, self.chunk, self.at, self.left, self.step = None, None, 0, 0, 0

    def tell(self, task_id, state, reason=""):
        self.outbox.put(encode(Feedback(task_id, state, self.step, reason, self.clock())))

    def receive(self):
        data = self.inbox.take()
        if data is None:
            return
        name = "?"
        try:
            t = decode(data)
            name = getattr(t, "task_id", "?")
            bad = self.contract.check(t, self.clock())
            if not bad and t.confidence < self.min_confidence:
                bad = ["confidence %.2f, wanted at least %.2f" % (t.confidence, self.min_confidence)]
        except ContractError as e:
            bad = [str(e)]
        if bad:  # a task that is running goes on
            return self.tell(name, "rejected", "; ".join(bad))
        self.task, self.chunk, self.left, self.safe = t, None, t.horizon, t.fallback.astype(np.float32)
        self.tell(name, "accepted")

    def tick(self, observation):
        self.receive()
        action = self.safe
        if self.task is not None:
            if self.chunk is None or self.at >= min(self.replan, len(self.chunk)):
                self.chunk, self.at = np.asarray(self.policy(observation, self.task.embedding, self.task.mask), np.float32), 0
            if (self.chunk.ndim != 2 or not len(self.chunk) or self.chunk.shape[1] != self.contract.action_dim
                    or not np.isfinite(self.chunk).all()):
                self.tell(self.task.task_id, "fallback", "the policy gave no usable action")
                self.task = None
            else:
                action = self.chunk[self.at]
                self.at += 1
                self.left -= 1
                if self.left == 0:
                    self.tell(self.task.task_id, "finished", "horizon reached")
                    self.task = None
        self.step += 1
        return action
