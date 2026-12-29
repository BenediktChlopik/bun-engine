#!/usr/bin/env python3
"""research_notes/jepa_vla on small made-up data, on the CPU

  the A2A contract names every violation, a message survives the wire and a broken one is refused; the executor keeps its rate without the
  planner and falls back when it must; the language model that plans can only pick known tasks (numpy only). With torch and transformers also: the encoder stays frozen, no input is louder than the
  others, nothing leaks into the masked encoder, both heads learn, the predictor listens to the actions, LoRA starts as "no change"
"""
import dataclasses
import http.server
import json
import os
import struct
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT + "/research_notes/jepa_vla")

try:
    import numpy as np
except ImportError as e:
    print("[PASS] jepa_vla (skipped: %s)" % e)
    sys.exit(0)

import a2a as A  # noqa: E402
import planner  # noqa: E402
import toy  # noqa: E402

OK = True


def check(name, good, detail=""):
    global OK
    OK = OK and bool(good)
    print("[%s] %s%s" % ("PASS" if good else "FAIL", name, "" if good else "  " + str(detail)))


# ---- the made-up arm

rng = np.random.default_rng(0)
q, blocks = toy.scenes(rng, 50)
check("toy: the inverse puts the tip on the block", np.abs(toy.joints(toy.inverse(blocks[:, 0]))[1] - blocks[:, 0]).max() < 1e-9)
for _ in range(toy.LENGTH):
    q = toy.move(q, toy.expert(q, blocks[:, 1]))
check("toy: the expert arrives in every scene", (np.linalg.norm(toy.joints(q)[1] - blocks[:, 1], axis=1) < toy.REACH).all())

# ---- the contract

NOW = 1000.0
C = A.Contract(8, 6, "enc-1", 2, "joint_delta/rad", "robot_base", 0.02, max_horizon=100, max_action=0.2)


def message(**change):
    return A.Task(**{**dict(task_id="t1", embedding=np.ones((3, 8), np.float32), mask=np.array([True, True, False]), space="enc-1", horizon=6,
                            dt=0.02, confidence=0.9, fallback=np.array([0.1, 0.0], np.float32), action_space="joint_delta/rad",
                            frame="robot_base", sent=NOW, ttl=5.0), **change})


good = message()
check("contract: a good task has no violation", C.check(good, NOW) == [], C.check(good, NOW))
nan = np.ones((3, 8), np.float32)
nan[1, 1] = np.nan
for name, change, word in [
        ("shape", dict(embedding=np.ones((3, 9), np.float32)), "embedding shape"), ("dtype", dict(embedding=np.ones((3, 8))), "embedding dtype"),
        ("NaN", dict(embedding=nan), "NaN"), ("empty mask", dict(mask=np.zeros(3, bool)), "mask"), ("mask length", dict(mask=np.ones(2, bool)), "mask"),
        ("other encoder", dict(space="enc-2"), "embedding space"), ("horizon", dict(horizon=101), "horizon"), ("time step", dict(dt=0.05), "dt"),
        ("confidence", dict(confidence=float("nan")), "confidence"), ("fallback too large", dict(fallback=np.array([9, 0], np.float32)), "fallback"),
        ("unit", dict(action_space="joint_delta/deg"), "action space"), ("frame", dict(frame="camera"), "frame of reference"),
        ("future", dict(sent=NOW + 9), "future"), ("too old", dict(sent=NOW - 6), "old"), ("schema", dict(schema=2), "schema")]:
    bad = C.check(message(**change), NOW)
    check("contract: %s is refused, and only that" % name, len(bad) == 1 and word in bad[0], bad)

wire = A.encode(good)
back = A.decode(wire)
check("wire: a task arrives as it was sent", all(np.array_equal(getattr(back, f.name), getattr(good, f.name)) and
      getattr(getattr(back, f.name), "dtype", None) == getattr(getattr(good, f.name), "dtype", None) for f in dataclasses.fields(A.Task)))


def refused(data):
    try:
        A.decode(data)
    except A.ContractError:
        return True
    return False


def with_header(change):
    n = struct.unpack("<I", wire[4:8])[0]
    head = json.loads(wire[8:8 + n])
    change(head)
    text = json.dumps(head).encode()
    return A.MAGIC + struct.pack("<I", len(text)) + text + wire[8 + n:]


check("wire: cut at any place, it is refused", all(refused(wire[:i]) for i in range(len(wire))))
check("wire: extra bytes, other magic", refused(wire + b"x") and refused(b"XXXX" + wire[4:]) and refused(b""))
for name, change in [("unknown field", lambda h: h.update(run="x")), ("missing field", lambda h: h.pop("frame")), ("wrong type", lambda h: h.update(horizon="6")),
                     ("true as a number", lambda h: h.update(horizon=True)), ("object array", lambda h: h["arrays"].update(mask=["object", [3]])),
                     ("negative size", lambda h: h["arrays"].update(mask=["bool", [-3]])), ("huge size", lambda h: h["arrays"].update(mask=["bool", [1 << 60, 1 << 60]])),
                     ("array for a text", lambda h: h["arrays"].update(frame=["bool", [3]])), ("unknown type", lambda h: h.update(type="Contract"))]:
    check("wire: %s is refused" % name, refused(with_header(change)))
noise = np.random.default_rng(1)
crashed = 0
for _ in range(3000):
    b = bytearray(wire)
    for i in noise.integers(4, len(b), 3):
        b[i] = noise.integers(256)
    try:
        C.check(A.decode(bytes(b)), NOW)
    except A.ContractError:
        pass
    except Exception as e:  # noqa: BLE001
        crashed, last = crashed + 1, e
check("wire: 3000 damaged messages: refused or readable, never a crash", not crashed, crashed and (crashed, repr(last)))

# ---- the executor

clock = [NOW]
calls = []


def policy(obs, e, m):
    calls.append((obs, e.shape, m.sum()))
    return np.full((4, 2), len(calls), np.float32)


def feedback(ex):
    out = []
    while (b := ex.outbox.take()) is not None:
        out.append(A.decode(b))
    return out


ex = A.Executor(C, policy, replan=2, clock=lambda: clock[0])
check("executor: before the first task the safe action, no policy call", (ex.tick(0) == 0).all() and not calls)
ex.inbox.put(wire)
got = [ex.tick(i)[0] for i in range(8)]
check("executor: replans every 2 steps, then after the horizon the fallback action", np.allclose(got, [1, 1, 2, 2, 3, 3, 0.1, 0.1]), got)
states = [f.state for f in feedback(ex)]
check("executor: tells the planner accepted, finished", states == ["accepted", "finished"], states)
ex.inbox.put(wire)
a = ex.tick(0)[0]
ex.inbox.put(A.encode(message(task_id="t2", frame="camera")))
b, back = ex.tick(0)[0], feedback(ex)
check("executor: a refused task does not stop the one that runs", a == b == 4 and back[-1].state == "rejected" and "camera" in back[-1].reason, (a, b, back))
ex.inbox.put(A.encode(message(task_id="t3", confidence=0.2)))
ex.tick(0)
check("executor: low confidence is refused", "confidence" in feedback(ex)[-1].reason)
ex.inbox.put(b"garbage")
ex.tick(0)
check("executor: garbage is refused", feedback(ex)[-1].state == "rejected")
ex.inbox.put(A.encode(message(task_id="old")))
ex.inbox.put(A.encode(message(task_id="new")))
ex.tick(0)
check("mailbox: the newest task wins", [f.task_id for f in feedback(ex)] == ["new"])
clock[0] = NOW + 60
ex.inbox.put(wire)
ex.tick(0)
check("executor: a task that waited too long is refused", feedback(ex)[-1].state == "rejected")
clock[0] = NOW
broken = A.Executor(C, lambda *_: np.full((4, 2), np.nan), 2, clock=lambda: NOW)
broken.inbox.put(wire)
check("executor: NaN from the policy: fallback action and a message", np.allclose(broken.tick(0), [0.1, 0]) and feedback(broken)[-1].state == "fallback")

release, sent = threading.Event(), []


def slow():                        # a planner that thinks until it is told to stop
    release.wait(30)
    sent.append(ex2.inbox.put(wire))


ex2 = A.Executor(C, policy, 2, clock=lambda: NOW)
t = threading.Thread(target=slow)
t.start()
idle = [ex2.tick(0)[0] for _ in range(500)]
check("executor: 500 ticks go by while the planner still thinks", not any(idle) and not sent)
release.set()
t.join()
check("executor: then its task starts", ex2.tick(0)[0] > 0)

# ---- the planner, against a stand-in for the server

TASKS = [toy.PHRASES[0] % c for c in toy.COLORS]
asked = []


class Server(http.server.BaseHTTPRequestHandler):
    reply = (200, {"task": TASKS[1], "sure": "high"})

    def do_POST(self):
        asked.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        code, content = self.reply
        content = content if isinstance(content, str) else json.dumps(content)
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
threading.Thread(target=server.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:%d/v1" % server.server_port


def planned(reply, url=URL):
    Server.reply = reply
    try:
        return planner.plan("fetch the grass one", TASKS, url, 5)
    except planner.PlannerError as e:
        return str(e)


got = planned((200, {"task": TASKS[1], "sure": "high"}))
path, body = asked[-1]
enum = body["response_format"]["json_schema"]["schema"]["properties"]["task"]["enum"]
check("planner: asks for one of the known tasks or none, without thinking", path == "/v1/chat/completions" and enum == TASKS + ["none"]
      and body["reasoning_effort"] == "none" and body["messages"][1]["content"] == "fetch the grass one", body)
check("planner: task and confidence come back", got == (TASKS[1], 0.9), got)
check("planner: \"none\" is no task", planned((200, {"task": "none", "sure": "high"}))[0] is None)
for name, reply in [("an unknown task", (200, {"task": "touch the human", "sure": "high"})), ("text instead of JSON", (200, "Sure! The green one.")),
                    ("a missing field", (200, {"task": TASKS[0]})), ("a list", (200, [1])), ("a list as the task", (200, {"task": [1], "sure": "high"})),
                    ("an error of the server", (500, {}))]:
    check("planner: %s gives an error, no task" % name, isinstance(planned(reply), str), planned(reply))
check("planner: no server, no web address", "no answer" in planned((200, {}), "http://127.0.0.1:9/v1") and "not an address" in planned((200, {}), "file:///etc"))

# ---- the networks

try:
    import torch
    import transformers  # noqa: F401
except ImportError as e:
    print("[PASS] jepa_vla networks (skipped: %s)" % e)
    sys.exit(0 if OK else 1)

import jepa_vla as J  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(1)           # small tensors; more threads only wait for each other when the PC is busy
quiet = dict(log=lambda *_: None)
tmp = tempfile.TemporaryDirectory()
D = tmp.name
from transformers import VJEPA2Model  # noqa: E402

model = VJEPA2Model(J.tiny_config())
model.save_pretrained(D + "/encoder")
enc = J.load_encoder(D + "/encoder")
eps = toy.demos(np.random.default_rng(0), 4)
words = J.Words()
train = J.Steps(eps, words, 10)

z = J.encode(enc, train.clips(np.arange(8)))
same = model.eval().get_vision_features(enc.pixels(train.clips(np.arange(8))))
check("encoder: saved, loaded, and z_vis as the library's own call gives it", z.shape == (8, 36, 128) and torch.allclose(z, same, atol=1e-5), z.shape)
check("encoder: bigger pictures are cut to size, pooling makes fewer tokens",
      J.Encoder(model, 2)(torch.zeros(2, 2, 90, 120, 3, dtype=torch.uint8)).shape == (2, 9, 128))
n = 6
grid = torch.arange(36.).reshape(1, 36, 1).expand(1, 36, 128)
pooled = J.F.avg_pool2d(grid.unflatten(1, (-1, n, n)).flatten(0, 1).permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1).reshape(9, 128)[:, 0]
check("encoder: pooling joins neighbours", pooled[0] == (0 + 1 + 6 + 7) / 4 and pooled[1] == (2 + 3 + 8 + 9) / 4, pooled)
log = J.look(enc, train.clips(np.arange(8)))
check("inspect: shapes, norms, nothing trainable", log["shape"] == [8, 36, 128] and log["finite"] and log["trainable parameters"] == 0
      and log["token norm"]["mean"] > 0, log)

clip = train.clips(np.array([0, 1, len(eps[0]["q"])]))
check("examples: a clip is the step before and now, the first step twice", (clip[0, 0] == clip[0, 1]).all() and (clip[1, 0] == clip[0, 1]).all()
      and (clip[2, 0].numpy() == eps[1]["frames"][0]).all())
i = len(eps[0]["q"]) - 3
check("examples: the chunk ends with the episode", train.valid[i].tolist() == [1, 1, 1] + [0] * 7 and torch.equal(train.a[i, :3], train.actions[i:i + 3]))

teacher = J.copy.deepcopy(model.encoder)
x = enc.pixels(torch.from_numpy(toy.play(np.random.default_rng(0), 4, 10, 3)[0]))
see, want = J.mask(np.random.default_rng(3), 2, 6)
check("pretrain: every patch is seen or predicted, never both", sorted(see.tolist() + want.tolist()) == list(range(72)) and len(want) > 0)
seen = {}
hook = model.encoder.layer[0].register_forward_pre_hook(lambda m, i: seen.update(n=i[0].shape[1], x=i[0].detach().clone()))
J.jepa_loss(model, teacher, x, see, want)
first = seen["x"]
y = x.clone()
patch = want[0].item()
t0, r0, c0 = patch // 36, patch % 36 // 6, patch % 6
y[:, 2 * t0:2 * t0 + 2, :, 8 * r0:8 * r0 + 8, 8 * c0:8 * c0 + 8] += 5
J.jepa_loss(model, teacher, y, see, want)
hook.remove()
check("pretrain: hidden patches never reach the encoder", seen["n"] == len(see) and torch.equal(first, seen["x"]))
r = J.pretrain(D + "/small", 25, 16, 60, **quiet)
check("pretrain: the loss falls", r["loss"][1] < r["loss"][0], r)

raw = J.loudness(J.new_policy(enc, words, train, "act", 10), enc, train)
after = list(raw["after the adapters"].values())
check("adapters: inputs of different size come out equally loud", max(after) / min(after) < 1.1, raw)

before = J.fingerprint(enc.net)
for head in ("act", "flow"):
    p = J.new_policy(enc, words, train, head, 10)
    train.remember(enc, D + "/z.npy")
    start = J.error(p, train)["action error"]
    J.fit(p, train, 120, 32, 2e-3, 1e-3, **quiet)
    err = J.error(p, train)
    check("%s: learns the demonstrations" % head, err["action error"] < 0.8 * start and err["action error"] < err["action error of the mean action"], (start, err))
check("frozen: training leaves the encoder as it was", J.fingerprint(enc.net) == before == enc.id)

zz, e, m, qq, a, v = train.batch(np.arange(6))
p = J.new_policy(enc, words, train, "act", 10).eval()
wide = torch.cat([e, torch.full_like(e[:, :1], 99.)], 1), torch.cat([m, torch.zeros_like(m[:, :1])], 1)
check("policy: masked text tokens change nothing", torch.allclose(p.act(zz, e, m, qq), p.act(zz, *wide, qq), atol=1e-5))
moved = p.act(zz.flip(1), e, m, qq)
check("policy: it matters where a patch is", not torch.allclose(p.act(zz, e, m, qq), moved, atol=1e-4))
for d, args in (("vis", (zz + 1, e, m, qq)), ("txt", (zz, e + 1, m, qq)), ("q", (zz, e, m, qq + 1))):
    p = J.new_policy(enc, words, train, "act", 10, (d,)).eval()
    check("control: a policy without %s does not see it" % d, torch.equal(p.act(zz, e, m, qq), p.act(*args)))

p = J.new_policy(enc, words, train, "act", 10).eval()
J.save(D + "/policy.pt", p, result={"success": 0.1}, encoder=enc.id, encoder_name=D + "/encoder", pool=1, text=words.id, text_name="words")
p2, ck = J.load_policy(D + "/policy.pt")
check("policy: saved and loaded", torch.equal(p.act(zz, e, m, qq), p2.act(zz, e, m, qq)))


def stops(*args):
    try:
        J.main(list(args) + ["--out", D])
    except SystemExit as e:
        return str(e)
    return ""


check("order: no predictor and no LoRA before a policy that works", "10 %" in stops("predictor") and "10 %" in stops("lora"), stops("lora"))
check("a policy refuses another encoder", "not the encoder" in stops("agents", "--encoder", "random"), stops("agents", "--encoder", "random"))
r = J.agents(p, ck, enc, words, 1, think=0.0, realtime=False)
check("agents: tasks go through planner thread, contract and policy", r["messages"].get("accepted", 0) >= 1 and r["messages"].get("finished") and "rejected" not in r["messages"], r)

Server.reply = (200, {"task": TASKS[1], "sure": "high"})
r = J.follow(p, ck, enc, words, "the grass one", URL, realtime=False)
check("order: from the language model through the contract to the arm", r["task"] == TASKS[1] and r["state"] == "finished" and r["moved"], r)
for name, reply, state in (("unsure", (200, {"task": TASKS[1], "sure": "low"}), "rejected"), ("none", (200, {"task": "none", "sure": "high"}), None),
                           ("broken", (200, "?"), None)):
    Server.reply = reply
    r = J.follow(p, ck, enc, words, "do something", URL, realtime=False)
    check("order: the planner is %s, the arm does not move" % name, r.get("state") == state and not r["moved"], r)

net = J.Predictor(36, 6, 128, 2, 2, 4)
z0, c = torch.randn(2, 36, 128), torch.randn(2, 4, 2)
check("predictor: starts as \"nothing changes\"", torch.equal(net(z0, qq[:2], c)[0], z0))
hop = net.rollout(z0, qq[:2], torch.randn(2, 3, 4, 2))
check("predictor: a rollout feeds on its own predictions", len(hop) == 3 and hop[-1][0].shape == z0.shape and not torch.equal(hop[0][1], hop[1][1]))
r, state = J.predictor(enc, 60, 60, batch=16, **quiet)
check("predictor: learns something about what comes", all(x["predicted"] < x["nothing changes"] for x in r["error"]), r)

# what was taken over from jepa.cpp
two = train.clips(np.arange(8))
half, said = J.load_encoder(D + "/encoder"), []
check("half precision: used when the encoder sees the same", J.halve(half, two, said.append) and next(half.net.parameters()).dtype == torch.float16 and half(two).dtype == torch.float32
      and half.id == enc.id and J.distance(enc(two), half(two))[0] > J.COSINE and "on" in said[0], said)
loud = J.load_encoder(D + "/encoder")
with torch.no_grad():              # a value that half precision does not hold, and that a later step takes back
    loud.net.layer[0].mlp.fc1.weight.mul_(1e6)
    loud.net.layer[0].mlp.fc2.weight.mul_(1e-6)
was = loud(two)
check("half precision: refused when it would overflow, and the weights are as before", not J.halve(loud, two, said.append) and torch.equal(loud(two), was)
      and next(loud.net.parameters()).dtype == torch.float32 and "NOT" in said[-1], said)
check("half precision: a wrong scale is seen, which the cosine is blind to", J.distance(was, was * 1.2)[0] > 0.9999 and J.distance(was, was * 1.2)[1] > J.LARGEST)
check("half precision: NaN is seen", J.distance(was, was * float("nan")) == (-1.0, float("inf")))


class Small:
    """an encoder on a card that holds three clips"""
    asked = []

    def __call__(self, x):
        self.asked.append(len(x))
        if len(x) > 3:
            raise torch.cuda.OutOfMemoryError("full")
        return x[:, 0, 0, :1].float()


few = Small()
check("encode: a piece that does not fit is halved, nothing is lost or doubled", torch.equal(J.encode(few, two, 8), two[:, 0, 0, :1].float()) and few.asked == [8, 4, 2, 2, 2, 2], few.asked)
q8 = J.Steps(train.eps[:4], words, 5).remember(enc, D + "/z8.npy", "q8").z
want = J.encode(enc, J.Steps(train.eps[:4], words, 5).clips(np.arange(len(q8)))).numpy()
got, room = q8[np.arange(len(q8))], sum(os.path.getsize(f) for f in q8.files)
check("features in 8 bits: about half the room, and close", room < 0.55 * 2 * want.size and np.abs(got - want).max() < 0.02 * np.abs(want - want.mean((0, 1))).max(),
      (room / want.size, np.abs(got - want).max(), np.abs(want).max()))
check("features in 8 bits: read in any order", np.array_equal(q8[np.array([5, 1])], got[[5, 1]]))
odd = J.Kept(D + "/odd.npy", 2, 3, 40, torch.ones(40))
odd.put(0, torch.arange(240.).reshape(2, 3, 40))
check("features in 8 bits: a width that is no multiple of 32", np.abs(odd[np.arange(2)] - np.arange(240.).reshape(2, 3, 40)).max() < 1)
world = J.World(state, enc)
z1, q1 = torch.randn(1, 36, 128), torch.zeros(1, 2)


class Straight:                    # a world where an action moves z by its sum: the search has one right answer
    def rollout(self, z, q, chunks):
        return [(z + chunks.sum((1, 2))[:, None, :1], q)]


world.net, world.a = Straight(), [torch.zeros(2), torch.ones(2)]
found = world.search(z1, q1, z1 + 0.6)
check("plan: the search finds the actions that lead to the goal", found.shape == (12, 2) and abs(found[:, 0].sum() - 0.6) < 0.05 and found.abs().max() <= toy.STEP, found[:, 0].sum())
check("plan: the same seed, the same plan", torch.equal(found, world.search(z1, q1, z1 + 0.6)))
r = J.reach(J.World(state, enc), enc, 2, tries=8, best=2, rounds=1)
check("plan: runs in the closed loop", 0 <= r["success"] <= 1 and r["scenes"] == 2, r)

lo = J.add_lora(J.copy.deepcopy(enc))
clips = train.clips(np.arange(4))
check("LoRA: starts as \"no change\", only its own weights train", torch.allclose(lo(clips), enc(clips), atol=1e-6)
      and {k.rsplit(".", 1)[1] for k, w in lo.named_parameters() if w.requires_grad} == {"down", "up"})
frozen = {k: w.clone() for k, w in lo.state_dict().items() if not k.endswith((".down", ".up"))}
J.fit(p, train, 3, 16, 1e-3, 1e-3, lo, **quiet)
now = lo.state_dict()
check("LoRA: training changes the adapters and nothing else in the encoder", all(torch.equal(w, now[k]) for k, w in frozen.items())
      and not torch.allclose(lo(clips), enc(clips), atol=1e-6))

class Args:
    encoder, half, command = None, "on", "agents"


J.save(D + "/lora.pt", p, result={}, encoder=enc.id, encoder_name=D + "/encoder", pool=1, text=words.id, text_name="words", lora=J.lora_state(lo))
check("LoRA: saved with the policy and put back on the same encoder", torch.equal(J.matching(Args, J.load_policy(D + "/lora.pt")[1])[0](clips), lo(clips)))

os.mkdir(D + "/demos")
for n, ep in enumerate(eps[:3]):
    np.savez(D + "/demos/%d.npz" % n, **ep)
own = J.load_demos(D + "/demos")
check("own demonstrations: read back as written", all((own[0][k] == eps[0][k]).all() for k in ("frames", "q", "action")) and own[0]["text"] == eps[0]["text"])
np.savez(D + "/demos/bad.npz", **{**eps[0], "q": eps[0]["q"][:-1]})
try:
    J.load_demos(D + "/demos")
    said = ""
except SystemExit as e:
    said = str(e)
check("own demonstrations: a wrong shape is named", "bad.npz: q must be" in said, said)

try:                               # a real text encoder class, tiny and untrained
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import CLIPTextConfig, CLIPTextModel, PreTrainedTokenizerFast
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "touch": 1, "the": 2, "red": 3, "block": 4}, "[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]").save_pretrained(D + "/clip")
    CLIPTextModel(CLIPTextConfig(vocab_size=8, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
                                 max_position_embeddings=64)).save_pretrained(D + "/clip")
    hub = J.text_encoder(D + "/clip")
    e = hub("touch the red block")
    check("text: a CLIP text model from a folder", e.shape == (4, 16) and np.isfinite(e).all() and hub.id.startswith("clip"), e.shape)
except ImportError as e:
    print("[PASS] text encoder (skipped: %s)" % e)

train.z = None
tmp.cleanup()
sys.exit(0 if OK else 1)
