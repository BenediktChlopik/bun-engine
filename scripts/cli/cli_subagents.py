"""bin/bun-engine subagents [connect] | mcp: sub-agents on the model of this PC for another program, in the style of Claude's own, as an MCP server.

"mcp" is the server, on stdin and stdout; programs start it, not you. It opens no port. A sub-agent is a chat with an agent profile of the cluster (or a
model of it): it gets the task and answers. It has NO tools of its own for files or commands. The cluster has to run ("start pool")."""
import concurrent.futures
import http.client
import json
import sys
import threading
import time
import urllib.error
import urllib.request

from cli_base import die, ROOT, say
from cli_table import arg, command, opt

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
AT_ONCE = 4  # sub-agents that run at the same time; the others wait
KEPT = 50  # finished sub-agents that can still be asked again
AGAIN = (429, 500, 502, 503, 504)  # the cluster is busy or away: asked again, without end
PAUSE = 60  # seconds between two tries at most, unless the cluster asks for more
SYSTEM = ("You are a sub-agent and work on one task. You cannot read files or run commands: what you need is in the task. "
          "Answer with the result itself, and say what you could not find out.")
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TEXT = {"type": "string"}


def tool(name, does, needed, /, **fields):
    return {"name": name, "description": does, "inputSchema": {"type": "object", "properties": fields, "required": needed}}


def tools(types):
    return [
        tool("Agent", "Starts a sub-agent on a task and returns its answer. It knows nothing of your chat and reads no files: put everything into prompt. "
             "Several calls run at the same time. Types: " + "; ".join("%s (%s)" % t for t in types), ["description", "prompt"],
             description={**TEXT, "description": "3 to 5 words"}, prompt={**TEXT, "description": "the task, complete"},
             subagent_type={"type": "string", "enum": [n for n, _ in types]},
             run_in_background={"type": "boolean", "description": "return at once; read it with TaskOutput"}),
        tool("SendMessage", "Asks a finished sub-agent more; it remembers its task and answer.", ["to", "message"], to=TEXT, message=TEXT),
        tool("TaskOutput", "The answer of a sub-agent, or that it still runs. block: wait for it.", ["task_id"], task_id=TEXT, block={"type": "boolean"}),
        tool("TaskStop", "Stops a running sub-agent.", ["task_id"], task_id=TEXT),
    ]


class Task:
    def __init__(self, ident, kind, messages):
        self.id, self.kind, self.messages = ident, kind, messages
        self.state, self.text, self.stop, self.future = "running", "", False, None
        self.used = 0  # tokens of the chat after its last answer, as the engine counts them


def chat(url, key, body, task):
    """the answer. A busy or absent cluster is asked again until it answers or the agent is stopped"""
    wait = 2
    while not task.stop:
        pause = wait
        try:
            return once(url, key, body, task)
        except urllib.error.HTTPError as e:
            if e.code not in AGAIN:
                raise
            asked = e.headers.get("Retry-After", "")
            pause = int(asked) if asked.isdigit() else wait
        except (OSError, http.client.HTTPException):
            pass
        until = time.monotonic() + pause
        while not task.stop and time.monotonic() < until:
            time.sleep(min(0.5, pause))
        wait = min(wait * 2, PAUSE)
    return ""


def once(url, key, body, task):
    """one try, piece by piece, so that it can be stopped: closing the connection ends it at the engine"""
    head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}
    out = []
    with LOCAL.open(urllib.request.Request(url, json.dumps(dict(body, stream=True, stream_options={"include_usage": True})).encode(), head), timeout=None) as r:
        for line in r:
            if task.stop:
                break
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            got = json.loads(line[5:])
            if got.get("error"):
                raise ValueError(str(got["error"])[:300])
            task.used = (got.get("usage") or {}).get("total_tokens") or task.used
            for choice in got.get("choices") or []:
                out.append((choice.get("delta") or {}).get("content") or "")
    return "".join(out)


class Agents:
    def __init__(self, types, address, key_of):
        """types: [(name, what it is)], the first is used without subagent_type; address(name) -> URL of its chat; key_of(name) -> key or None"""
        self.types, self.address, self.key_of = types, address, key_of
        self.tasks, self.count, self.lock = {}, 0, threading.Lock()
        self.pool = concurrent.futures.ThreadPoolExecutor(AT_ONCE)

    def run(self, task):
        try:
            text = chat(self.address(task.kind), self.key_of(task.kind), {"model": task.kind, "messages": task.messages}, task)
            task.messages.append({"role": "assistant", "content": text})
            task.text, task.state = text, "stopped" if task.stop else "done"
        except urllib.error.HTTPError as e:
            task.text, task.state = "the cluster answers %d: %s" % (e.code, e.read(300).decode(errors="replace").strip()), "failed"
        except (OSError, ValueError) as e:
            task.text, task.state = "no answer from the cluster (does it run? bin/bun-engine start pool): %s" % e, "failed"
        except Exception as e:  # a call is always answered, whatever the cluster sent
            task.text, task.state = "the answer could not be read (%s)" % type(e).__name__, "failed"

    def start(self, task):
        task.state, task.stop = "running", False
        task.future = self.pool.submit(self.run, task)

    def report(self, task, wait):
        if wait:
            task.future.result()
        if task.state == "running":
            return "agent %s still runs: TaskOutput with block, or TaskStop" % task.id, False
        used = ", context %d tokens" % task.used if task.used else ""
        return "agent %s (%s), %s%s:\n%s" % (task.id, task.kind, task.state, used, task.text), task.state == "failed"

    def call(self, name, given):
        """-> (text, whether it is an error)"""
        text = lambda k: given[k] if isinstance(given.get(k), str) and given[k].strip() else None
        if name == "Agent":
            kind = text("subagent_type") or self.types[0][0]
            if not text("prompt") or kind not in [n for n, _ in self.types]:
                return "Agent wants prompt, and a subagent_type of: " + ", ".join(n for n, _ in self.types), True
            with self.lock:
                self.count += 1
                task = Task("a%d" % self.count, kind, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text("prompt")}])
                self.tasks[task.id] = task
                for old in [t for t in self.tasks.values() if t.state != "running"][:max(0, len(self.tasks) - KEPT)]:
                    del self.tasks[old.id]
            self.start(task)
            return self.report(task, not given.get("run_in_background"))
        if name not in ("SendMessage", "TaskOutput", "TaskStop"):
            return "there is no tool " + str(name), True
        task = self.tasks.get(text("to" if name == "SendMessage" else "task_id"))
        if not task:
            return "no such agent", True
        if name == "TaskStop":
            task.stop = True
            return "agent %s is told to stop: it does at its next piece of text" % task.id, False
        if name == "TaskOutput":
            return self.report(task, bool(given.get("block")))
        with self.lock:
            if task.state == "running" or not text("message"):
                return "SendMessage wants a message, and an agent that has finished", True
            task.messages.append({"role": "user", "content": text("message")})
            self.start(task)
        return self.report(task, True)


def reply(message, agents):
    """the answer to one message of the protocol, or None for one that wants none"""
    if not isinstance(message, dict) or "method" not in message or "id" not in message:
        return None
    method, params = message["method"], message.get("params") or {}
    result = error = None
    if method == "initialize":
        wanted = params.get("protocolVersion")
        result = {"protocolVersion": wanted if wanted in VERSIONS else VERSIONS[0], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "bun-engine-subagents", "version": "1.0.0"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": tools(agents.types)}
    elif method == "tools/call" and isinstance(params.get("arguments", {}), dict):
        text, failed = agents.call(params.get("name"), params.get("arguments") or {})
        result = {"content": [{"type": "text", "text": text}], "isError": failed}
    else:
        error = {"code": -32601, "message": "unknown method"}
    return {"jsonrpc": "2.0", "id": message["id"], **({"error": error} if error else {"result": result})}


def serve(agents, lines=None, out=None):
    """each request in a thread of its own, so that several sub-agents run at once"""
    out, write, running = out or sys.stdout, threading.Lock(), []

    def answer(message):
        got = reply(message, agents)
        if got:
            with write:
                out.write(json.dumps(got) + "\n")
                out.flush()
    for line in lines or sys.stdin:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        running.append(threading.Thread(target=answer, args=(message,)))
        running[-1].start()
        running = [t for t in running if t.is_alive()]
    for t in running:
        t.join()


def of_cluster(user):
    """Agents over the profiles and models of the pool file. user: also that person's profiles, with their key"""
    from cli_pool import config, pools_module, url_of
    cfg, keys = config(), pools_module().users.load_keys()
    root, profiles = url_of(cfg), {n: a for n, a in cfg.get("agents", {}).items() if a.get("user", "") in ("", user)}
    models = sorted(cfg["pools"], key=lambda n: n != "qwen")  # qwen first: it is what an Agent without a type gets
    types = [(n, "the model itself") for n in models] + [(n, "agent profile on %s" % a.get("model", "?")) for n, a in sorted(profiles.items())]
    if not types:
        die("the pool file has no model: bin/bun-engine cluster mode bundled")
    key = next((k for k, n in keys.items() if n == user), None) if user else next(iter(keys), None)
    if user and keys and not key:
        die("no key saved for %s: bin/bun-engine cluster key %s" % (user, user))
    return Agents(types, lambda n: root + ("/agents/%s" % n if n in profiles else "") + "/v1/chat/completions", lambda n: key)


@command("subagents", "sub-agents on this PC's model for another program (Claude Code, opencode), as an MCP server: connect | mcp",
         args=[arg("WHAT", hint="connect", required=False)], options=[opt("user", "NAME", "Also this person's agent profiles")], web=False)
def subagents(names, got, extra):
    what, user = (names or ["connect"])[0], got.get("user", "")
    if what == "mcp":
        return serve(of_cluster(user))
    if what != "connect":
        die("subagents connect | mcp")
    run = [ROOT + "/bin/bun-engine", "subagents", "mcp"] + (["--user", user] if user else [])
    say("Claude Code, on this PC:\n  claude mcp add subagents -- %s" % " ".join(run))
    say("Claude Code on a PC in another network (SSH with a key, no password prompt):\n  claude mcp add subagents -- ssh USER@SERVER %s" % " ".join(run))
    say("Any other program, as its MCP configuration:\n" + json.dumps({"mcpServers": {"subagents": {"command": run[0], "args": run[1:]}}}, indent=2))
    say("In place of another sub-agent server: remove that one from the program, add this one. Tools: Agent, SendMessage, TaskOutput, TaskStop.")
