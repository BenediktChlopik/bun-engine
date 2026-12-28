"""The planner: a language model on a bun-engine server turns a free order into one of the tasks the policy knows. Standard library only.

  bin/bun-engine start rusting            Qwen4 on RustingStrata, http://127.0.0.1:8080/v1
  python3 research_notes/jepa_vla/planner.py "bring the arm to what has the colour of grass"

The answer is bound to a JSON schema (`response_format`), so the model can only pick from the list or say "none"; it is checked here again.
It never gives motor commands. Any server with /v1/chat/completions and JSON schemas will do; the list and the wording come from toy.py.
"""
import http.client
import json
import sys
import urllib.request

URL = "http://127.0.0.1:8080/v1"
SURE = {"high": 0.9, "medium": 0.6, "low": 0.2}     # the model's own word for it, not a measured probability
RULES = ("You plan for a robot arm that knows only the tasks in this list:\n%s\nPick the one task that the order asks for. The order may be in "
         "any language and may describe a thing without naming it. If no task fits, or more than one does, the task is \"none\". "
         "\"sure\" says how sure you are. Answer with JSON only.")


class PlannerError(RuntimeError):
    """no usable answer: the arm gets no task"""


def request(order, tasks):
    schema = {"type": "object", "additionalProperties": False, "required": ["task", "sure"],
              "properties": {"task": {"enum": [*tasks, "none"]}, "sure": {"enum": list(SURE)}}}
    return {"messages": [{"role": "system", "content": RULES % "\n".join("- " + t for t in tasks)}, {"role": "user", "content": order}],
            "temperature": 0, "max_tokens": 64, "stream": False, "reasoning_effort": "none",
            "response_format": {"type": "json_schema", "json_schema": {"name": "task", "strict": True, "schema": schema}}}


def plan(order, tasks, url=URL, timeout=120):
    """-> (task or None, confidence); PlannerError when the server cannot be reached or answers something else"""
    if not url.startswith(("http://", "https://")):
        raise PlannerError("not an address of a server: %s" % url)
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(request(order, tasks)).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            got = json.loads(json.loads(r.read(1 << 20))["choices"][0]["message"]["content"])
        task, sure = got["task"], got["sure"]
    except (OSError, http.client.HTTPException) as e:
        raise PlannerError("no answer from %s: %s" % (url, e))
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise PlannerError("the answer is not the JSON that was asked for (%s)" % type(e).__name__)
    if not isinstance(task, str) or not isinstance(sure, str) or task not in [*tasks, "none"] or sure not in SURE:
        raise PlannerError("the answer names an unknown task: %r" % (got,))
    return None if task == "none" else task, SURE[sure]


if __name__ == "__main__":
    import toy
    if not 2 <= len(sys.argv) <= 3:
        sys.exit(__doc__)
    try:
        print("task: %s, confidence %.1f" % plan(sys.argv[1], [toy.PHRASES[0] % c for c in toy.COLORS], *sys.argv[2:]))
    except PlannerError as e:
        sys.exit("planner: %s" % e)
