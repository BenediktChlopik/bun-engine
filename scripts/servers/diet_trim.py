"""Tool results are made shorter before the model reads them for the first time (issue #127 C): repeats and the middle go, lines with errors stay.

Everything here is a pure function of the text and the settings, with a limit in characters, never in learned tokens. The program keeps its whole chat and
sends it again with every request, so the same result comes out byte for byte the same each time, also after a restart: what the engine has read stays
read. Settings that change in the middle of a chat break that once. trim_body(keep=keys(...)) leaves results whole that already went to the model whole.

The original is not stored: it is in the request that the program sent, and original() gets it from there by the id in the note of the shortened result.

Three APIs: "chat" (/v1/chat/completions), "messages" (/v1/messages) and "responses" (/v1/responses)."""
import collections
import hashlib
import json
import math
import re

LIMIT = 8000  # characters of a tool result that go whole, and about what a longer one keeps. A guess: not measured
LEAST = 1000  # no smaller limit
HEAD, TAIL = 0.5, 0.3  # shares of the room for the beginning and the end; the rest is for lines with errors from the middle
CHUNK = 200  # a longer line is cut in pieces of this size, so that the middle of one long line can go too
ALIKE = 6  # so many lines in a row that differ in their numbers only become the first and the last
PARTS = {"chat": "text", "messages": "text", "responses": "input_text"}  # the type of a text part of a result
OUTPUTS = ("function_call_output", "custom_tool_call_output", "local_shell_call_output")
MARK = "[Shortened tool result "
NOTE = MARK + "%s: it had %d characters. Repeats and lines in the middle are left out, lines with errors stay. %s]\n"
AGAIN = "For what is missing, run the tool again for just that part."
RECALL = 'recall(result="{id}") gets all of it.'  # as "how", where the server answers recall
PARAMETER = {"result": {"type": "string", "description": "id of a shortened tool result; part for the further parts of a long one"}}  # for recall's parameters
ERROR = re.compile(r"(?:\b|_)(?:errors?|fail(?:s|ed|ure|ures|ing)?|fatal|panic(?:ked)?|traceback|denied|refused|not found|no such|undefined|segfault"
                   r"|segmentation fault|aborted|killed|timed out)(?![a-z])|\w(?:error|exception)\b|\bexit (?:code|status)[ :]+[1-9]|^E\s|\u2717|\u2718", re.I)
HINT = re.compile(r"\bwarn(?:ing)?s?\b|^\s*File \".*\", line \d+", re.I)  # kept when there is room after the errors
NUMBER = re.compile(r"\d+")

Unit = collections.namedtuple("Unit", "first last text")  # text of the result and the numbers of the original lines it stands for


def key_of(text):
    """the id of a result: from its text alone"""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:12]


# ---- one text

def lines_of(text):
    """the lines with their ends, cut at "\\n" only. Of a line that was written over with "\\r" (a progress bar) what a terminal would show"""
    out = []
    for line in re.findall(r"[^\n]*\n|[^\n]+$", text):
        bare = line.rstrip("\r\n")
        if "\r" in bare:
            line = bare.rsplit("\r", 1)[1] + line[len(bare):]
        out.append(line)
    return out


def runs(lines):
    """lines that follow each other and are the same, or differ in numbers only: as one and a count, or the first, a count and the last"""
    shapes = [NUMBER.sub("0", x) for x in lines]
    i = 0
    while i < len(lines):
        j = i + 1
        while j < len(lines) and shapes[j] == shapes[i]:
            j += 1
        run = lines[i:j]
        if len(run) >= 3 and run.count(run[0]) == len(run):
            yield Unit(i + 1, i + 1, run[0])
            yield Unit(i + 2, j, "[the line above %d more times]\n" % (len(run) - 1))
        elif len(run) >= ALIKE and not any(map(ERROR.search, run)):
            yield Unit(i + 1, i + 1, run[0])
            yield Unit(i + 2, j - 1, "[%d more lines like these, only numbers differ]\n" % (len(run) - 2))
            yield Unit(j, j, run[-1])
        else:
            for at, line in enumerate(run, i + 1):
                yield Unit(at, at, line)
        i = j


def units_of(text):
    """TEXT without its repeats, in units that can be left out one by one. A long line that was there twice already does not come a third time"""
    seen, out, gone = collections.Counter(), [], []

    def note():
        if gone:
            out.append(Unit(gone[0].first, gone[-1].last, "[%d lines left out that were above already]\n" % len(gone)))
            gone.clear()

    for unit in runs(lines_of(text)):
        bare = unit.text.strip()
        seen[bare] += 1
        if len(bare) >= 40 and seen[bare] > 2:
            gone.append(unit)
            continue
        note()
        out += [Unit(unit.first, unit.last, unit.text[i:i + CHUNK]) for i in range(0, len(unit.text), CHUNK)]
    note()
    return out


def choose(units, room):
    """the numbers of the units that stay: the beginning, the end, and from between them lines with errors with what stands around them"""
    keep, used = set(), 0
    for order, share in ((range(len(units)), HEAD), (range(len(units) - 1, -1, -1), TAIL)):
        part = 0
        for i in order:
            if i in keep or part + len(units[i].text) > room * share:
                break
            keep.add(i)
            part += len(units[i].text)
        used += part

    def add(i):
        nonlocal used
        cost = len(units[i].text) + (0 if i - 1 in keep or i + 1 in keep else 50)  # 50: the note of a new gap
        if 0 <= i < len(units) and i not in keep and used + cost <= room:
            keep.add(i)
            used += cost

    for pattern in (ERROR, HINT):
        hits = [i for i, u in enumerate(units) if i not in keep and pattern.search(u.text)]
        ends = [hits[k // 2] if k % 2 == 0 else hits[-1 - k // 2] for k in range(len(hits))]  # the first and the last ones first
        for i in ends:
            add(i)
        for i in ends:
            if i in keep:
                for near in (i + 1, i - 1, i + 2):
                    if 0 <= near < len(units):
                        add(near)
    return keep


def render(units, keep):
    """the kept units word for word, with a note where something is missing"""
    out, gap = [], []
    for i, unit in enumerate(units + [None]):
        if unit is not None and i not in keep:
            gap.append(unit)
            continue
        size = sum(len(u.text) for u in gap)
        if size > 80:
            if out and not out[-1].endswith("\n"):
                out.append("\n")
            where = "line %d" % gap[0].first if gap[0].first == gap[-1].last else "lines %d-%d" % (gap[0].first, gap[-1].last)
            out.append("[... %d characters left out, %s ...]\n" % (size, where))
        else:
            out += [u.text for u in gap]  # shorter than the note would be
        gap = []
        if unit is not None:
            out.append(unit.text)
    return "".join(out)


def trim_text(text, limit=LIMIT, how=AGAIN):
    """TEXT shortened to about LIMIT characters; TEXT itself where it is short, was shortened already or would win less than a tenth.
    how: what the note says about the rest, "{id}" in it is the result's id"""
    limit = max(limit, LEAST)
    if len(text) <= limit or text.startswith(MARK):
        return text
    key = key_of(text)
    head = NOTE % (key, len(text), how.replace("{id}", key))
    units = units_of(text)
    room = limit - len(head)
    body = render(units, set(range(len(units))) if sum(len(u.text) for u in units) <= room else choose(units, room))
    out = head + body
    return out if len(out) < 0.9 * len(text) else text


# ---- requests

def api_of(path):
    """which of the three APIs a path is, or None"""
    path = path.split("?")[0].rstrip("/")
    return next((api for end, api in (("/chat/completions", "chat"), ("/v1/messages", "messages"), ("/v1/responses", "responses")) if path.endswith(end)), None)


def texts_in(content):
    """the texts of a result's content: it is a text, or a list of parts"""
    if isinstance(content, str):
        return [content]
    return [p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)] if isinstance(content, list) else []


def with_texts(content, change):
    """content with change(text) for every text; content itself if none changes"""
    if isinstance(content, str):
        new = change(content)
        return content if new == content else new
    if not isinstance(content, list):
        return content
    out = []
    for p in content:
        new = change(p["text"]) if isinstance(p, dict) and isinstance(p.get("text"), str) else None
        out.append(p if new is None or new == p["text"] else dict(p, text=new))
    return content if all(a is b for a, b in zip(out, content)) else out


def names_of(items):
    """{id of a call: name of its tool} from all three APIs"""
    out = {}
    for m in items:
        if not isinstance(m, dict):
            continue
        for call in m.get("tool_calls") or []:
            out[call.get("id")] = (call.get("function") or {}).get("name")
        for block in m.get("content") if isinstance(m.get("content"), list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                out[block.get("id")] = block.get("name")
        if str(m.get("type")).endswith("_call"):
            out[m.get("call_id")] = m.get("name")
    return out


def each_result(body, api, change):
    """body with change(name of the tool, content) for the content of every tool result; body itself if none changes. What is not understood stays"""
    field = "input" if api == "responses" else "messages"
    items = body.get(field) if isinstance(body, dict) else None
    if api not in PARTS or not isinstance(items, list):
        return body
    names = names_of(items)

    def one(value, content_key, id_key):
        old = value.get(content_key)
        new = change(names.get(value.get(id_key)) or value.get("name"), old)
        return value if new is old else dict(value, **{content_key: new})

    out = []
    for m in items:
        if not isinstance(m, dict):
            out.append(m)
        elif api == "chat" and m.get("role") in ("tool", "function"):
            out.append(one(m, "content", "tool_call_id"))
        elif api == "responses" and m.get("type") in OUTPUTS:
            out.append(one(m, "output", "call_id"))
        elif api == "messages" and isinstance(m.get("content"), list):
            blocks = [one(b, "content", "tool_use_id") if isinstance(b, dict) and b.get("type") == "tool_result" else b for b in m["content"]]
            out.append(m if all(a is b for a, b in zip(blocks, m["content"])) else dict(m, content=blocks))
        else:
            out.append(m)
    return body if all(a is b for a, b in zip(out, items)) else dict(body, **{field: out})


def trim_body(body, api, limit=LIMIT, how=AGAIN, whole=("recall",), keep=()):
    """(the request with shortened tool results, {"results": how many, "saved": characters}). BODY is not changed; it comes back itself if nothing is.
    whole: tools whose results always go whole. keep: ids of results that go whole (keys()). Several texts of one result share the limit"""
    done = {"results": 0, "saved": 0}

    def change(name, content):
        if name in whole:
            return content
        total = sum(map(len, texts_in(content)))
        if total <= max(limit, LEAST):
            return content

        def shorten(text):
            if key_of(text) in keep:
                return text
            new = trim_text(text, math.ceil(limit * len(text) / total), how)
            done["saved"] += len(text) - len(new)
            return new

        new = with_texts(content, shorten)
        done["results"] += new is not content
        return new

    return each_result(body, api, change), done


def results(body, api):
    """[(id, name of the tool, text)] of every text of every tool result, as the program sent it"""
    out = []

    def see(name, content):
        out.extend((key_of(t), name, t) for t in texts_in(content))
        return content

    each_result(body, api, see)
    return out


def keys(body, api):
    """the ids of all results in a request: what a server that does not trim yet remembers for keep"""
    return {key for key, _, _ in results(body, api)}


def original(body, api, key, part=1, most=12000):
    """the text for the model that asks for a result: out of the request in hand, as the program sent it (not the shortened one), and out of nothing else"""
    text = next((t for k, _, t in results(body, api) if k == key), None)
    if text is None:
        return "There is no result %s in this chat. Run the tool again." % str(key)[:40]
    parts = max(1, math.ceil(len(text) / most))
    part = min(max(part, 1), parts)
    return "--- result %s, part %d of %d:\n%s" % (key, part, parts, text[(part - 1) * most:part * most])


def recalled(body, api, arguments, most=12000):
    """the answer to a call of recall that names a result, or None if it names none (the diet answers that call as before)"""
    try:
        asked = json.loads(arguments or "{}")
        key = asked.get("result")
        part = int(asked.get("part") or 1)
    except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        return None
    return original(body, api, str(key), part, most) if key else None
