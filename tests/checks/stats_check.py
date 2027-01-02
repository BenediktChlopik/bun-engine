#!/usr/bin/env python3
"""Check of "bun-engine stats" (scripts/cli/cli_stats.py), the numbers of the web page "Statistics": every field of an engine's answer shows, a new one too, and
neither a key nor the text of a chat. Takes a second; no engine, no card."""
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts")
import script_folders  # noqa: E402,F401

import cli_stats as S  # noqa: E402

bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:900]))


answer = {"model": "/home/somebody/models/q.gguf", "busy": 1, "vram": [5, 6], "a_new_count": 7, "a_new_text": "LEAK1", "api_key": 123, "owner": 99,
          "slots": [{"id": 0, "prompt": "LEAK2", "tokens": [1, 2, 3], "messages": [{"content": "LEAK3"}]}], "chat_template": "LEAK4",
          "recent": [{"prompt_tokens": 100, "cached_tokens": 40, "completion_tokens": 20, "prefill_ms": 60, "decode_ms": 400, "finish": "stop", "api_key": 5}]}
recent = S.requests_of(answer)
got = S.rows({k: v for k, v in answer.items() if k != "recent"}, "/api/stats")
text = json.dumps([got, recent])
by = {r["id"]: r for r in got}
check("no free text of a chat or a template", "LEAK" not in text, text)
check("no key, no owner", not {"api_key", "owner"} & set(by) and "api_key" not in recent[0])
check("a new number shows by itself, a new text by its name only", by["a_new_count"]["value"] == 7 and by["a_new_text"]["value"] == "(text, not shown)")
check("a model file stands without its folder", by["model"]["value"] == "q.gguf")
check("card memory: in use and in total, with a unit", (by["vram.0"]["value"], by["vram.1"]["value"], by["vram.0"]["unit"]) == (5, 6, "B"))
check("token numbers of a prompt are only counted", by["slots.0.tokens"]["value"] == "3 entries")
check("the speeds of a request are computed from its figures", (recent[0]["read_tok_s"], recent[0]["write_tok_s"]) == (1000.0, 50.0))
p = S.prometheus('# HELP strata_requests_total Chat requests answered.\nstrata_requests_total 12\nllamacpp:x_seconds 1.5\nstrata_model_info{model="a",api_key="LEAK"} 1\n')
check("Prometheus lines with help text and unit, no labels but the model", [r["value"] for r in p] == [12, 1.5, 1] and p[1]["unit"] == "s" and "LEAK" not in json.dumps(p), p)
check("a server that does not answer is said so, without figures", S.source(("x", "x", "http://127.0.0.1:1", ("/health",))) ["state"] == "no answer")

sys.exit("%d failed" % bad if bad else 0)
