#!/usr/bin/env python3
"""scripts/launchers/strata_lookup.py without a model and GPU: are recorded sessions read as requests, and, with a checkout of Strata, does the patched
drafter find text from outside the request?

  lookup_check.py                 reading of sessions
  lookup_check.py --strata DIR    also: patches/strata on the commit of third_party/strata out of DIR (a git checkout that has it), its CPU
                                  build (some minutes) and a replay
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import strata_lookup as L  # noqa: E402

CODE = "def checkout_total(basket, vouchers, tax_rate):\n    subtotal = sum(item.price * item.count for item in basket)\n" * 3


def byte_tokenizer(folder):
    """vocab.json and merges.txt with one token per byte, in the alphabet Strata's codec reads"""
    os.makedirs(folder)
    kept = [b for b in range(256) if 0x21 <= b <= 0x7E or 0xA1 <= b <= 0xAC or b >= 0xAE]
    chars = dict((b, chr(b)) for b in kept)
    for n, b in enumerate(b for b in range(256) if b not in chars):
        chars[b] = chr(256 + n)
    json.dump({chars[b]: b for b in range(256)}, open(folder + "/vocab.json", "w"), ensure_ascii=False)
    open(folder + "/merges.txt", "w").write("#version: 0.2\n")


def main():
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok = ok and good
        print("[%s] %s%s" % ("PASS" if good else "FAIL", name, "" if good else "\n" + str(detail)))

    with tempfile.TemporaryDirectory() as d:
        claude = [{"type": "summary", "summary": "x"},
                  {"message": {"role": "user", "content": "rename it"}},
                  {"message": {"role": "assistant", "id": "m1", "content": [{"type": "thinking", "thinking": "look"}]}},
                  {"message": {"role": "assistant", "id": "m1", "content": [{"type": "tool_use", "name": "read", "input": {"path": "a.py", "lines": 3}}]}},
                  {"message": {"role": "user", "content": [{"type": "tool_result", "content": [{"type": "text", "text": "the file"}]}]}},
                  {"isSidechain": True, "message": {"role": "assistant", "id": "s", "content": "not mine"}},
                  {"message": {"role": "assistant", "id": "m2", "content": "done"}}]
        open(d + "/claude.jsonl", "w").write("\n".join(map(json.dumps, claude)))
        got = L.requests(L.messages(d + "/claude.jsonl"))
        call = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n<parameter=lines>\n3\n</parameter>\n</function>\n</tool_call>"
        check("a Claude Code transcript: blocks of one reply together, calls as Qwen writes them", got == [
            (1, "<|im_start|>user\nrename it<|im_end|>\n<|im_start|>assistant\n", "<think>\nlook\n</think>\n" + call + "<|im_end|>\n"),
            (0, "<|im_start|>user\n<tool_response>\nthe file\n</tool_response><|im_end|>\n<|im_start|>assistant\n", "done<|im_end|>\n")], got)
        chat = {"messages": [{"role": "system", "content": "s"}, {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "read", "arguments": '{"path": "a.py"}'}}]},
                             {"role": "tool", "content": "text of a.py"}, {"role": "assistant", "content": "ok"}]}
        json.dump(chat, open(d + "/chat.json", "w"))
        got = L.requests(L.messages(d + "/chat.json"))
        check("chat messages with tool calls", len(got) == 2 and "<function=read>\n<parameter=path>\na.py" in got[0][2] and "<tool_response>\ntext of a.py" in got[1][1], got)

        if "--strata" in sys.argv:
            source = os.path.abspath(sys.argv[sys.argv.index("--strata") + 1])
            byte_tokenizer(d + "/tok")
            os.makedirs(d + "/proj")
            open(d + "/proj/shop.py", "w").write(CODE)
            session = [{"role": "user", "content": "write the function"}, {"role": "assistant", "content": "Here it is:\n" + CODE},
                       {"role": "user", "content": "say the first answer again"}, {"role": "assistant", "content": "Here it is:\n" + CODE}]
            json.dump(session, open(d + "/session.json", "w"))
            env = dict(os.environ, STRATA_DIR=d + "/strata", STRATA_URL="file://" + source, BUN_ENGINE_SYNC="0", PYTHONDONTWRITEBYTECODE="1")
            r = subprocess.run([sys.executable, ROOT + "/scripts/launchers/strata.py", "lookup", "replay", d + "/session.json", "--lookup", d + "/proj",
                                "--tokenizer", d + "/tok"], env=env, capture_output=True, text=True)
            steps = [int(x[24:].split()[0]) for x in r.stdout.splitlines() if x.startswith(("Strata's own lookup", "with the draft store"))]
            check("the patch applies, builds and replays", r.returncode == 0 and len(steps) == 2, r.stdout[-3000:] + r.stderr[-3000:])
            check("the project's file is drafted from: fewer steps", len(steps) == 2 and steps[1] < steps[0], r.stdout[-1500:])
            unit = d + "/strata/lookup/build-replay/draft_store_test"
            u = subprocess.run([unit], capture_output=True, text=True) if os.path.exists(unit) else None
            check("the store's own tests", u is not None and u.returncode == 0 and "OK" in u.stdout, u and u.stdout + u.stderr)
    print("[%s] lookup" % ("PASS" if ok else "FAIL"))
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
