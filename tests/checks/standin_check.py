#!/usr/bin/env python3
"""tests/standin_cuda/run.py with a stand-in for the engine: the modes that compare two runs have to fail when the runs differ, and "warm" has to know
the order of patch 62 from the one before it. No engine, compiler or model needed."""
import contextlib
import io
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + "/../standin_cuda")
import run  # noqa: E402

ok = True


def check(name, good, note=""):
    global ok
    ok = ok and bool(good)
    print("%s %s%s" % ("ok  " if good else "FAIL", name, "" if good else "\n     " + str(note)))


def engine(differs, trace=lambda env: "same", asked=()):
    """in place of run.server: answers "other" where differs(env) holds, else "same"; writes the drafts it traced and, for "warm", what was asked for"""
    @contextlib.contextmanager
    def server(program, model, env, options, name, *more, **also):
        with open("%s/%s.log" % (run.OUT, name), "w") as f:
            f.write("dflash-trace %s\n" % trace(env))
        if "FK_WARM_LOG" in env:
            with open(env["FK_WARM_LOG"], "w") as f:
                f.write("".join("7 %d 4096\n" % at for at in asked))

        def send(path, body=None):
            message = {"content": "other" if differs(env) else "same"}
            return {"choices": [{"message": message}], "timings": {"prompt_n": 5, "cache_n": 1, "predicted_n": 2}}

        send.port = 1
        yield send
    return server


def code(mode, fake, env=()):
    """(whether the mode failed, what it said)"""
    run.server, said = fake, io.StringIO()
    with contextlib.redirect_stdout(said):
        try:
            mode("engine", "model", dict(env), [])
        except SystemExit as e:
            return bool(e.code), said.getvalue()
    return False, said.getvalue()


def main():
    clock = iter(range(10 ** 9))
    run.time = types.SimpleNamespace(sleep=lambda s: None, time=lambda: next(clock))  # no waiting here
    web = types.SimpleNamespace(Request=lambda *a: None, ProxyHandler=lambda *a: None,
                                build_opener=lambda *a: types.SimpleNamespace(open=lambda *a, **k: io.BytesIO(b"end")))
    run.urllib = types.SimpleNamespace(request=web)
    with tempfile.TemporaryDirectory() as d:
        run.OUT = d
        for made in ("dflash-tiny.gguf", "warm.so"):  # newer than their sources, so nothing is built
            open(d + "/" + made, "w").close()
        never = lambda env: False
        for name, other in (("restart", lambda env: "STRATA_SHELF" in env), ("rest", lambda env: "STRATA_REST" in env),
                            ("cycles", lambda env: env.get("STRATA_LOOP_GUARD", "").startswith("log")), ("drafts", lambda env: "STRATA_DFLASH_WINDOW" in env)):
            same, differ = code(getattr(run, name), engine(never)), code(getattr(run, name), engine(other))
            check("%s: passes with the same answers, fails with another one" % name, not same[0] and differ[0], (same, differ))
        drafts = code(run.drafts, engine(never, lambda env: "else" if "STRATA_DFLASH_WINDOW" in env else "same"))
        check("drafts: fails too with the same replies and other drafts", drafts[0], drafts[1])

        # 8 layers of 16 experts in the file, layer after layer. Patch 62: the choice (one of each layer in turn) in quarters, each sorted
        chosen = [1000 * layer + expert for expert in range(16) for layer in range(8)]
        quarters = [at for i in range(0, 128, 32) for at in sorted(chosen[i:i + 32])]
        for name, order, fails in (("the order of patch 62", quarters, False), ("one of each layer in turn, as before it", chosen, True),
                                   ("all of it sorted, the most used lost", sorted(chosen), True), ("too few to tell", quarters[:32], True), ("nothing", [], True)):
            got = code(run.warm, engine(never, asked=order))
            check("warm: %s %s" % (name, "fails" if fails else "passes"), got[0] == fails, got[1])
        got = code(run.warm, engine(lambda env: "STRATA_WARM" in env, asked=quarters))
        check("warm: another answer with STRATA_WARM fails", got[0] and "ANOTHER ANSWER" in got[1], got[1])
    print("[%s] standin" % ("PASS" if ok else "FAIL"))
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
