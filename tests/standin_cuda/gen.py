"""CUDA source on stdin -> C++ for host.h on stdout: inline PTX to functions, shared-memory pointers to plain ones."""
import re, sys

src = sys.stdin.read()
src = re.sub(r"extern __shared__ (?:__align__\(\d+\) )?([\w ]+?) (\w+)\[\];", r"FKDYN(\1, \2);", src)
src = re.sub(r"unsigned (\w+) = \(unsigned\)__cvta_generic_to_shared\(", r"const char* \1 = (const char*)(", src)
src = src.replace("(unsigned)__cvta_generic_to_shared(", "(const char*)(")


def close(s, i):  # index after the parenthesis that closes the one at i
    depth, q = 0, False
    while True:
        c = s[i]
        if q:
            if c == "\\": i += 1
            elif c == '"': q = False
        elif c == '"': q = True
        elif c == "(": depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0: return i + 1
        i += 1


def split(s, sep):  # at depth 0, outside strings
    out, depth, q, cur, i = [], 0, False, "", 0
    while i < len(s):
        c = s[i]
        if q:
            if c == "\\": cur += c; i += 1; c = s[i]
            elif c == '"': q = False
        elif c == '"': q = True
        elif c in "([{": depth += 1
        elif c in ")]}": depth -= 1
        if c == sep and depth == 0 and not q: out.append(cur); cur = ""
        else: cur += c
        i += 1
    return out + [cur]


def stmt(body):
    if '"' not in body: return None
    parts = split(body, ":")
    text = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', parts[0]))
    ops = []
    for p in parts[1:3]:
        for o in split(p, ","):
            m = re.match(r'\s*"[^"]*"\s*\((.*)\)\s*$', o, re.S)
            if m: ops.append("(" + m.group(1) + ")")
    ins = text.split(" ")[0].rstrip(";")
    o = ops
    if ins == "" or ins.startswith("prefetch"): return "((void)0);"
    if ins == "cvt.f32.f16": return f"{o[0]} = fk_h2f({o[1]});"
    if ins == "cvt.rn.f16.f32": return f"{o[0]} = fk_f2h({o[1]});"
    if ins in ("ld.shared.b32", "ld.shared.u16"): return f"memcpy(&{o[0]}, {o[1]}, {4 if ins.endswith('32') else 2});"
    if ins == "ld.shared.v4.f32": return "{ float t_[4]; memcpy(t_, %s, 16); %s }" % (o[4], " ".join(f"{o[i]} = t_[{i}];" for i in range(4)))
    if ins.startswith("ldmatrix.sync.aligned.m8n8.x4"):
        return "{ unsigned t_[4]; fk_ldmatrix(t_, %s, %d); %s }" % (o[4], ".trans" in ins, " ".join(f"{o[i]} = t_[{i}];" for i in range(4)))
    op = {"fma.rn.f16x2": 0, "sub.rn.f16x2": 1, "mul.rn.f16x2": 2}.get(ins)
    if op is not None: return f"{o[0]} = fk_h2({o[1]}, {o[2]}, {o[3] if op == 0 else 0}, {op});"
    if ins == "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32":
        return "{ float t_[4] = {%s}; unsigned a_[2] = {%s}; fk_mma16808(t_, a_, %s); %s }" % (", ".join(o[:4]), ", ".join(o[4:6]), o[6], " ".join(f"{o[i]} = t_[{i}];" for i in range(4)))
    if ins == "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32":
        return "{ float t_[4] = {%s}; unsigned a_[4] = {%s}, b_[2] = {%s}; fk_mma16816(t_, a_, b_); %s }" % (", ".join(o[:4]), ", ".join(o[4:8]), ", ".join(o[8:10]), " ".join(f"{o[i]} = t_[{i}];" for i in range(4)))
    if ins == "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32":
        # the sums to add to: operands of their own, or the results themselves ("+r")
        return "{ int t_[2] = {%s}; fk_mma8816i(t_, %s, %s); %s }" % (", ".join(o[4:6] if len(o) > 5 else o[:2]), o[2], o[3], " ".join(f"{o[i]} = t_[{i}];" for i in range(2)))
    if ins.startswith("cp.async.") and ins.endswith(".shared.global"):  # the copy is done at once; a size of 0 zero-fills, as on the card
        return "fk_cp_async((void*)%s, (const void*)%s, %d, %s);" % (o[0], o[1], 16 if ".cg." in ins else 8, o[2])
    if ins in ("cp.async.commit_group", "cp.async.wait_group"): return "((void)0);"
    if ins in ("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32", "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"):
        na, nb = (2, 1) if "k16." in ins else (4, 2)
        a, b = o[4:4 + na], o[4 + na:4 + na + nb]
        add = [o[4 + na + nb]] * 4 if len(o) > 4 + na + nb else o[:4]  # "=r" sums start at a constant, "+r" at themselves
        return "{ int t_[4] = {%s}; unsigned a_[%d] = {%s}, b_[%d] = {%s}; fk_mma_s8<%d>(t_, a_, b_); %s }" % (
            ", ".join(add), na, ", ".join(a), nb, ", ".join(b), 8 * na, " ".join(f"{o[i]} = t_[{i}];" for i in range(4)))
    return 'fk_missing("%s");' % ins


out, i = [], 0
for m in re.finditer(r"\basm\s*(?:volatile)?\s*\(", src):
    if m.start() < i: continue
    e = close(src, m.end() - 1)
    s = stmt(src[m.end():e - 1])
    if s is None: continue
    while src[e] in " \n": e += 1
    assert src[e] == ";", src[m.start():e + 20]
    cont = " \\\n" * src[m.start():e].count("\\\n")
    out += [src[i:m.start()], s, cont]; i = e + 1
out.append(src[i:])
sys.stdout.write("".join(out))
