"""split.py PLAN.py [--write]: cut one Python file into modules. Every statement keeps its text; each module gets the imports it needs.
Without --write it only shows the sizes, what each part needs from the others, and what is in the way ("PROBLEM").

It was written for bin/bun-engine (plan_cli.py is the plan that was used). What it does not see: names that a test or another script replaces
in a module (module.name = ...), and what is read from a module by getattr or through __doc__. Look for those by hand before you cut.

A plan is a Python file with:
  SOURCE    the file to cut            OUT   the folder for the modules
  MODULES   [(name, docstring, first line of its part of SOURCE or None), ...] in the order of their layers
  MOVE      {top-level name: module}   what goes elsewhere than its line says
  DROP      [top-level names]          statements that the plan writes by hand
  HEAD      {module: text}             put after the docstring and the imports of the standard library
  TAIL      {module: text}
  STDLIB    names that are modules of the standard library in SOURCE
  KEEP      the last line of SOURCE that is cut (after it: written by hand)
"""
import ast, importlib.util, os, re, sys, textwrap

spec = importlib.util.spec_from_file_location('deps', os.path.dirname(os.path.abspath(__file__)) + '/deps.py')
deps = importlib.util.module_from_spec(spec); spec.loader.exec_module(deps)


def read_plan(path):
    spec = importlib.util.spec_from_file_location('plan', path)
    plan = importlib.util.module_from_spec(spec); spec.loader.exec_module(plan)
    return plan


def cut(plan, write=True, quiet=False):
    src = open(plan.SOURCE).read()
    lines = src.split('\n')
    stmts, defined = deps.analyse(src)
    order = [m[0] for m in plan.MODULES]
    drop = set(getattr(plan, 'DROP', ()))

    def line_of(anchor):
        """a line number, or the name of a statement: its first line, with the comment and the section header above it"""
        if not isinstance(anchor, str):
            return anchor
        s = stmts[defined[anchor]]
        line = s['first'] - 1
        while line >= 1 and lines[line - 1].startswith('#'):
            line -= 1
        if line >= 2 and not lines[line - 1].strip() and lines[line - 2].startswith('#'):  # a header block, then a blank line
            k = line - 1
            while k >= 1 and lines[k - 1].startswith('#'):
                k -= 1
            if lines[k].startswith('# ----'):
                line = k
        return line + 1

    starts = [(m[0], line_of(m[2])) for m in plan.MODULES if m[2]]
    last = getattr(plan, 'KEEP', len(lines))
    last_line = stmts[defined[last]]['last'] if isinstance(last, str) else last
    first_line = min(s for _, s in starts)

    def by_line(line):
        got = None
        for name, first in starts:
            if line >= first:
                got = name
        return got

    # the text of each statement: its lines, the comment right above it, and the blank lines before that
    headers = {}  # line of a "# ----" block: its lines
    prev_end = 0
    for i, s in enumerate(stmts):
        gap = lines[prev_end:s['first'] - 1]
        attached = []
        while gap and gap[-1].startswith('#'):
            attached.insert(0, gap.pop())
        if attached and attached[0].startswith('# ----'):
            headers[s['first'] - len(attached)] = attached
            attached = []
        # header blocks further up in the gap (followed by a blank line)
        j = 0
        while j < len(gap):
            if gap[j].startswith('# ----'):
                k = j
                while k < len(gap) and gap[k].startswith('#'):
                    k += 1
                headers[prev_end + j + 1] = gap[j:k]
                j = k
            else:
                if gap[j].strip():
                    s.setdefault('loose', []).append(gap[j])
                j += 1
        s['blank'] = sum(1 for g in gap if not g.strip())
        s['comment'] = attached
        s['text'] = lines[s['first'] - 1:s['last']]
        s['index'] = i
        s['name'] = s['defines'][0] if s['defines'] else None
        prev_end = s['last']
    loose = [(s['first'], l) for s in stmts for l in s.get('loose', [])]
    if loose and not quiet:
        print('comments not attached to a statement:', loose[:5])

    # where each statement goes
    for s in stmts:
        moved = [plan.MOVE[d] for d in s['defines'] if d in plan.MOVE]
        if any(d in drop for d in s['defines']) or s['first'] > last_line:
            s['module'] = None
        elif moved:
            s['module'] = moved[0]
        elif s['first'] < first_line:
            s['module'] = None
        else:
            s['module'] = by_line(s['first'])
    where = {}
    for name, i in defined.items():
        where[name] = stmts[i]['module']
    stdlib = set(plan.STDLIB)
    given = getattr(plan, 'GIVEN', {})  # {name: module} for names the hand-written heads define

    need = {m: {} for m in order}      # module: {other module: names}
    lib = {m: set() for m in order}
    unknown = {m: set() for m in order}
    for s in stmts:
        m = s['module']
        if not m:
            continue
        for u in s['uses']:
            if u in stdlib:
                lib[m].add(u)
            elif u in given:
                if given[u] != m:
                    need[m].setdefault(given[u], set()).add(u)
            elif where.get(u) is None:
                unknown[m].add(u)
            elif where[u] != m:
                need[m].setdefault(where[u], set()).add(u)
    problems = []
    for m in order:
        if unknown[m]:
            problems.append('%s uses names that no module has: %s' % (m, ' '.join(sorted(unknown[m]))))
        for other in need[m]:
            if order.index(other) > order.index(m):
                users = sorted({(s['name'] or 'line %d' % s['first']) + '->' + u for s in stmts if s['module'] == m for u in s['uses'] if (given.get(u) or where.get(u)) == other})
                problems.append('%s needs %s, which comes later: %s' % (m, other, ' '.join(users)))
    section_of = sorted(headers)

    out = {}
    for name, doc, _ in plan.MODULES:
        mine = [s for s in stmts if s['module'] == name]
        body = []
        prev = None
        done_headers = set()
        for s in mine:
            head = [h for h in section_of if h <= s['first'] and h not in done_headers and by_line(h) == name and (prev is None or h > prev['last'])]
            head = head[-1:] if head else []
            is_def = isinstance(s['node'], (ast.FunctionDef, ast.ClassDef))
            if prev is None:
                blank = 0
            elif prev['index'] + 1 == s['index'] and not head:
                blank = s['blank']
            else:
                blank = 2 if (is_def or isinstance(prev['node'], (ast.FunctionDef, ast.ClassDef)) or head) else 1
            body += [''] * min(blank, 2)
            for h in head:
                done_headers.add(h)
                if prev is not None:
                    body += headers[h] + ['']
            body += s['comment'] + s['text']
            prev = s
        text = '\n'.join(body)
        imports = []
        libs = sorted(lib[name] - {'urllib'})
        if 'urllib' in lib[name]:
            for sub in ('error', 'parse', 'request'):
                if re.search(r'\burllib\.%s\b' % sub, text + getattr(plan, 'HEAD', {}).get(name, '')):
                    libs.append('urllib.' + sub)
        for extra in getattr(plan, 'LIB', {}).get(name, ()):
            if extra not in libs:
                libs.append(extra)
        local = [l for l in libs if l in getattr(plan, 'LOCAL', ())]
        imports += ['import %s' % l for l in sorted(libs) if l not in local]
        own = ['import %s' % l for l in sorted(local)]
        for other in order:
            names = sorted(need[name].get(other, ()), key=lambda n: (n.lower(), n))
            if names:
                line = 'from %s import %s' % (other, ', '.join(names))
                if len(line) > 150:
                    line = 'from %s import (\n    %s)' % (other, '\n'.join(textwrap.wrap(', '.join(names), 140, subsequent_indent='    ')))
                own.append(line)
        parts = ['"""%s"""' % doc]
        if imports:
            parts.append('\n'.join(imports))
        head = getattr(plan, 'HEAD', {}).get(name)
        if head:
            parts.append(head.strip('\n'))
        if own:
            parts.append('\n'.join(own))
        top = '\n\n'.join(parts)
        first_def = mine and isinstance(mine[0]['node'], (ast.FunctionDef, ast.ClassDef))
        whole = top + ('\n\n\n' if first_def else '\n\n') + text + '\n'
        tail = getattr(plan, 'TAIL', {}).get(name)
        if tail:
            whole = whole.rstrip('\n') + '\n\n\n' + tail.strip('\n') + '\n'
        out[name] = whole
    if write:
        os.makedirs(plan.OUT, exist_ok=True)
        for name, text in out.items():
            with open('%s/%s.py' % (plan.OUT, name), 'w') as f:
                f.write(text)
    if not quiet:
        for name in order:
            print('%-20s %4d lines   needs: %s' % (name, out[name].count('\n'), ', '.join('%s(%d)' % (o, len(n)) for o, n in need[name].items()) or '-'))
        dropped = [s['name'] or 'line %d' % s['first'] for s in stmts if not s['module']]
        print('not cut (written by hand or imports):', ' '.join(dropped))
        print('\n'.join('PROBLEM ' + p for p in problems) or 'layers: fine')
    return out, problems


if __name__ == '__main__':
    plan = read_plan(sys.argv[1])
    cut(plan, write='--write' in sys.argv)
