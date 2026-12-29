"""deps.py FILE: the top-level names of a Python file, and which of them each top-level statement uses.

analyse(source) gives (statements, defined). A statement: {"node", "first" (line, decorators included), "last", "defines": [names],
"uses": {top-level names it reads, at any time}, "now": {those it needs while the file is imported}, "rebinds": {names it sets with "global"}}.
"uses" may hold a name too many (a local of a nested function with the same name); ruff says so afterwards (F401). It must not miss one: F821."""
import ast
import sys

FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


def defines(n):
    if isinstance(n, FUNCTION + (ast.ClassDef,)):
        return [n.name]
    if isinstance(n, ast.Assign):
        return [x.id for t in n.targets for x in ast.walk(t) if isinstance(x, ast.Name)]
    if isinstance(n, (ast.AnnAssign, ast.AugAssign)):
        return [x.id for x in ast.walk(n.target) if isinstance(x, ast.Name)]
    if isinstance(n, ast.Import):
        return [a.asname or a.name.split(".")[0] for a in n.names]
    if isinstance(n, ast.ImportFrom):
        return [a.asname or a.name for a in n.names]
    if isinstance(n, (ast.For, ast.With, ast.If, ast.Try)):
        return [x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)]
    return []


def bound_in(function):
    """what a function binds itself: parameters, assignments, imports, nested functions (not those of nested functions)"""
    a = function.args
    bound = {p.arg for p in a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]}

    def walk(node):
        for c in ast.iter_child_nodes(node):
            if isinstance(c, ast.Name) and isinstance(c.ctx, ast.Store):
                bound.add(c.id)
            if isinstance(c, FUNCTION + (ast.ClassDef,)):
                bound.add(c.name)
            if isinstance(c, (ast.Import, ast.ImportFrom)):
                bound.update(al.asname or al.name.split(".")[0] for al in c.names)
            if isinstance(c, ast.ExceptHandler) and c.name:
                bound.add(c.name)
            if not isinstance(c, FUNCTION + (ast.Lambda, ast.ClassDef)):
                walk(c)
    walk(function)
    return bound


def loads(node, deep=True):
    """the names read in node; deep=False: not inside lambdas and nested functions, which run later"""
    found = set()

    def walk(n):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            found.add(n.id)
        for c in ast.iter_child_nodes(n):
            if deep or not isinstance(c, FUNCTION + (ast.Lambda,)):
                walk(c)
    walk(node)
    return found


def analyse(source):
    statements, defined = [], {}
    for n in ast.parse(source).body:
        s = {"node": n, "first": min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])]), "last": n.end_lineno, "defines": defines(n)}
        statements.append(s)
        for name in s["defines"]:
            defined.setdefault(name, len(statements) - 1)
    for i, s in enumerate(statements):
        n = s["node"]
        if isinstance(n, FUNCTION):
            s["rebinds"] = {name for x in ast.walk(n) if isinstance(x, ast.Global) for name in x.names}
            bound = bound_in(n) - s["rebinds"]
            s["uses"] = {u for u in loads(n) if u in defined and u not in bound}
            at_import = n.decorator_list + n.args.defaults + [d for d in n.args.kw_defaults if d]  # decorators and defaults are worked out at once
            s["now"] = {u for part in at_import for u in loads(part) if u in defined}
        else:
            s["rebinds"] = set()
            s["uses"] = {u for u in loads(n) if u in defined and (u not in s["defines"] or defined[u] != i)}
            s["now"] = {u for u in loads(n, deep=False) if u in s["uses"]}
    return statements, defined


if __name__ == "__main__":
    statements, defined = analyse(open(sys.argv[1]).read())
    print(len(statements), "statements,", len(defined), "names")
    print('set with "global":', sorted({r for s in statements for r in s["rebinds"]}) or "none")
