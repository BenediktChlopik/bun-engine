"""compare.py A B: two folders written by snapshot.sh. Shows where the help of a script or what the tool says differs; folders in paths do not count."""
import sys, re, difflib
a, b = sys.argv[1:3]
def parts(f):
    out, name = {}, None
    for line in open(f, errors='replace'):
        m = re.match(r'##### (\S+)', line)
        if m:
            name = m[1]; out[name] = []
        elif name:
            out[name].append(line)
    return out
def norm(lines):  # the folder of a script is not what is compared
    return [re.sub(r"(scripts/)?(launchers|servers|pool|tools|cli)/|scripts/|tests/(bantam|checks)", "", l) for l in lines]
bad = 0
A, B = parts(a + '/scripts_h.txt'), parts(b + '/scripts_h.txt')
for n in sorted(set(A) | set(B)):
    if n not in A or n not in B:
        print('only in', 'new' if n in B else 'old', n); continue
    if norm(A[n]) != norm(B[n]):
        bad += 1
        print('DIFFERS', n)
        for l in list(difflib.unified_diff(norm(A[n]), norm(B[n]), lineterm='', n=0))[:12]:
            print('   ', l.rstrip()[:200])
for f in ('help.json', 'help.txt', 'help_all.txt', 'help_each.txt', 'status.txt', 'status.json'):
    x, y = norm(open(a + '/' + f).readlines()), norm(open(b + '/' + f).readlines())
    if x != y:
        bad += 1
        print('DIFFERS', f)
        for l in list(difflib.unified_diff(x, y, lineterm='', n=0))[:14]:
            print('   ', l.rstrip()[:200])
print('scripts compared: %d; %s' % (len(set(A) & set(B)), 'all equal' if not bad else '%d differ' % bad))
