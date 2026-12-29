#!/bin/bash
# snapshot.sh DIR: what the tool and every script say, to compare before and after a change (about 15 seconds, starts no server)
#   refactor/snapshot.sh /tmp/before;  ...change...;  refactor/snapshot.sh /tmp/after;  python3 refactor/compare.py /tmp/before /tmp/after
out=$1; mkdir -p "$out"; cd "$(dirname "$0")/.." || exit 1
plain() { python3 -c "import json,sys; j=json.load(sys.stdin); j.pop('version',None); print(json.dumps(j,indent=1,sort_keys=True))"; }
python3 bin/bun-engine help --json 2>&1 | plain > "$out/help.json" 2>&1
python3 bin/bun-engine help > "$out/help.txt" 2>&1
python3 bin/bun-engine help --all > "$out/help_all.txt" 2>&1
python3 bin/bun-engine > "$out/status.txt" 2>&1
python3 bin/bun-engine status --json 2>&1 | plain > "$out/status.json" 2>&1
: > "$out/help_each.txt"
for w in $(python3 -c "
import json,subprocess
j=json.loads(subprocess.run(['python3','bin/bun-engine','help','--json'],capture_output=True,text=True).stdout)
seen=[]
for c in j['commands']:
    w=c['words'][0]
    if w not in seen: seen.append(w)
print(' '.join(seen+list(j['servers'])))") strata rusting llama fpga glimmer15 muse cluster run dual serve ternary embed speak diet download measure fieldtest tandem cpu-speed lora trunk4 users share math door later night pool; do
  echo "##### help $w" >> "$out/help_each.txt"; python3 bin/bun-engine help $w >> "$out/help_each.txt" 2>&1
done
: > "$out/scripts_h.txt"
for f in $(git ls-files 'scripts/*.py' 'scripts/*/*.py' 'benchmarks/*.py'); do
  echo "##### $(basename $f)" >> "$out/scripts_h.txt"
  timeout 20 python3 $f -h < /dev/null 2>&1 | sed "s|$(dirname $f)/||g" | head -400 >> "$out/scripts_h.txt"; echo "exit $?" >> "$out/scripts_h.txt"
done
find scripts bin tests benchmarks -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
wc -c "$out"/* | tail -1
