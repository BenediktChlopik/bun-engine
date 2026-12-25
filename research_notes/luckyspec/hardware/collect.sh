#!/usr/bin/env bash
# Hardware and software of the PC a LuckySpec measurement runs on. Prints to the screen; keep it with the results:
#   research_notes/luckyspec/hardware/collect.sh > research_notes/luckyspec/results/baseline/hardware.txt
# Prints no host name, user name, serial number or path. A missing tool is named, never an error.
set -u
cd "$(dirname "$0")/../../.." || exit 1

part() { printf '\n## %s\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1 || { echo "($1 not installed)"; return 1; }; }
commit() { # commit <name> <folder>
    if git -C "$2" rev-parse --git-dir >/dev/null 2>&1; then
        echo "$1: $(git -C "$2" rev-parse HEAD), $(git -C "$2" status --porcelain --untracked-files=no | wc -l) changed files"
    else
        echo "$1: not there"
    fi
}

echo "date: $(date -u +%F)"

part "system"
uname -srm
[ -r /etc/os-release ] && sed -n 's/^PRETTY_NAME=//p' /etc/os-release | tr -d '"'

part "CPU"
have lscpu && {
    LC_ALL=C lscpu | grep -E '^(Model name|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket)'
    echo "vector sets: $(grep -m1 -E '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -xE 'avx2|fma|f16c|avx_vnni|avx512f' | tr '\n' ' ')"
}

part "RAM"
have free && free -h

part "disks (ROTA 0 = SSD)"
have lsblk && lsblk -d -e 7 -o NAME,SIZE,ROTA,TRAN,MODEL
echo "disk of this folder:"
df -h --output=size,avail,pcent . 2>/dev/null

part "NVIDIA GPUs (the PCIe generation drops while a card is idle)"
have nvidia-smi && nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current --format=csv

part "code"
commit "bun-engine" .
commit "Strata" runs/strata/src
commit "llama.cpp (fast engine)" runs/bantam/llama.cpp-fast
have git && git submodule status

part "switches that change routing or drafts"
switches=$(env | grep -E '^STRATA_(ROUTE|SPEC)[A-Z0-9_]*=' | sort)
echo "${switches:-none set}"
