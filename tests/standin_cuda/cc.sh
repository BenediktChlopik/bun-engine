#!/bin/sh
# cc.sh SOURCE.cu ARCH OUT.so: compile a kernel source for the CPU (clang; CXX names another one)
set -e
D=$(cd "$(dirname "$0")" && pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
CXX=${CXX:-clang++}
F="-std=c++17 -march=x86-64-v3 -w -ferror-limit=0 -fPIC -fno-exceptions -fno-math-errno -ffp-contract=off -D__CUDA_ARCH__=${2#sm_}0 -D__CUDACC__ -D__NVCC__"
{ echo "#include \"$D/host.h\""; python3 -I "$D/gen.py" < "$1"; } > "$W/a.cpp"
$CXX $F -E "$W/a.cpp" -o "$W/b.cpp"
tr '\n' ' ' < "$W/b.cpp" | grep -oE "FKKERNEL +void +[A-Za-z0-9_]+" | awk '{print $3}' | sort -u > "$W/names"
{ sed 's/FKKERNEL//g' "$W/b.cpp"; cat "$D/runtime.inc"; echo "namespace fk { Kernel* kernels; }"; sed 's/.*/static fk::Reg<decltype(\&&)> fkreg_&("&", fk::Sig<decltype(\&&)>::body<\&&>);/' "$W/names"; } > "$W/c.cpp"
$CXX $F ${FK_OPT:--O1} -shared "$W/c.cpp" -o "$3.tmp" -lm && mv "$3.tmp" "$3"
