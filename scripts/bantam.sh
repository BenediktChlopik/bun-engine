#!/usr/bin/env bash
# bantam.sh - Bantam (llama.cpp on the NVIDIA GPU) for everything but the routed experts, bun-engine's FPGAs for the experts.
# Bantam is the unmodified git submodule third_party/bantam; bun-engine plugs into it as an external ggml backend
# (GGML_BACKEND_PATH), so there is no patch that could conflict. See docs/bantam.md.
#
#   scripts/bantam.sh build            build Bantam (its own build.sh, needs the CUDA toolkit) and the plugin
#   scripts/bantam.sh model            split the AitherZeal GGUF: trunk file for Bantam (~16 GB more disk space)
#   scripts/bantam.sh pack             pack experts-only DDR4 images for CARDS boards
#   scripts/bantam.sh check            is the plugin accepted by this Bantam build?
#   scripts/bantam.sh run [bantam options]   start (same options as Bantam's run.sh: --ctx N --port P --dry-run -- llama args)
#   scripts/bantam.sh download [QUANT]       ordinary Unsloth quant for Bantam (default UD-IQ3_XXS, ~28 GB with the n-gram table)
#   scripts/bantam.sh layers [QUANT]         which of its expert layers go to the CARDS boards
#   scripts/bantam.sh run --quant UD-IQ3_XXS [bantam options]   that model: experts on the boards as far as they fit, the other
#                                      layers' experts in Bantam's GPU cache; no model / pack step
#   scripts/bantam.sh run --quant UD-IQ3_XXS --mtp   also draft with the model's MTP head (speculative decoding), its
#                                      experts on the boards too; MTP_N = drafted tokens per step (default 1)
#   scripts/bantam.sh cluster [--rpc HOST:PORT] [--ctx N] [--mtp] [--dry-run]   several GPUs + the boards for one model, e.g.
#                                      RTX 2060 + GTX 1660 + 1 FPGA; QUANT_NAME picks the quant (default UD-IQ3_XXS)
#   scripts/bantam.sh build-fast       a newer llama.cpp next to Bantam's (pinned below); "cluster" uses it when no board is in use:
#                                      its expert cache works inside the GPU graph, without a stop at the CPU in every layer
#   scripts/bantam.sh build --rpc      the same build plus network support, needed on both machines for --rpc
#   scripts/bantam.sh worker ADDRESS [PORT]   on the second machine: lend its GPU (no login, no encryption: trusted LAN only)
#   scripts/bantam.sh bench [URL] [--fill N] [--runs N] [--german] [--json FILE]   measure tok/s of the running server; --fill: after a prompt of about N tokens
#   scripts/bantam.sh download dflash2 a small draft model for "cluster --dflash" (instead of --mtp, newer engine)
#   scripts/bantam.sh tune [cluster options]  start the model with one setting after another, measure, keep the fastest
#                                      (engine, expert placement, --mtp, CPU share, NUMA, --ub, with / without --rpc)
#   scripts/bantam.sh strata setup|run|tune|check|build|lookup   Qwen4-35B-A3B on Strata, a second engine made for this model: usually the
#                                      fastest way with GPUs only; the slower cards hold experts (scripts/strata.py -h, INSTALLATION.md).
#                                      lookup: drafts from project files and earlier requests (docs/lookup.md)
#   scripts/bantam.sh embed [--gpu N] [--port 8081]   embeddings (OpenAI /v1/embeddings) from a small model, on the CPU by default
#                                      (download embed first; llama-server options go behind "--")
#   scripts/bantam.sh speak setup|measure, speak [--port 8082] [--language de] [--voice NAME]   text to speech (NeuTTS Mini 1) on the
#                                      CPU, OpenAI /v1/audio/speech on this PC only (scripts/speak.py -h; first: speak setup, download neutts)
#   scripts/bantam.sh download neutts / neutts-clone / neutts-japanese   its model (terms to accept on Hugging Face), cloning, Japanese
#   scripts/bantam.sh trunk4 [--dry-run]   the model with the big matrices outside the experts at 4 bits, to judge the quality on the GPUs before
#                                      PLAN.md step 8 is built on it (scripts/trunk4.py -h)
#   scripts/bantam.sh ternary list|check|build|download|run   ternary GGUF models from Hugging Face (docs/ternary.md)
#   scripts/bantam.sh download muse / muse-dflash   Muse Glimmer 1.5 30B, ternary hybrid (11.7 GB) / its draft model (1.9 GB)
#   scripts/bantam.sh download muse-ternary / muse-q4k   all-ternary (8.8 GB, much lower quality) / Q4_K for the boards (15.7 GB)
#   scripts/bantam.sh download muse-iq3   IQ3_XXS (11.1 GB, checksum checked), fits one 12 GB card whole; use it with MUSE_MODEL=...
#                                      (a file you already have: download muse-iq3 --verify-only [FILE])
#   scripts/bantam.sh download muse-glimmer15 / build-glimmer15 / muse --glimmer15   the Muse engine of a Strata fork (scripts/glimmer15.py)
#   scripts/bantam.sh download muse-fast   for the most tok/s on one 12 GB card: a smaller IQ3_XXS (12.6 GB) and a small DFlash2 draft
#                                      model (0.9 GB), checksums checked; then "muse --fast" (docs/muse.md)
#   scripts/bantam.sh muse [--ctx N] [--users N] [--dflash] [--fast] [--draft-alpha A] [--lookup DIR] [--mmproj FILE] [--dry-run]   run it: a dense model without experts, so the boards take whole
#                                      (--strata: with Strata's Muse engine instead, after "strata setup --muse"; docs/muse.md)
#                                      feed-forward layers that do not fit the GPUs (docs/muse.md; needs build-fast; MUSE_MODEL = another file)
#   scripts/bantam.sh serve --users N [cluster options]   several people at the same time, everybody with the same share of the speed
#                                      (--muse: Muse Glimmer instead of Qwen4, with muse options)
#   scripts/bantam.sh users add|remove NAME, users list   their keys (scripts/users.py)
#   scripts/bantam.sh bench URL --users N    N requests at once: speed of each one and in total
#   scripts/bantam.sh measure muse|qwen|rusting [--lookup DIR] [--list]   all measuring steps of PLAN.md in one go, report in runs/measure/
#   scripts/bantam.sh lora prepare|train|convert|check|fit|merge|on|off|compare   a LoRA adapter for Qwen4: train it on a large
#                                      GPU, switch it on a llama-server, or work it into a copy of the model for Strata (docs/lora.md)
#   scripts/bantam.sh pools example|plan|up   several models at once, each on its own GPUs, boards and cores (scripts/pools.py)
#   scripts/bantam.sh dual [cluster options]  two independent servers: the GPUs on port 8080, CARDS boards with AitherZeal on 8081;
#                                      for two requests at a time, one chat does not get faster (scripts/dual.py)
#   scripts/bantam.sh board pack|tune|plan   that board server fitted to this PC: shares of board and CPU from the measured CPU speed,
#                                      corrected on the real board by "tune" (scripts/board.py -h)
#   scripts/bantam.sh bench URL --with URL2   each server alone, then both at once: how much they slow each other down
#   scripts/bantam.sh cpu-speed        GB/s of Q4_K weights that the CPU works through: how much of the boards' work it can share
#   scripts/bantam.sh rusting build | run | tune   Qwen4 on a second engine, third_party/rustingstrata, for the GTX 1660 / RTX 2060
#                                      (run --fast, --bridge, --specfit: more drafts, not measured; "measure rusting" compares them)
#   scripts/bantam.sh hardware [--json]  what limits this PC: PCIe width, RAM speed, temperatures, free disk; no root needed
#   ENGINE=fast scripts/bantam.sh run --quant UD-IQ3_XXS   one GPU with the build-fast engine (--ctx default 16384)
#   scripts/bantam.sh update           move the submodule to Bantam's newest main, rebuild, check; go back if that fails
#
# Environment: MODEL (AitherZeal GGUF), CARDS (boards; default: all bound to vfio-pci, 0 = experts on the CPU), HOTNESS,
#   CPU_EXPERTS (AitherZeal, one board: at least so many of the 8 experts per layer on the CPU, default 4),
#   CPU_SHARE (UD quants: how much of the expert rows the CPU may take when the boards are full, default 0.5; 0 = none),
#   CPU_BW (GB/s of the CPU on Q4_K rows; default: measured at the start; 0 = the CPU takes only what the boards cannot hold),
#   IMAGES, THREADS (CPU threads of the expert path), Q4_DISPLAY_MIB / Q4_HOST (Bantam's)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BANTAM="$ROOT/third_party/bantam"
LLAMA="$BANTAM/llama.cpp"
BUILD="$ROOT/build-bantam"
PLUGIN="$BUILD/libggml-bun-engine.so"
MODEL="${MODEL:-${BUN_ENGINE_MODEL:-$ROOT/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf}}"
STATE="$ROOT/runs/bantam"
QUANT=AitherZeal   # the name under which Bantam's run.sh finds the trunk file
TRUNK="$STATE/models/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf"
BIN="${Q4_BIN:-$LLAMA/build/bin}"

die() { echo "bantam.sh: $*" >&2; exit 1; }

vfio_cards() {
  local n=0 d
  for d in /sys/bus/pci/devices/*; do
    [[ "$(cat "$d/vendor" 2>/dev/null)" == 0x1172 && "$(cat "$d/device" 2>/dev/null)" == 0xe003 ]] || continue
    [[ "$(basename "$(readlink -f "$d/driver" 2>/dev/null)" 2>/dev/null)" == vfio-pci ]] && n=$((n + 1))
  done
  echo $n
}
CARDS="${CARDS:-$(vfio_cards)}"
physical_cores() { lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l; }
threads() { echo "${THREADS:-$(physical_cores)}"; }
[[ "$CARDS" =~ ^[0-8]$ ]] || die "CARDS must be 0..8"
IMAGES="${IMAGES:-$ROOT/runs/fpga-images-experts-$CARDS}"

# The ranking only decides which experts stay on the CPU when they do not all fit (one board). From two boards on every
# expert is resident. Without a measured one every layer keeps the same number on the board, so that board and CPU work at the same time.
hotness() {
  if [[ -n "${HOTNESS:-}" ]]; then [[ -f "$HOTNESS" ]] || die "HOTNESS=$HOTNESS not found"; echo "$HOTNESS"; return; fi
  local h="$ROOT/runs/oracle/hotness_3domain.json"
  if [[ -f "$h" ]]; then echo "$h"; return; fi
  h="$STATE/hotness_even.json"
  mkdir -p "$STATE"
  python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import board; board.even(sys.argv[2])' "$ROOT/scripts" "$h"
  [[ "$CARDS" == 1 ]] && echo "note: no measured expert ranking: the CPU keeps 32 % of the experts of every layer, picked at random" >&2
  echo "$h"
}

need_submodule() { [[ -f "$BANTAM/run.sh" ]] || git -C "$ROOT" submodule update --init third_party/bantam; }

# build_host DIR LLAMA_TREE TARGET...: our side, built against that llama.cpp
build_host() {
  local dir="$1" llama="$2"; shift 2
  cmake -S "$ROOT/host" -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DBUN_ENGINE_BANTAM_LLAMA="$llama" >/dev/null
  ninja -C "$dir" ggml-bun-engine tf_cpu_speed "$@"
}
build_plugin() { build_host "$BUILD" "$LLAMA" fpga_pack_weights; }

# llama.cpp skips a backend that does not match its ABI version, so ask it which devices it really has
check() {
  [[ -x "$BIN/llama-server" ]] || { echo "Bantam is not built (scripts/bantam.sh build)" >&2; return 1; }
  [[ -f "$PLUGIN" ]] || { echo "the plugin is not built (scripts/bantam.sh build)" >&2; return 1; }
  local out
  out="$(GGML_BACKEND_PATH="$PLUGIN" "$BIN/llama-server" --list-devices 2>&1)" || true
  grep -q '^ *BUN_ENGINE:' <<<"$out" || { echo "$out" >&2; echo "this Bantam build does not accept the bun-engine backend" >&2; return 1; }
  grep '^ *[A-Z_]*[0-9]*:' <<<"$out"
}

# Ordinary quants: whole expert layers with IQ3 / Q4_K tensors go to the boards while the model loads (kquant_experts.hpp)
UD_MODELS="${Q4_MODELS:-$BANTAM/models/unsloth}"
DFLASH="${DFLASH_MODEL:-$UD_MODELS/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf}"
ud_file() { echo "$UD_MODELS/$1/Qwen4-35B-A3B-$1-00001-of-00002.gguf"; }

run_ud() {
  local quant="$1" layers="" mtp=0 rc=0 n=0 args=() extra=() flags=(); shift
  while (($#)); do
    case "$1" in
      --mtp) mtp=1 ;;
      --) shift; extra=("$@"); break ;;
      *) args+=("$1") ;;
    esac
    shift
  done
  [[ -f "$(ud_file "$quant")" ]] || die "$quant is not downloaded: scripts/bantam.sh download $quant"
  if [[ "${ENGINE:-bantam}" == fast ]]; then  # Bantam's run.sh plans for its own build only: cluster.py plans one GPU as well
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    ((mtp)) && args+=(--mtp)
    QUANT_NAME="$quant" cluster ${args[@]+"${args[@]}"} -- ${extra[@]+"${extra[@]}"}
  fi
  export Q4_BIN="$BIN" Q4_MODELS="$UD_MODELS"
  ((mtp)) && flags=(--mtp)
  if ((CARDS > 0)); then
    check >/dev/null || exit 1
    layers="$(python3 "$ROOT/scripts/bantam_layers.py" ${flags[@]+"${flags[@]}"} "$(ud_file "$quant")" "$CARDS" "${CPU_SHARE:-0.5}")" || rc=$?
    ((rc == 0 || rc == 3)) || exit 1
  fi
  if [[ -n "$layers" ]]; then
    export GGML_BACKEND_PATH="$PLUGIN" BUN_ENGINE_LAYERS="$layers" BUN_ENGINE_FPGA="${BUN_ENGINE_FPGA:---fpga} --fpga-cards $CARDS"
    export BUN_ENGINE_THREADS="$(threads)"
    [[ "${CPU_SHARE:-0.5}" =~ ^0*(\.0*)?$ ]] && export BUN_ENGINE_CPU_ROWS=0
    # an environment rule comes before Bantam's -cmoe on the command line, and the first match wins
    export LLAMA_ARG_OVERRIDE_TENSOR="^blk\\.(${layers//,/|})\\.ffn_(gate|up|down)_exps\\.weight\$=BUN_ENGINE"
    n="$(tr ',' '\n' <<<"$layers" | wc -l)"
    echo "experts : $n layers on $CARDS FPGA board(s), the others in Bantam's GPU cache / CPU"
  else
    echo "experts : no FPGA board in use, plain Bantam"
  fi
  # every layer is on the boards: Bantam's expert cache has nothing to hold
  local all=$((40 + mtp))
  if ((n >= all)); then
    extra=(--moe-cache-mib 0 ${extra[@]+"${extra[@]}"})
    # llama.cpp computes no experts on the CPU: our threads may wait for the next layer awake, and take more rows if RAM is free
    export BUN_ENGINE_SPIN_US="${BUN_ENGINE_SPIN_US:-2000}" BUN_ENGINE_CPU_BW="${CPU_BW:-auto}"
  elif [[ -n "${CPU_BW:-}" ]]; then export BUN_ENGINE_CPU_BW="$CPU_BW"; fi
  if ((mtp)); then
    if [[ -z "$layers" ]]; then
      # -cmoe would leave the draft head's experts on the CPU: 20 - 30 % slower than no draft (Bantam's notebook 5.10)
      local draft mib
      read -r draft mib < <(python3 "$ROOT/scripts/draft_layer.py" "$(ud_file "$quant")") || die "--mtp: $quant has no draft head"
      export LLAMA_ARG_OVERRIDE_TENSOR="^blk\\.${draft}\\.ffn_(gate|up|down)_exps\\.weight\$=CUDA0"
      export Q4_DISPLAY_MIB=$((${Q4_DISPLAY_MIB:-500} + mib))  # Bantam's planner does not count them
      echo "draft   : its experts on the GPU ($mib MiB less for the cache; compare with a run without --mtp)"
    fi
    extra=(--spec-type draft-mtp --spec-draft-n-max "${MTP_N:-1}" ${extra[@]+"${extra[@]}"})
    # the draft context needs VRAM that Bantam does not plan for: keep that much more free, unless its cache is off anyway
    ((n >= all)) || export Q4_DISPLAY_MIB=$((${Q4_DISPLAY_MIB:-500} + 600))
    echo "draft   : MTP head, ${MTP_N:-1} token(s) per step"
  fi
  exec "$BANTAM/run.sh" --quant "$quant" ${args[@]+"${args[@]}"} -- ${extra[@]+"${extra[@]}"}
}

run() {
  local i args=("$@")
  for ((i = 0; i + 1 < ${#args[@]}; i++)); do
    [[ "${args[i]}" == -- ]] && break
    if [[ "${args[i]}" == --quant && "${args[i + 1]}" != "$QUANT" ]]; then
      local q="${args[i + 1]}"
      unset "args[i]" "args[i+1]"
      run_ud "$q" ${args[@]+"${args[@]}"}
    fi
  done
  check >/dev/null || exit 1
  [[ -f "$MODEL" ]] || die "model not found: $MODEL (set MODEL=...)"
  [[ -f "$TRUNK" ]] || die "no trunk file yet: scripts/bantam.sh model"
  local fpga="" hot=""
  if ((CARDS > 0)); then
    [[ -d "$IMAGES" ]] || die "no expert images in $IMAGES: CARDS=$CARDS scripts/bantam.sh pack"
    fpga="--fpga --fpga-cards $CARDS --fpga-images $IMAGES --fpga-chunks 32"
    ((CARDS > 1)) || fpga+=" --fpga-moe-host-share ${CPU_EXPERTS:-4}"  # one board: the CPU computes 4 of the 8 chosen experts meanwhile
    hot="$(hotness)"
    [[ "$IMAGES" != *[[:space:]]* ]] || die "the image path must not contain spaces: $IMAGES"
  else
    echo "warning : no FPGA board (CARDS=0): the experts run on the CPU"
  fi
  export GGML_BACKEND_PATH="$PLUGIN" BUN_ENGINE_EXPERTS="$MODEL" BUN_ENGINE_FPGA="$fpga" BUN_ENGINE_HOTNESS="$hot"
  export BUN_ENGINE_THREADS="$(threads)" BUN_ENGINE_SPIN_US="${BUN_ENGINE_SPIN_US:-2000}"  # llama.cpp computes no experts on the CPU
  export Q4_MODELS="$STATE/models" Q4_BIN="$BIN"

  local ours=() extra=() dry=0 a
  while (($#)); do
    a="$1"; shift
    case "$a" in
      --) extra=("$@"); break ;;
      --mtp) die "AitherZeal ships without a draft head (MTP); --mtp needs --quant UD-IQ3_XXS or another Unsloth quant" ;;
      --dflash) die "AitherZeal has no DFlash2 draft model; --dflash needs ENGINE=fast and --quant UD-IQ3_XXS or another Unsloth quant" ;;
      --quality) die "--quality does not apply here; use --quant UD-IQ3_XXS for an ordinary quant" ;;
      --quant) shift ;;
      --dry-run) dry=1 ;;
      *) ours+=("$a") ;;
    esac
  done
  # no expert ever goes to VRAM; the -ot rule matches nothing, it makes llama.cpp read GGML_BACKEND_PATH
  extra=(-ot '^bun-engine-load-hook$=CPU' --moe-cache-mib 0 ${extra[@]+"${extra[@]}"})

  # Bantam plans ~1000 MiB of VRAM for its expert cache, which is unused here. Offer it that much more; keep the plan only if
  # it still leaves the borrowed amount free, otherwise plan without borrowing.
  local display="${Q4_DISPLAY_MIB:-500}" credit=1000 plan cache
  plan() { "$BANTAM/run.sh" --quant $QUANT --dry-run ${ours[@]+"${ours[@]}"} -- "${extra[@]}"; }
  plan="$(Q4_DISPLAY_MIB=$((display - credit)) plan 2>/dev/null || true)"
  cache="$(sed -n 's/^plan.*MoE cache \([0-9]*\) MiB.*/\1/p' <<<"$plan")"
  if [[ -n "$cache" ]] && ((cache >= credit)); then
    export Q4_DISPLAY_MIB=$((display - credit))
  else
    export Q4_DISPLAY_MIB=$display
    plan="$(plan 2>/dev/null || true)"
    if [[ "$plan" != *"plan    :"* ]]; then
      die "Bantam found no memory plan for this GPU: try a smaller context, e.g. --ctx 131072"
    fi
  fi
  echo "experts : $([[ -n "$fpga" ]] && echo "$CARDS FPGA board(s), $IMAGES" || echo "CPU, $BUN_ENGINE_THREADS threads"); everything else: Bantam on the GPU"
  ((dry)) && ours+=(--dry-run)
  # Bantam does not know the size of our experts: drop its (harmless) complaints about them
  local quiet='/^warning : AitherZeal experts do not fit/d; /^  File "<string>", line 1$/d; /import sys; sys.exit(0 if  <= /d; /^ *\^*$/d; /^SyntaxError: invalid syntax$/d'
  exec "$BANTAM/run.sh" --quant $QUANT ${ours[@]+"${ours[@]}"} -- "${extra[@]}" > >(sed -u "$quiet") 2> >(sed -u "$quiet" >&2)
}

build_rpc() { cmake -B "$LLAMA/build" -S "$LLAMA" -DGGML_RPC=ON >/dev/null && cmake --build "$LLAMA/build" -j "$(nproc)" --target llama-server llama-cli llama-fit-params ggml-rpc-server; }

# A second, unpatched llama.cpp for "cluster" without boards. The commit is pinned: change it only together with
# tests/bantam/cluster_check.py --cache --mtp
FAST_COMMIT=38eff1303a14f3a2e8fd0f8a3258622b5d633299
FAST="$STATE/llama.cpp-fast"
build_fast() {
  mkdir -p "$STATE"
  [[ -d "$FAST" ]] || git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp "$FAST"
  git -C "$FAST" cat-file -e "$FAST_COMMIT^{commit}" 2>/dev/null || git -C "$FAST" fetch -q origin
  git -C "$FAST" checkout -q --force --detach "$FAST_COMMIT"  # our own clone: drop the patches of the last build
  git -C "$FAST" clean -qfd common  # and the files that patches added
  local p
  for p in "$ROOT"/patches/fast-engine/*.patch; do git -C "$FAST" apply "$p"; done  # lets the boards work inside the GPU graph
  cmake -B "$FAST/build" -S "$FAST" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_RPC=ON -DLLAMA_BUILD_TESTS=OFF \
    -DGGML_CUDA_FORCE_MMQ=ON -DCMAKE_CUDA_ARCHITECTURES="61-virtual;80-virtual" "$@"  # Bantam's settings for Turing
  cmake --build "$FAST/build" -j "$(nproc)" --target llama-server llama-fit-params ggml-rpc-server
  "$FAST/build/bin/llama-server" --list-devices
  if ! build_fast_plugin; then  # seen on NixOS: cmake finds no Threads. The engine itself is built.
    rm -f "$FAST_PLUGIN"
    echo "note: the FPGA plugin did not build (message above; details: build-fast/CMakeFiles/CMakeConfigureLog.yaml)."
    echo "note: without boards (CARDS=0) it is not needed."
  fi
}

# The boards' plugin, built against the newer engine (for "muse")
FAST_PLUGIN="$ROOT/build-fast/libggml-bun-engine.so"
build_fast_plugin() {
  if ! command -v clang++ >/dev/null; then echo "note: no clang++, so no FPGA plugin for this engine"; return; fi
  build_host "$ROOT/build-fast" "$FAST"
}

# Muse Glimmer 1.5 30B, a dense model: scripts/muse.py plans the layers and starts llama-server
MUSE_DIR="$ROOT/models/muse-glimmer-1.5"
# --fast, for the most tok/s on one 12 GB card: ISTA-DASLab's GSQ-RCO IQ3_XXS and a small DFlash2 draft model (ARRANCORE's L3)
MUSE_FAST="$MUSE_DIR/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
MUSE_DRAFT_SMALL="$MUSE_DIR/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf"
MUSE_DRAFT_Q4K="$MUSE_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
muse() {
  local a args=() bin="${Q4_BIN:-$FAST/build/bin}" draft=0 fast=0 strata=0
  local model="${MUSE_MODEL:-$MUSE_DIR/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf}" dflash="${MUSE_DFLASH:-}"
  for a in "$@"; do  # another engine, with options of its own
    [[ "$a" != --glimmer15 ]] || { local rest=() b; for b in "$@"; do [[ "$b" == --glimmer15 ]] || rest+=("$b"); done
      exec python3 "$ROOT/scripts/glimmer15.py" run ${rest[@]+"${rest[@]}"}; }
  done
  for a in "$@"; do
    case "$a" in
      --strata) strata=1 ;;
      --dflash) draft=1 ;;
      --fast) draft=1 fast=1; args+=(--fast) ;;
      *) args+=("$a") ;;
    esac
  done
  if ((strata)); then  # Strata's Muse engine instead of llama.cpp (docs/muse.md, "Muse on Strata")
    ((draft)) && die "--strata takes no --dflash or --fast: Strata picks the draft model itself"
    local rest=()
    for a in ${args[@]+"${args[@]}"}; do  # --users is what the pool adds for copies of a model
      case "$a" in --users) rest+=(--parallel) ;; --users=*) rest+=("--parallel=${a#*=}") ;; *) rest+=("$a") ;; esac
    done
    exec python3 "$ROOT/scripts/strata.py" run --muse ${rest[@]+"${rest[@]}"}
  fi
  ((fast)) && model="${MUSE_MODEL:-$MUSE_FAST}"
  if ((fast)) && [[ -n "${MUSE_MODEL:-}" && "$MUSE_MODEL" != "$MUSE_FAST" ]]; then  # easy to leave exported from the IQ3 steps
    echo "note: MUSE_MODEL is set, so --fast runs $MUSE_MODEL, not the file of download muse-fast (unset MUSE_MODEL)"
  fi
  [[ -f "$model" ]] || die "model not found: $model (scripts/bantam.sh download muse$( ((fast)) && echo -fast), or set MUSE_MODEL)"
  [[ -x "$bin/llama-server" && -x "$bin/llama-fit-params" ]] || die "the newer engine is not built: scripts/bantam.sh build-fast"
  ((CARDS == 0)) || [[ -f "$FAST_PLUGIN" ]] || die "no FPGA plugin for this engine: scripts/bantam.sh build-fast"
  if ((draft)); then
    if [[ -z "$dflash" ]]; then  # the small draft model if it is there: the big one does not fit one 12 GB card beside the model
      dflash="$MUSE_DRAFT_Q4K"
      [[ ! -f "$MUSE_DRAFT_SMALL" ]] || dflash="$MUSE_DRAFT_SMALL"
    fi
    [[ -f "$dflash" ]] || die "no draft model: scripts/bantam.sh download muse-$( ((fast)) && echo fast || echo dflash)"
    args=(--dflash "$dflash" ${args[@]+"${args[@]}"})  # before "--", after which the options go to llama-server
  fi
  exec python3 "$ROOT/scripts/muse.py" --bin "$bin" --model "$model" --plugin "$FAST_PLUGIN" --cards "$CARDS" \
    --threads "$(threads)" --host "${Q4_HOST:-127.0.0.1}" ${args[@]+"${args[@]}"}
}

# A small embedding model beside the chat model: llama-server with --embeddings, on the CPU so that the card stays with the chat model
embed() {
  local gpu="" port=8081 bin="${Q4_BIN:-}" model="${EMBED_MODEL:-$ROOT/models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf}" more=() place
  while (($#)); do
    case "$1" in
      --gpu) gpu="${2:-}"; [[ "$gpu" =~ ^[0-9]+$ ]] || die "--gpu wants the card's number"; shift 2 ;;
      --port) port="${2:-}"; [[ "$port" =~ ^[0-9]+$ ]] || die "--port wants a number"; shift 2 ;;
      --) shift; more=("$@"); break ;;
      *) die "embed: unknown option $1 (llama-server's options go behind \"--\")" ;;
    esac
  done
  [[ -f "$model" ]] || die "model not found: $model (scripts/bantam.sh download embed, or set EMBED_MODEL)"
  if [[ -z "$bin" ]]; then bin="$FAST/build/bin"; [[ -x "$bin/llama-server" ]] || bin="$BIN"; fi
  [[ -x "$bin/llama-server" ]] || die "no llama-server: scripts/bantam.sh build-fast"
  if [[ -n "$gpu" ]]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
    place=(-ngl 99)
  else
    export CUDA_VISIBLE_DEVICES=""  # a CUDA program takes a few hundred MiB of a card just by looking at it
    place=(--device none -ngl 0)
  fi
  echo "embeddings on http://${Q4_HOST:-127.0.0.1}:$port/v1/embeddings ($( [[ -n "$gpu" ]] && echo "card $gpu" || echo CPU ))"
  # one request at a time and all of its text in one pass: a text of up to 8192 tokens
  exec "$bin/llama-server" -m "$model" --embeddings --pooling last -c 8192 -b 8192 -ub 8192 -np 1 -t "$(threads)" "${place[@]}" \
    --host "${Q4_HOST:-127.0.0.1}" --port "$port" ${more[@]+"${more[@]}"}
}

# Several GPUs + the boards: scripts/cluster.py plans the layers and starts llama-server
cluster() {
  local quant="${QUANT_NAME:-UD-IQ3_XXS}"
  local file="${CLUSTER_MODEL:-$(ud_file "$quant")}"
  [[ -f "$file" ]] || die "$quant is not downloaded: scripts/bantam.sh download $quant"
  # default: the newer engine without boards, Bantam's with them; ENGINE=fast / ENGINE=bantam decide otherwise
  local engine="${ENGINE:-}" a args=()
  [[ -n "$engine" ]] || { ((CARDS == 0)) && engine=fast || engine=bantam; }
  for a in "$@"; do
    if [[ "$a" == --dflash ]]; then
      [[ "$engine" == fast ]] || die "--dflash needs the newer engine: ENGINE=fast (scripts/bantam.sh build-fast)"
      [[ -f "$DFLASH" ]] || die "no DFlash2 draft model: scripts/bantam.sh download dflash2"
      args+=(--dflash "$DFLASH")
    else args+=("$a"); fi
  done
  set -- ${args[@]+"${args[@]}"}
  if [[ -z "${Q4_BIN:-}" && "$engine" == fast ]]; then
    if [[ -x "$FAST/build/bin/llama-server" ]]; then
      BIN="$FAST/build/bin"; echo "engine  : llama.cpp ${FAST_COMMIT:0:10} (build-fast)"
      PLUGIN="$FAST_PLUGIN"  # built against this engine; Bantam's build may be missing
      ((CARDS == 0)) || [[ -f "$PLUGIN" ]] || die "no FPGA plugin for this engine: scripts/bantam.sh build-fast (needs clang++)"
    elif [[ " $* " == *" --dflash "* ]]; then die "--dflash needs the newer engine: scripts/bantam.sh build-fast"
    else echo "engine  : Bantam's llama.cpp; scripts/bantam.sh build-fast adds a newer one that should be faster here"; fi
  fi
  [[ -x "$BIN/llama-server" && -x "$BIN/llama-fit-params" ]] || die "Bantam is not built (scripts/bantam.sh build)"
  ((CARDS == 0)) || check >/dev/null || exit 1
  exec python3 "$ROOT/scripts/cluster.py" --bin "$BIN" --model "$file" --plugin "$PLUGIN" --cards "$CARDS" --cpu-share "${CPU_SHARE:-0.5}" \
    --threads "$(threads)" --host "${Q4_HOST:-127.0.0.1}" "$@"
}

worker() {
  [[ -n "${1:-}" ]] || die "usage: scripts/bantam.sh worker ADDRESS [PORT]   (this machine's LAN address)"
  [[ "$1" != 0.0.0.0 && "$1" != :: ]] || die "give the address of the trusted LAN interface: llama.cpp's RPC has no login and no encryption"
  # both machines must run the same build
  [[ "${ENGINE:-bantam}" != fast ]] || BIN="$FAST/build/bin"
  [[ -x "$BIN/ggml-rpc-server" ]] || die "no RPC support yet: scripts/bantam.sh build --rpc"
  echo "worker  : lending this GPU on $1:${2:-50052} to anyone who can reach that address; stop with Ctrl-C"
  exec "$BIN/ggml-rpc-server" -H "$1" -p "${2:-50052}" -c
}

# fetch REPO FILE DIR, from Hugging Face
fetch() {
  command -v aria2c >/dev/null || die "install aria2c"
  mkdir -p "$3"
  bash "$BANTAM/scripts/dl.sh" "$@"  # not executed directly: its #!/bin/bash does not exist on NixOS
}

check_sha256() {
  [[ -f "$1" ]] || die "no such file: $1"
  echo "$2  $1" | sha256sum --check --quiet || die "wrong checksum: delete $1 and download it again"
  echo "checksum ok: $1"
}

cpu_speed() {
  local dir
  for dir in "$ROOT/build-fast" "$BUILD"; do
    [[ -x "$dir/tf_cpu_speed" ]] || continue
    echo "$(threads) threads: $("$dir/tf_cpu_speed" "$(threads)") GB/s with one token per step, $("$dir/tf_cpu_speed" "$(threads)" 4) GB/s with four"
    return
  done
  die "not built (scripts/bantam.sh build-fast or build)"
}

cmd="${1:-}"; (($#)) && shift
case "$cmd" in
  build)
    need_submodule
    rpc=0
    [[ "${1:-}" != --rpc ]] || { rpc=1; shift; }
    (cd "$BANTAM" && ./build.sh "$@")
    ((rpc == 0)) || build_rpc
    build_plugin
    check ;;
  model)
    [[ -f "$MODEL" ]] || die "model not found: $MODEL (set MODEL=...)"
    mkdir -p "$(dirname "$TRUNK")"
    python3 "$ROOT/scripts/make_trunk_gguf.py" "$MODEL" "$TRUNK" ;;
  pack)
    ((CARDS > 0)) || die "no board bound to vfio-pci; set CARDS=N"
    [[ -x "$BUILD/fpga_pack_weights" ]] || die "not built (scripts/bantam.sh build)"
    "$BUILD/fpga_pack_weights" --model "$MODEL" --hotness "$(hotness)" --out-dir "$IMAGES" --cards "$CARDS" --hc-down-fpga-frac 0 \
      --hc-up-fpga-frac 0 --q4k-fpga-frac 0 --q6k-fpga-frac 0 --lm-fpga-frac 0 --bf16-fpga-frac 0 --f32-fpga-frac 0 "$@" ;;
  check) check ;;
  run) run "$@" ;;
  build-fast) build_fast "$@" ;;
  cluster) cluster "$@" ;;
  worker) worker "$@" ;;
  tune) python3 "$ROOT/scripts/tune.py" "$@" ;;
  muse) muse "$@" ;;
  build-glimmer15) exec python3 "$ROOT/scripts/glimmer15.py" build "$@" ;;
  embed) embed "$@" ;;
  speak) exec python3 "$ROOT/scripts/speak.py" "$@" ;;
  strata) exec python3 "$ROOT/scripts/strata.py" "$@" ;;
  trunk4) exec python3 "$ROOT/scripts/trunk4.py" "$@" ;;
  lora) exec python3 "$ROOT/scripts/lora.py" "$@" ;;
  ternary) exec python3 "$ROOT/scripts/ternary.py" "$@" ;;
  serve) CARDS="$CARDS" exec python3 "$ROOT/scripts/users.py" serve "$@" ;;
  users) python3 "$ROOT/scripts/users.py" "$@" ;;
  pools) exec python3 "$ROOT/scripts/pools.py" "$@" ;;
  dual) CARDS="$CARDS" exec python3 "$ROOT/scripts/dual.py" "$@" ;;
  board) CARDS="$CARDS" exec python3 "$ROOT/scripts/board.py" "$@" ;;
  cpu-speed) cpu_speed ;;
  hardware) exec python3 "$ROOT/scripts/hardware.py" "$@" ;;
  rusting) exec python3 "$ROOT/scripts/rusting.py" "$@" ;;
  bench) python3 "$ROOT/scripts/bench_tps.py" "$@" ;;
  measure) exec python3 "$ROOT/scripts/measure.py" "$@" ;;
  download) [[ "${1:-}" != neutts* ]] || exec python3 "$ROOT/scripts/speak.py" download "$@"
    need_submodule
    case "${1:-}" in
      muse-q4k)  # the boards take only this one. The checksums here and below are the hub's of 26 December 2026.
        [[ "${2:-}" == --verify-only ]] || fetch meta-models/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf "$MUSE_DIR"
        check_sha256 "$MUSE_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91 ;;
      # ternary feed-forward weights (HCHs), TQ1_0 repacks: GPUs through build-fast, the boards cannot take them
      muse-ternary) fetch HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF compat/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf "$MUSE_DIR" ;;
      muse | muse-ternary-hybrid)
        [[ "${2:-}" == --verify-only ]] || fetch HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF compat/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf "$MUSE_DIR"
        check_sha256 "$MUSE_DIR/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf" 8f3efe68862e4ab8109b3c3d32a09777354ab06ef7d9667323d2654aef6643fd ;;
      # IQ3_XXS (AtomicChat, Apache 2.0), 3 bit: fits a 12 GB card whole. The checksum is the hub's of 25 December 2026.
      muse-iq3) if [[ "${2:-}" != --verify-only ]]; then fetch AtomicChat/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-IQ3_XXS.gguf "$MUSE_DIR"; fi
        iq3="${3:-$MUSE_DIR/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf}"  # --verify-only [FILE]: check a file that is already there
        [[ -f "$iq3" ]] || die "no such file: $iq3"
        check_sha256 "$iq3" 53393fa7715f5e9b02cc9a0e6fddbb0d2ee751bfe32563ebb28d2c0796e1f7ff ;;
      muse-glimmer15)  # the engine of build-glimmer15: muse-fast's model file, and the tokenizer of Meta's packed repo (Apache 2.0)
        [[ "${2:-}" == --verify-only ]] || fetch ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF "${MUSE_FAST##*/}" "$MUSE_DIR"
        check_sha256 "$MUSE_FAST" 744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762
        tok="$MUSE_DIR/packed-int4"
        for f in tokenizer.json tokenizer_config.json chat_template.jinja; do
          [[ "${2:-}" == --verify-only ]] || fetch meta-models/Muse-Glimmer-1.5-30B-INT4 "$f" "$tok"
        done
        check_sha256 "$tok/tokenizer.json" c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d
        for f in tokenizer_config.json:1423a32f774322ffa8d7158c45783a7f3c2bc66a chat_template.jinja:57cf3bfd886ecc129d2a8e529c76fb7c83942915; do
          [[ "$(git hash-object "$tok/${f%:*}")" == "${f#*:}" ]] || die "wrong checksum: delete $tok/${f%:*} and download it again"
        done ;;
      muse-dflash) fetch meta-models/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf "$MUSE_DIR" ;;
      muse-fast)  # both Apache 2.0; the checksums are the hub's of 26 December 2026
        [[ "${2:-}" == --verify-only ]] || fetch ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF "${MUSE_FAST##*/}" "$MUSE_DIR"
        check_sha256 "$MUSE_FAST" 744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762
        [[ "${2:-}" == --verify-only ]] || fetch ARRANCORE/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM "${MUSE_DRAFT_SMALL##*/}" "$MUSE_DIR"
        check_sha256 "$MUSE_DRAFT_SMALL" e0642d7fee440b86a2426f4143ca257664e699ccbba25eae573be4aed22b649f ;;
      embed)  # Qwen3-Embedding-0.6B (Apache 2.0), many languages, 640 MB. The checksum is the hub's of 26 December 2026.
        [[ "${2:-}" == --verify-only ]] || fetch Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-Q8_0.gguf "$ROOT/models/embed"
        check_sha256 "$ROOT/models/embed/Qwen3-Embedding-0.6B-Q8_0.gguf" 06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439 ;;
      dflash2) fetch unsloth/Qwen4-35B-A3B-GGUF "MTP/$(basename "$DFLASH")" "$(dirname "$DFLASH")" ;;  # small draft model for --dflash
      *) (cd "$BANTAM" && scripts/setup_models.sh "${1:-UD-IQ3_XXS}") ;;
    esac ;;
  layers)
    ((CARDS > 0)) || die "no board bound to vfio-pci; set CARDS=N"
    python3 "$ROOT/scripts/bantam_layers.py" "$(ud_file "${1:-UD-IQ3_XXS}")" "$CARDS" "${CPU_SHARE:-0.5}" ;;
  update)
    need_submodule
    [[ -z "$(git -C "$BANTAM" status --porcelain)" ]] || die "third_party/bantam has local changes"
    old="$(git -C "$BANTAM" rev-parse HEAD)"
    git -C "$BANTAM" fetch -q origin main
    new="$(git -C "$BANTAM" rev-parse FETCH_HEAD)"
    [[ "$old" != "$new" ]] || { echo "already at Bantam's newest main ($old)"; exit 0; }
    # Bantam's build.sh applies its patches only to a clean llama.cpp tree: keep the old tree until the new one works
    rm -rf "$STATE/llama.cpp.old"
    [[ -d "$LLAMA" ]] && mkdir -p "$STATE" && mv "$LLAMA" "$STATE/llama.cpp.old"
    git -C "$BANTAM" checkout -q --detach "$new"
    if (cd "$BANTAM" && ./build.sh "$@") && build_plugin && check; then
      rm -rf "$STATE/llama.cpp.old"
      echo "Bantam updated: ${old:0:10} -> ${new:0:10}. Commit the new pin: git add third_party/bantam && git commit"
    else
      git -C "$BANTAM" checkout -q --detach "$old"
      rm -rf "$LLAMA"
      if [[ -d "$STATE/llama.cpp.old" ]]; then mv "$STATE/llama.cpp.old" "$LLAMA"; build_plugin >/dev/null || true; fi
      die "Bantam ${new:0:10} does not work with the plugin; back at ${old:0:10}"
    fi ;;
  *) sed -n '2,/^set -/{/^#/s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
