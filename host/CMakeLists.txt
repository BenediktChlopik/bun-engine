cmake_minimum_required(VERSION 3.28)
project(bun_engine_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BUN_ENGINE_ENABLE_THINLTO "Enable ThinLTO with lld-link" OFF)
option(BUN_ENGINE_PGO_GEN "Build with LLVM PGO instrumentation" OFF)
option(BUN_ENGINE_PGO_USE "Build with LLVM PGO profile" OFF)
set(BUN_ENGINE_PGO_PROFILE "" CACHE FILEPATH "Path to merged .profdata file for PGO")
option(BUN_ENGINE_ENABLE_ASAN "Enable AddressSanitizer" OFF)
set(BUN_ENGINE_LLAMA_DIR "E:/Projects/llama.cpp" CACHE PATH "External llama.cpp oracle checkout")
set(BUN_ENGINE_LLAMA_BUILD_DIR "E:/Projects/llama.cpp/build-tf-qsa" CACHE PATH "External llama.cpp build dir")
option(BUN_ENGINE_BUILD_ORACLE_TOOLS "Build oracle/hotness extraction tools linked against llama.dll" ON)
option(BUN_ENGINE_CUDA "Build the NVIDIA GPU backend (--gpu, docs/gpu-pool.md); needs the CUDA toolkit" OFF)
option(BUN_ENGINE_BUILD_FPGA_TOOLS "Build FPGA 1768 Hardware Lab probe/driver tools" ON)
set(BUN_ENGINE_LAB_DIR "E:/Projects/MS-FPGA1768-Hardware-Lab" CACHE PATH "External MS-FPGA1768-Hardware-Lab checkout")

set(BUN_ENGINE_XBYAK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/xbyak")

add_library(bun_engine_compile_opts INTERFACE)
target_include_directories(bun_engine_compile_opts INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${BUN_ENGINE_XBYAK_DIR}"
)

if (MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    target_compile_definitions(bun_engine_compile_opts INTERFACE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
    target_compile_options(bun_engine_compile_opts INTERFACE
        /W4
        /EHsc
        /Zc:__cplusplus
        $<$<CXX_COMPILER_ID:Clang>:-march=haswell>
        $<$<CXX_COMPILER_ID:Clang>:-mavx2>
        $<$<CXX_COMPILER_ID:Clang>:-mfma>
        $<$<CXX_COMPILER_ID:Clang>:-mf16c>
        $<$<CXX_COMPILER_ID:Clang>:-mbmi2>
        $<$<CXX_COMPILER_ID:Clang>:-Wno-unused-parameter>
        $<$<AND:$<CXX_COMPILER_ID:Clang>,$<CONFIG:Release>>:/clang:-O3>
        # fast contraction everywhere, except where a file opts out with
        # `#pragma clang fp contract(off)` (the WP-1.2 oracle-parity kernels mirror
        # the MSVC /fp:precise llama.cpp build, which never fuses a*b+c implicitly)
        $<$<AND:$<CXX_COMPILER_ID:Clang>,$<CONFIG:Release>>:/clang:-ffp-contract=fast-honor-pragmas>
    )
    if (BUN_ENGINE_ENABLE_THINLTO AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(bun_engine_compile_opts INTERFACE -flto=thin)
        target_link_options(bun_engine_compile_opts INTERFACE /OPT:REF /OPT:ICF)
    endif()
    if (BUN_ENGINE_PGO_GEN AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(bun_engine_compile_opts INTERFACE -fprofile-instr-generate)
        target_link_options(bun_engine_compile_opts INTERFACE -fprofile-instr-generate)
    endif()
    if (BUN_ENGINE_PGO_USE AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        if (NOT BUN_ENGINE_PGO_PROFILE)
            message(FATAL_ERROR "BUN_ENGINE_PGO_USE=ON requires BUN_ENGINE_PGO_PROFILE=<path.profdata>")
        endif()
        target_compile_options(bun_engine_compile_opts INTERFACE "-fprofile-instr-use=${BUN_ENGINE_PGO_PROFILE}")
    endif()
    if (BUN_ENGINE_ENABLE_ASAN AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(bun_engine_compile_opts INTERFACE -fsanitize=address)
        target_link_options(bun_engine_compile_opts INTERFACE -fsanitize=address)
    endif()
else()
    # Linux (clang or gcc). Same numerics policy as the clang-cl build: contraction only where a file does not
    # opt out with `#pragma clang fp contract(off)`. gcc has no such pragma handling, so clang is required
    # for the bit-exact oracle-parity kernels.
    target_compile_options(bun_engine_compile_opts INTERFACE
        -Wall -Wextra -Wno-unused-parameter
        -march=haswell -mavx2 -mfma -mf16c -mbmi2
        -include bun_engine/compat_linux.hpp  # _aligned_malloc / _aligned_free
        $<$<CONFIG:Release>:-O3>
        $<$<AND:$<COMPILE_LANG_AND_ID:CXX,Clang>,$<CONFIG:Release>>:-ffp-contract=fast-honor-pragmas>
    )
    if (NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(WARNING "bun-engine needs clang on Linux for bit-exact kernels (fp contract pragmas); "
                        "configure with -DCMAKE_CXX_COMPILER=clang++")
    endif()
    if (BUN_ENGINE_ENABLE_THINLTO AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(bun_engine_compile_opts INTERFACE -flto=thin)
        target_link_options(bun_engine_compile_opts INTERFACE -flto=thin)
    endif()
    if (BUN_ENGINE_PGO_GEN AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(bun_engine_compile_opts INTERFACE -fprofile-instr-generate)
        target_link_options(bun_engine_compile_opts INTERFACE -fprofile-instr-generate)
    endif()
    if (BUN_ENGINE_PGO_USE AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        if (NOT BUN_ENGINE_PGO_PROFILE)
            message(FATAL_ERROR "BUN_ENGINE_PGO_USE=ON requires BUN_ENGINE_PGO_PROFILE=<path.profdata>")
        endif()
        target_compile_options(bun_engine_compile_opts INTERFACE "-fprofile-instr-use=${BUN_ENGINE_PGO_PROFILE}")
    endif()
    if (BUN_ENGINE_ENABLE_ASAN)
        target_compile_options(bun_engine_compile_opts INTERFACE -fsanitize=address)
        target_link_options(bun_engine_compile_opts INTERFACE -fsanitize=address)
    endif()
    # no find_package(Threads): its probe failed on NixOS (issue 5); every Linux compiler takes -pthread
    target_compile_options(bun_engine_compile_opts INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-pthread>)
    target_link_options(bun_engine_compile_opts INTERFACE -pthread)
endif()

enable_testing()

# WP-0.1 toolchain + AVX2 + Xbyak smoke test
add_executable(test_multicard
    tests/test_multicard.cpp
    src/fpga_packer.cpp
    src/fpga/multi_accelerator.cpp
)
target_link_libraries(test_multicard PRIVATE bun_engine_fpga1768)
add_test(NAME multicard COMMAND test_multicard)

add_executable(test_ctx256k
    tests/test_ctx256k.cpp
)
target_link_libraries(test_ctx256k PRIVATE bun_engine_core)
add_test(NAME ctx256k COMMAND test_ctx256k)

add_executable(test_gpu_pool
    tests/test_gpu_pool.cpp
)
target_link_libraries(test_gpu_pool PRIVATE bun_engine_fpga1768)
add_test(NAME gpu_pool COMMAND test_gpu_pool)

add_executable(test_balance
    tests/test_balance.cpp
)
target_link_libraries(test_balance PRIVATE bun_engine_fpga1768)
add_test(NAME balance COMMAND test_balance)

add_executable(test_toolchain_smoke
    tests/test_toolchain_smoke.cpp
)
target_link_libraries(test_toolchain_smoke PRIVATE bun_engine_compile_opts)
add_test(NAME toolchain_smoke COMMAND test_toolchain_smoke)

# WP-1.1 core: zero-copy GGUF loader + Qwen4 weight binding, spin-barrier thread pool
set(BUN_ENGINE_MODEL_GGUF "${CMAKE_CURRENT_SOURCE_DIR}/../models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
    CACHE FILEPATH "Target model GGUF used by real-model tests")

add_library(bun_engine_core STATIC
    src/gguf_loader.cpp
    src/thread_pool.cpp
    # WP-1.2 reference forward pass (pure C++20 + AVX2; no llama/ggml linkage)
    src/state_cache.cpp
    src/engine.cpp
    src/expert_counts.cpp
    src/ple_lookup.cpp
    src/kernels/gemv_avx2.cpp
    src/kernels/fwht512.cpp
    src/kernels/norm_rope_hc.cpp
    src/kernels/gdn_f32.cpp
    src/kernels/qsa_sparse_fa.cpp
    src/kernels/bf16_for32.cpp
    # WP-1.3b Xbyak PTQ1_0 microkernels (header-only Xbyak, still no llama/ggml linkage) + routed MoE
    src/xbyak/ptq1_jit.cpp
    src/moe_ptq1.cpp
    # WP-1.3c Xbyak trunk microkernels (BF16 / F32 / Q4_K / Q6_K) + fused projection dispatcher
    src/xbyak/bf16_jit.cpp
    src/xbyak/q4k_q6k_jit.cpp
    src/xbyak/trunk_jit.cpp
    src/trunk_gemm.cpp
    # WP-1.5 prefix snapshot (state_cache.cpp), n-gram speculative decoding, standalone BPE tokenizer
    src/speculative.cpp
    src/tokenizer.cpp
)
target_link_libraries(bun_engine_core PUBLIC bun_engine_compile_opts)
if (WIN32)
    target_link_libraries(bun_engine_core PUBLIC Synchronization)  # WaitOnAddress / WakeByAddressAll
endif()

add_executable(test_gguf_and_pool
    tests/test_gguf_and_pool.cpp
)
target_link_libraries(test_gguf_and_pool PRIVATE bun_engine_core)
if (WIN32)
    target_link_libraries(test_gguf_and_pool PRIVATE psapi)
endif()
target_compile_definitions(test_gguf_and_pool PRIVATE "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\"")
add_test(NAME gguf_and_pool COMMAND test_gguf_and_pool "${BUN_ENGINE_MODEL_GGUF}")

# WP-1.2 layer-by-layer + greedy-token parity against the llama.cpp oracle dumps
set(BUN_ENGINE_ORACLE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../runs/oracle"
    CACHE PATH "Oracle dump root (runs/oracle) produced by tools/oracle_dumper")
add_executable(test_layer_oracle
    tests/test_layer_oracle.cpp
)
target_link_libraries(test_layer_oracle PRIVATE bun_engine_core)
if (WIN32)
    target_link_libraries(test_layer_oracle PRIVATE psapi)
endif()
target_compile_definitions(test_layer_oracle PRIVATE
    "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\""
    "BUN_ENGINE_ORACLE_ROOT=\"${BUN_ENGINE_ORACLE_ROOT}\""
)
add_test(NAME layer_oracle_short
    COMMAND test_layer_oracle --model "${BUN_ENGINE_MODEL_GGUF}" --oracle-dir "${BUN_ENGINE_ORACLE_ROOT}/short")
add_test(NAME layer_oracle_ctx4k
    COMMAND test_layer_oracle --model "${BUN_ENGINE_MODEL_GGUF}" --oracle-dir "${BUN_ENGINE_ORACLE_ROOT}/ctx4k")
add_test(NAME layer_oracle_ctx8k
    COMMAND test_layer_oracle --model "${BUN_ENGINE_MODEL_GGUF}" --oracle-dir "${BUN_ENGINE_ORACLE_ROOT}/ctx8k" --optional)
set_tests_properties(layer_oracle_short PROPERTIES TIMEOUT 1800)
set_tests_properties(layer_oracle_ctx4k layer_oracle_ctx8k PROPERTIES TIMEOUT 7200 LABELS long)

# WP-1.3a kernel parity: optimized QSA scoring / exact Top-K / GQA-8 FA == reference kernels, bit for bit
add_executable(test_qsa_kernels
    tests/test_qsa_kernels.cpp
)
target_link_libraries(test_qsa_kernels PRIVATE bun_engine_core)
add_test(NAME qsa_kernels COMMAND test_qsa_kernels)

# WP-1.3b Xbyak PTQ1_0 kernels: bit-exact parity vs the WP-1.2 reference (+ --bench micro-benchmarks)
add_executable(test_ptq1_xbyak
    tests/test_ptq1_xbyak.cpp
)
target_link_libraries(test_ptq1_xbyak PRIVATE bun_engine_core)
target_compile_definitions(test_ptq1_xbyak PRIVATE "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\"")
add_test(NAME ptq1_xbyak COMMAND test_ptq1_xbyak --model "${BUN_ENGINE_MODEL_GGUF}")
set_tests_properties(ptq1_xbyak PROPERTIES TIMEOUT 1800)

# WP-1.3c Xbyak trunk kernels + fused dispatcher + hc/GDN fusions: bit-exact parity vs the WP-1.2
# reference, the M5 row-range seam (+ --bench micro-benchmarks, --sweep, --dump-code for llvm-mca)
add_executable(test_trunk_xbyak
    tests/test_trunk_xbyak.cpp
)
target_link_libraries(test_trunk_xbyak PRIVATE bun_engine_core)
target_compile_definitions(test_trunk_xbyak PRIVATE "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\"")
add_test(NAME trunk_xbyak COMMAND test_trunk_xbyak --model "${BUN_ENGINE_MODEL_GGUF}")
set_tests_properties(trunk_xbyak PROPERTIES TIMEOUT 1800)

# WP-1.3a kernel micro-benchmark (cold-DRAM 64k indexer / Top-K / FA phase timings; no model)
add_executable(bench_qsa_kernels
    tests/bench_qsa_kernels.cpp
)
target_link_libraries(bench_qsa_kernels PRIVATE bun_engine_core)

# WP-1.3a decode benchmark: per-op QPC profile at synthetic long context on the real weights
add_executable(bench_decode_profile
    tests/bench_decode_profile.cpp
)
target_link_libraries(bench_decode_profile PRIVATE bun_engine_core)  # + bun_engine_fpga1768 (WP-3.1b, below)
if (WIN32)
    target_link_libraries(bench_decode_profile PRIVATE psapi)
endif()
target_compile_definitions(bench_decode_profile PRIVATE "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\"")
add_test(NAME bench_decode_profile_smoke
    COMMAND bench_decode_profile --model "${BUN_ENGINE_MODEL_GGUF}" --ctx 2048 --steps 4 --reps 1 --warmup 1)
set_tests_properties(bench_decode_profile_smoke PROPERTIES TIMEOUT 1800 LABELS bench)

# WP-1.5 standalone CLI (tokenizer + prefill + snapshot + B = 1 / n-gram speculative greedy decode)
add_executable(bun-engine
    src/main.cpp
)
target_link_libraries(bun-engine PRIVATE bun_engine_core)  # + bun_engine_fpga1768 (WP-3.1b, below)
if (WIN32)
    target_link_libraries(bun-engine PRIVATE psapi)
endif()
target_compile_definitions(bun-engine PRIVATE "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\"")

# WP-1.5 tokenizer parity, prefix snapshot round trip and B = 4 n-gram speculative losslessness
# tracked prompt of the CLI smoke tests (the oracle `short` prompt)
set(BUN_ENGINE_SHORT_PROMPT "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/short_prompt.txt")
set(BUN_ENGINE_SNAPSHOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../runs/snapshots"
    CACHE PATH "Where the WP-1.5 tests write TFSS snapshots")
add_executable(test_snapshot_and_spec
    tests/test_snapshot_and_spec.cpp
)
target_link_libraries(test_snapshot_and_spec PRIVATE bun_engine_core)
if (WIN32)
    target_link_libraries(test_snapshot_and_spec PRIVATE psapi)
endif()
target_compile_definitions(test_snapshot_and_spec PRIVATE
    "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\""
    "BUN_ENGINE_ORACLE_ROOT=\"${BUN_ENGINE_ORACLE_ROOT}\""
    "BUN_ENGINE_SNAPSHOT_DIR=\"${BUN_ENGINE_SNAPSHOT_DIR}\""
)
add_test(NAME tokenizer_parity COMMAND test_snapshot_and_spec --only tokenizer)
add_test(NAME snapshot_and_spec COMMAND test_snapshot_and_spec)
set_tests_properties(tokenizer_parity PROPERTIES TIMEOUT 600)
set_tests_properties(snapshot_and_spec PROPERTIES TIMEOUT 7200 LABELS long)
# CLI smoke: prefill + snapshot save + speculative decode, then snapshot load + B = 1 decode
add_test(NAME cli_spec_snapshot_save
    COMMAND bun-engine --model "${BUN_ENGINE_MODEL_GGUF}" --prompt-file "${BUN_ENGINE_SHORT_PROMPT}"
            --n-ctx 512 --n-gen 16 --spec-ngram 3 --no-stop --snapshot-save "${BUN_ENGINE_SNAPSHOT_DIR}/cli_short.tfss")
add_test(NAME cli_snapshot_load
    COMMAND bun-engine --model "${BUN_ENGINE_MODEL_GGUF}" --snapshot-load "${BUN_ENGINE_SNAPSHOT_DIR}/cli_short.tfss"
            --n-ctx 512 --n-gen 16 --no-stop --profile)
set_tests_properties(cli_spec_snapshot_save cli_snapshot_load PROPERTIES TIMEOUT 900)
set_tests_properties(cli_snapshot_load PROPERTIES DEPENDS cli_spec_snapshot_save)
# M6 (WP-4.0): answering an appended question from a restored snapshot == continuing directly in one process
# (prompt -> --snapshot-save -> --append-prompt-file segment -> decode), every token and logits row (--trace-strict)
add_test(NAME cli_append_direct
    COMMAND bun-engine --model "${BUN_ENGINE_MODEL_GGUF}" --prompt-file "${BUN_ENGINE_SHORT_PROMPT}"
            --n-ctx 512 --n-gen 12 --no-stop --snapshot-save "${BUN_ENGINE_SNAPSHOT_DIR}/cli_append.tfss"
            --append-prompt-file "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/append_question.txt"
            --trace-out "${BUN_ENGINE_SNAPSHOT_DIR}/cli_append_direct.trace")
add_test(NAME cli_append_from_snapshot
    COMMAND bun-engine --model "${BUN_ENGINE_MODEL_GGUF}" --snapshot-load "${BUN_ENGINE_SNAPSHOT_DIR}/cli_append.tfss"
            --prompt-file "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/append_question.txt" --n-ctx 512 --n-gen 12 --no-stop
            --trace-ref "${BUN_ENGINE_SNAPSHOT_DIR}/cli_append_direct.trace" --trace-strict)
set_tests_properties(cli_append_direct cli_append_from_snapshot PROPERTIES TIMEOUT 900)
set_tests_properties(cli_append_from_snapshot PROPERTIES DEPENDS cli_append_direct)
# M6: synthetic 131,072-token snapshot (the full 128k Q8 KV slice, ~1.7 GB on disk): digest round trip, foreign-model
# and smaller-max_ctx refusals
add_test(NAME snapshot_synthetic_128k COMMAND test_snapshot_and_spec --only snap128k --reps 2)
set_tests_properties(snapshot_synthetic_128k PROPERTIES TIMEOUT 3600 LABELS long)

# WP-2.1 frozen FPGA 1768 ABI: 72-byte DDR4 packers, 4.50 GiB DDR4 map, golden vectors
set(BUN_ENGINE_GOLDEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../runs/fpga-golden"
    CACHE PATH "WP-2.1 DDR4 map + golden vector output (runs/fpga-golden)")
add_library(bun_engine_fpga STATIC
    src/fpga_packer.cpp
    # WP-3.1b pre-packed DDR4 images (ch0.bin / ch1.bin / manifest.json, XXH64 piece hashes)
    src/fpga_image.cpp
)
target_link_libraries(bun_engine_fpga PUBLIC bun_engine_core)

add_executable(fpga_pack_weights
    tools/fpga_pack_weights.cpp
)
target_link_libraries(fpga_pack_weights PRIVATE bun_engine_fpga)
target_compile_definitions(fpga_pack_weights PRIVATE
    "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\""
    "BUN_ENGINE_ORACLE_ROOT=\"${BUN_ENGINE_ORACLE_ROOT}\""
    "BUN_ENGINE_GOLDEN_DIR=\"${BUN_ENGINE_GOLDEN_DIR}\""
)

add_executable(fpga_export_golden
    tools/fpga_export_golden.cpp
)
target_link_libraries(fpga_export_golden PRIVATE bun_engine_fpga)
if (WIN32)
    target_link_libraries(fpga_export_golden PRIVATE psapi)
endif()
target_compile_definitions(fpga_export_golden PRIVATE
    "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\""
    "BUN_ENGINE_ORACLE_ROOT=\"${BUN_ENGINE_ORACLE_ROOT}\""
    "BUN_ENGINE_GOLDEN_DIR=\"${BUN_ENGINE_GOLDEN_DIR}\""
)

add_executable(test_fpga_packer
    tests/test_fpga_packer.cpp
)
target_link_libraries(test_fpga_packer PRIVATE bun_engine_fpga)
target_compile_definitions(test_fpga_packer PRIVATE
    "BUN_ENGINE_SV_PKG=\"${CMAKE_CURRENT_SOURCE_DIR}/../fpga/rtl/tf_abi_pkg.sv\""
    "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\""
    "BUN_ENGINE_ORACLE_ROOT=\"${BUN_ENGINE_ORACLE_ROOT}\""
    "BUN_ENGINE_GOLDEN_DIR=\"${BUN_ENGINE_GOLDEN_DIR}\""
)
# map + full pack/unpack verification, golden export, then the packer test (replays the vectors)
add_test(NAME fpga_pack_weights
    COMMAND fpga_pack_weights --model "${BUN_ENGINE_MODEL_GGUF}" --verify)
add_test(NAME fpga_export_golden
    COMMAND fpga_export_golden --model "${BUN_ENGINE_MODEL_GGUF}")
add_test(NAME fpga_packer COMMAND test_fpga_packer --model "${BUN_ENGINE_MODEL_GGUF}")
set_tests_properties(fpga_pack_weights fpga_export_golden fpga_packer PROPERTIES TIMEOUT 3600)
set_tests_properties(fpga_export_golden PROPERTIES DEPENDS fpga_pack_weights)
set_tests_properties(fpga_packer PROPERTIES DEPENDS "fpga_pack_weights;fpga_export_golden")

# WP-3.1a FPGA 1768 user-space driver backend: transport (Win32 driver 1.1 / offline mock tf_shell),
# descriptor ring, Fpga1768Backend (50/50 trunk + lm_head TP, Hit/Miss MoE), Gate G4 steps
add_library(bun_engine_fpga1768 STATIC
    src/fpga/fpga_transport.cpp
    $<$<BOOL:${WIN32}>:src/fpga/transport_win32.cpp>
    $<$<NOT:$<BOOL:${WIN32}>>:src/fpga/transport_vfio.cpp>
    src/fpga/transport_mock.cpp
    src/fpga/fpga1768_backend.cpp
    src/fpga/multi_accelerator.cpp
    src/fpga/gate_g4.cpp
    # WP-3.1b CLI integration (--fpga / --fpga-mock / --fpga-images, telemetry, temperature)
    src/fpga/fpga_session.cpp
    src/balance.cpp
)
target_link_libraries(bun_engine_fpga1768 PUBLIC bun_engine_fpga)
if (BUN_ENGINE_CUDA)
    enable_language(CUDA)
    if (NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75)  # GTX 1660 / 1660 Ti / 1660 Super (Turing TU116)
    endif()
    add_library(bun_engine_cuda STATIC src/cuda/cuda_backend.cu)
    set_target_properties(bun_engine_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_include_directories(bun_engine_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(bun_engine_cuda PUBLIC bun_engine_fpga)
    target_link_libraries(bun_engine_fpga1768 PUBLIC bun_engine_cuda)
    target_compile_definitions(bun_engine_fpga1768 PUBLIC BUN_ENGINE_HAVE_CUDA=1)
endif()
if (EXISTS "${BUN_ENGINE_LAB_DIR}/projects/02_pcie_pio/driver/pcie_bar.h")
    target_include_directories(bun_engine_fpga1768 SYSTEM PRIVATE "${BUN_ENGINE_LAB_DIR}/projects/02_pcie_pio/driver")
    target_compile_definitions(bun_engine_fpga1768 PRIVATE BUN_ENGINE_HAVE_PCIE_BAR_H)
    target_link_libraries(bun_engine_fpga1768 PUBLIC setupapi)
endif()

# WP-3.1b: the CLI and the decode benchmark drive the FPGA backend (--fpga / --fpga-mock / --fpga-images)
foreach(_t bun-engine bench_decode_profile)
    target_link_libraries(${_t} PRIVATE bun_engine_fpga1768)
    target_compile_definitions(${_t} PRIVATE "BUN_ENGINE_ORACLE_ROOT=\"${BUN_ENGINE_ORACLE_ROOT}\"")
endforeach()

# Image input: the model's vision tower (mmproj GGUF: 27-layer ViT + 2x2 merger), bit-exact to the oracle's mtmd
# library, with stb_image (third_party/stb, the oracle's decoder) and the Pillow fixed-point resize. A separate
# library: text-only executables do not link it, and nothing of it runs unless an image is encoded.
add_library(bun_engine_vision STATIC
    src/vision/image_io.cpp
    src/vision/vision_kernels.cpp
    src/vision/vision_tower.cpp
)
target_include_directories(bun_engine_vision SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../third_party")
target_link_libraries(bun_engine_vision PUBLIC bun_engine_core)
# preprocessing unit tests; with --oracle-dir the tower's embeddings and intermediate tensors against an
# oracle_dumper --mmproj --image --vit-dump directory (the mmproj path is read from its manifest)
add_executable(test_vision
    tests/test_vision.cpp
)
target_link_libraries(test_vision PRIVATE bun_engine_vision)
target_compile_definitions(test_vision PRIVATE "BUN_ENGINE_REPO_ROOT=\"${CMAKE_CURRENT_SOURCE_DIR}/..\"")
add_test(NAME vision_unit COMMAND test_vision)
# Oracle dumps of the three vision cases (runs/oracle/vision_*, written by oracle_dumper --mmproj --image --vit-dump
# from tests/data/vision_test.{png,jpg} + vision_prompt.txt): PNG with the Q8_0 projector, JPEG with the image cut
# into two ubatches, the F16 projector with the picture scaled down to 60 tokens.
#   vision_tower_*  the host tower against the oracle's embeddings and intermediate tensors (bit for bit)
#   vision_trunk_*  the engine fed those embeddings: image batch, following text batch, greedy tokens
foreach(_case png_q8 jpg_q8_b128 png_f16_t64)
    add_test(NAME vision_tower_${_case}
        COMMAND test_vision --oracle-dir "${BUN_ENGINE_ORACLE_ROOT}/vision_${_case}" --optional)
    add_test(NAME vision_trunk_${_case}
        COMMAND test_layer_oracle --model "${BUN_ENGINE_MODEL_GGUF}" --oracle-dir "${BUN_ENGINE_ORACLE_ROOT}/vision_${_case}" --optional)
    set_tests_properties(vision_tower_${_case} PROPERTIES TIMEOUT 900)
    set_tests_properties(vision_trunk_${_case} PROPERTIES TIMEOUT 1800)
endforeach()

# OpenAI-compatible HTTP server (bun-engine-server.exe): Winsock HTTP/1.1 + SSE, the Qwen4 chat template in C++
# (reasoning efforts, XML tool calls), sampling + lossless n-gram speculation, and the three-layer prefix reuse
# (live state, RAM recurrent checkpoints, size-bounded disk snapshot cache). Started by scripts/start_server.ps1.
add_library(bun_engine_server_lib STATIC
    src/server/chat_template.cpp
    src/server/prefix_cache.cpp
    src/server/http.cpp
    # image content parts (--mmproj): data: URL -> identity + token grid, then the vision tower on demand
    src/server/vision_service.cpp
)
# bun_engine_fpga: XXH64 (fpga_image.hpp), the identity of an image's bytes
target_link_libraries(bun_engine_server_lib PUBLIC bun_engine_core bun_engine_vision bun_engine_fpga)
if (WIN32)
    target_link_libraries(bun_engine_server_lib PUBLIC ws2_32)
endif()
add_executable(bun-engine-server
    src/server/server_main.cpp
)
target_link_libraries(bun-engine-server PRIVATE bun_engine_server_lib bun_engine_fpga1768)
if (WIN32)
    target_link_libraries(bun-engine-server PRIVATE psapi)
endif()
target_compile_definitions(bun-engine-server PRIVATE
    "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\""
    "BUN_ENGINE_ORACLE_ROOT=\"${BUN_ENGINE_ORACLE_ROOT}\""
)
# JSON, chat template vs Jinja2 goldens of the GGUF's template, output parser, disk prefix cache (LRU budget);
# maps the GGUF for its tokenizer only (no weights are read, no engine is built)
add_executable(test_server_chat
    tests/test_server_chat.cpp
)
target_link_libraries(test_server_chat PRIVATE bun_engine_server_lib)
target_compile_definitions(test_server_chat PRIVATE
    "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\""
    "BUN_ENGINE_CHAT_CASES=\"${CMAKE_CURRENT_SOURCE_DIR}/tests/data/chat_template_cases.json\""
    "BUN_ENGINE_TEST_TMP=\"${CMAKE_BINARY_DIR}/test-server-chat\""
)
add_test(NAME server_chat COMMAND test_server_chat)
set_tests_properties(server_chat PROPERTIES TIMEOUT 600)

add_executable(fpga_gate_g4_verify
    tools/fpga_gate_g4_verify.cpp
)
target_link_libraries(fpga_gate_g4_verify PRIVATE bun_engine_fpga1768)
target_compile_definitions(fpga_gate_g4_verify PRIVATE "BUN_ENGINE_GOLDEN_DIR=\"${BUN_ENGINE_GOLDEN_DIR}\"")

# new core (fpga/rtl/nc): speed of the probe bitstream, board-to-board latency
if (NOT WIN32)
    add_executable(nc_probe tools/nc_probe.cpp)
    target_link_libraries(nc_probe PRIVATE bun_engine_fpga1768)
    target_include_directories(nc_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../fpga/sim/nc")
    target_compile_options(nc_probe PRIVATE -ffp-contract=off)
    add_test(NAME nc_probe_mock COMMAND nc_probe --mock)
endif()

add_executable(test_fpga1768_backend
    tests/test_fpga1768_backend.cpp
)
target_link_libraries(test_fpga1768_backend PRIVATE bun_engine_fpga1768)
if (WIN32)
    target_link_libraries(test_fpga1768_backend PRIVATE psapi)
endif()
target_compile_definitions(test_fpga1768_backend PRIVATE
    "BUN_ENGINE_MODEL_GGUF=\"${BUN_ENGINE_MODEL_GGUF}\""
    "BUN_ENGINE_ORACLE_ROOT=\"${BUN_ENGINE_ORACLE_ROOT}\""
    "BUN_ENGINE_GOLDEN_DIR=\"${BUN_ENGINE_GOLDEN_DIR}\""
)
# a board that overheats or does not answer is not used again (mock boards only)
add_executable(test_board_guard tests/test_board_guard.cpp)
target_link_libraries(test_board_guard PRIVATE bun_engine_fpga1768)
add_test(NAME board_guard COMMAND test_board_guard)
# offline only (MockFpgaTransport): never opens the live board
add_test(NAME fpga_gate_g4_mock COMMAND fpga_gate_g4_verify --mock)
add_test(NAME fpga1768_backend COMMAND test_fpga1768_backend --model "${BUN_ENGINE_MODEL_GGUF}")
set_tests_properties(fpga_gate_g4_mock fpga1768_backend PROPERTIES TIMEOUT 3600)
set_tests_properties(fpga_gate_g4_mock fpga1768_backend PROPERTIES DEPENDS fpga_export_golden)
# WP-3.1b: rebalanced split + pre-packed images (writes ~4.8 GB to the build dir) + residency check +
# MoE host share on the mock, bit-identical to the host-only engine
add_test(NAME fpga1768_images_split
    COMMAND test_fpga1768_backend --model "${BUN_ENGINE_MODEL_GGUF}" --skip-golden --variant-only --n-gen 16
            --images-dir "${CMAKE_BINARY_DIR}/fpga-images-test")
set_tests_properties(fpga1768_images_split PROPERTIES TIMEOUT 3600 LABELS long DEPENDS fpga_export_golden)
# WP-3.2 (ADR 0007): decode <-> 100% K-quant prefill map switch on the mock (shared expert region, MAP_HASH,
# read-back rejection, DDR4 contents); prefill on the prefill map -> switch -> decode bit-identical to host-only
add_test(NAME fpga1768_phase_switch
    COMMAND test_fpga1768_backend --model "${BUN_ENGINE_MODEL_GGUF}" --skip-golden --phase-only --n-gen 16)
set_tests_properties(fpga1768_phase_switch PROPERTIES TIMEOUT 3600 DEPENDS fpga_export_golden)
# WP-3.3: interleaved micro-batch prefill (Host || FPGA pipeline) on a mixed-split prefill map, mock M3 numerics:
# micro-batched == serial == host-only for every logits row, a 500-token multi-chunk prompt and greedy decode
add_test(NAME fpga1768_microbatch
    COMMAND test_fpga1768_backend --model "${BUN_ENGINE_MODEL_GGUF}" --skip-golden --mb-only --n-gen 8)
set_tests_properties(fpga1768_microbatch PROPERTIES TIMEOUT 3600)

# WP-0.2b / WP-0.3 oracle + expert-hotness extraction tool (links the external llama.cpp oracle build)
if (BUN_ENGINE_BUILD_ORACLE_TOOLS)
    add_executable(oracle_dumper
        tools/oracle_dumper.cpp
    )
    target_include_directories(oracle_dumper SYSTEM PRIVATE
        "${BUN_ENGINE_LLAMA_DIR}/include"
        "${BUN_ENGINE_LLAMA_DIR}/ggml/include"
        "${BUN_ENGINE_LLAMA_DIR}/tools/mtmd"
    )
    target_link_libraries(oracle_dumper PRIVATE
        bun_engine_compile_opts
        # the oracle's vision tower and image-chunk decode (--mmproj / --image)
        "${BUN_ENGINE_LLAMA_BUILD_DIR}/tools/mtmd/mtmd.lib"
        "${BUN_ENGINE_LLAMA_BUILD_DIR}/src/llama.lib"
        "${BUN_ENGINE_LLAMA_BUILD_DIR}/ggml/src/ggml.lib"
        "${BUN_ENGINE_LLAMA_BUILD_DIR}/ggml/src/ggml-base.lib"
    )
endif()

# WP-1.4 PGO: the profile is trained on bun_engine_core + bench_decode_profile + bun-engine only.
# Every other executable's `main` shares its name with the two profiled `main` records but not
# their CFG hash, so clang reports "1 function has mismatched data" once per such TU. Silence
# exactly that diagnostic on the untrained test/tool TUs; the core library, the bench and the CLI
# keep it, so a genuinely stale profile still breaks the zero-warning build.
if (BUN_ENGINE_PGO_USE AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(_tf_pgo_untrained
        test_toolchain_smoke test_gguf_and_pool test_layer_oracle test_qsa_kernels test_ptq1_xbyak
        test_trunk_xbyak bench_qsa_kernels test_snapshot_and_spec fpga_pack_weights fpga_export_golden
        test_fpga_packer fpga_gate_g4_verify test_fpga1768_backend bun-engine-server test_server_chat)
    if (BUN_ENGINE_BUILD_ORACLE_TOOLS)
        list(APPEND _tf_pgo_untrained oracle_dumper)
    endif()
    foreach(_t IN LISTS _tf_pgo_untrained)
        target_compile_options(${_t} PRIVATE -Wno-profile-instr-out-of-date)
    endforeach()
    # The FPGA libraries (WP-2.1 packers, WP-3.1a transport / ring / backend / Gate G4) never run in
    # the PGO training workload, so their files have no profile records at all.
    # ... and neither do the server sources or the vision tower
    foreach(_t bun_engine_fpga bun_engine_fpga1768 bun_engine_server_lib bun-engine-server test_server_chat
               bun_engine_vision test_vision)
        target_compile_options(${_t} PRIVATE -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date)
    endforeach()
endif()

# llama.cpp on the GPU + routed experts on the FPGAs (docs/bun-engine.md): libggml-bun-engine.so, an out-of-tree ggml
# backend. Built against our llama.cpp tree (its ggml headers and libggml-base.so); nothing in that tree is changed.
set(BUN_ENGINE_LLAMA "" CACHE PATH "built llama.cpp directory (runs/llama.cpp); empty = no plugin")
if (BUN_ENGINE_LLAMA)
    set_target_properties(bun_engine_core bun_engine_fpga bun_engine_fpga1768 PROPERTIES POSITION_INDEPENDENT_CODE ON)
    find_library(BUN_ENGINE_GGML_BASE ggml-base PATHS "${BUN_ENGINE_LLAMA}/build/bin" NO_DEFAULT_PATH REQUIRED)
    add_library(ggml-bun-engine MODULE
        src/bun_engine/ggml_bun_engine.cpp
        src/bun_engine/plugin_ops.cpp
        src/bun_engine/plugin_service.cpp
        src/bun_engine/expert_server.cpp
        src/bun_engine/board_host.cpp
        src/bun_engine/kquant_experts.cpp
        src/bun_engine/dense_ffn.cpp
    )
    target_include_directories(ggml-bun-engine PRIVATE "${BUN_ENGINE_LLAMA}/ggml/include" "${BUN_ENGINE_LLAMA}/ggml/src")
    target_link_libraries(ggml-bun-engine PRIVATE bun_engine_fpga1768 "${BUN_ENGINE_GGML_BASE}")
    # only ggml_backend_init is exported: no symbol of ours can clash with llama.cpp's
    set_target_properties(ggml-bun-engine PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_link_options(ggml-bun-engine PRIVATE "LINKER:--exclude-libs,ALL" "LINKER:--no-undefined")
    # IQ3 -> Q4_K conversion against ggml's own decoder, and the board path on mock boards
    add_executable(test_kquant_experts
        tests/test_kquant_experts.cpp
        src/bun_engine/board_host.cpp
        src/bun_engine/kquant_experts.cpp
    )
    target_include_directories(test_kquant_experts PRIVATE "${BUN_ENGINE_LLAMA}/ggml/include")
    target_link_libraries(test_kquant_experts PRIVATE bun_engine_fpga1768 "${BUN_ENGINE_GGML_BASE}")
    add_test(NAME kquant_experts COMMAND test_kquant_experts)
    add_test(NAME kquant_experts_iq4 COMMAND test_kquant_experts iq4)
endif()

# feed-forward layers of dense models (docs/muse.md) on mock boards against the host's Q4_K kernels; needs no model and no llama.cpp
add_executable(test_dense_ffn tests/test_dense_ffn.cpp src/bun_engine/board_host.cpp src/bun_engine/dense_ffn.cpp)
target_link_libraries(test_dense_ffn PRIVATE bun_engine_fpga1768)
add_test(NAME dense_ffn COMMAND test_dense_ffn)
add_executable(test_tq1_repack tests/test_tq1_repack.cpp)
target_link_libraries(test_tq1_repack PRIVATE bun_engine_fpga1768)
add_test(NAME tq1_repack COMMAND test_tq1_repack)

# experts-only service behind the plugin; needs a model file, so it is not a CTest (tests/bun-engine/README.md)
add_executable(test_expert_server EXCLUDE_FROM_ALL
    tests/test_expert_server.cpp
    src/bun_engine/board_host.cpp
    src/bun_engine/expert_server.cpp
)
target_link_libraries(test_expert_server PRIVATE bun_engine_fpga1768)

# time that the host needs next to the boards; no model, no board, no CTest
add_executable(bench_board_host EXCLUDE_FROM_ALL tests/bench_board_host.cpp src/bun_engine/board_host.cpp src/bun_engine/kquant_experts.cpp src/bun_engine/dense_ffn.cpp)
target_link_libraries(bench_board_host PRIVATE bun_engine_fpga1768)

# GB/s of this CPU on Q4_K rows: bin/bun-engine cpu-speed; the launchers use it to share work between CPU and boards
add_executable(tf_cpu_speed tools/tf_cpu_speed.cpp src/bun_engine/board_host.cpp)
target_link_libraries(tf_cpu_speed PRIVATE bun_engine_fpga1768)

# large pages, disk reads and expert counts on small files; no model, no board
add_executable(test_weights_memory tests/test_weights_memory.cpp)
target_link_libraries(test_weights_memory PRIVATE bun_engine_fpga)
add_test(NAME weights_memory COMMAND test_weights_memory)

# Linux: these need the Win32 API or the original author's llama.cpp build. "ninja" without a target name skips them.
if (NOT WIN32)
    foreach(_t test_gguf_and_pool test_vision oracle_dumper)
        if (TARGET ${_t})
            set_target_properties(${_t} PROPERTIES EXCLUDE_FROM_ALL ON)
        endif()
    endforeach()
endif()
