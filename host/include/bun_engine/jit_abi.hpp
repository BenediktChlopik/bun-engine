// bun-engine — calling convention of the Xbyak-generated kernels.
//
// The JIT code is hand-written for the Win64 convention (args in rcx/rdx/r8/r9, xmm6-15 and rsi/rdi callee-saved,
// 32-byte shadow space). On Linux the compiler is told to call it with exactly that convention, so the generators
// stay byte-identical on both platforms (bit-exact numerics are unaffected).
#pragma once
#if defined(_WIN32)
#define TF_JIT_ABI
#else
#define TF_JIT_ABI __attribute__((ms_abi))
#endif
