// include/strata/kernels/mmvf_dtype_microbench.hpp - S34 (screen): the native MMVF GEMV in both
// weight dtypes, same binary.
//
// The daily config (--native) runs the hc projections inside gr_read through bf16_gemv_fp32_mmvf
// (native_bf16.cu), which reads uint16 bf16 weights and does a per-element bf16-bits -> f32
// conversion plus two ordered FMAs per pair.  The S32 screen measured that conversion pattern at
// ~2.1x slower than half2 + v_dot2_f32_f16 on the plain gr_down kernel; the daily decode path never
// runs that kernel, so this screen asks the same question of the kernel the daily path actually
// runs.  Both formats are 16 bits, so the lever is the conversion rate, not bytes in flight.
//
// Arms copy the production kernel structure (pinned warp/block reduction, ordered FMAs per pair,
// the same block-size dispatch); the f16 arms change only the weight load (half2) and the MAC
// (v_dot2_f32_f16).  Adoption stays behind the full engine-wide gate as always.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Arm A: the production MMVF GEMV structure, bf16 weights.  n_tok == 1 runs the single-row
/// kernel (one block per output row); n_tok in 2..8 runs the multi-row kernel (the verify
/// window's shape), each token's accumulator in the single-row order.
void mmvf_dtype_bench_bf16(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                           int64_t n_in, int64_t n_out, int n_tok, void* stream);

/// Arm B: the same structure with f16 weights - half2 loads, v_dot2_f32_f16 accumulate (f32).
/// w_f16 holds the same values as the bf16 buffer, converted host-side round-to-nearest-even
/// (bf16 -> f16 is exact for every value inside f16's exponent range: 8 mantissa bits fit 11).
void mmvf_dtype_bench_f16(const float* x, int64_t ldx, const void* w_f16, float* y, int64_t ldy,
                          int64_t n_in, int64_t n_out, int n_tok, void* stream);

}  // namespace strata::kernels
