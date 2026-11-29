// include/strata/kernels/gr_dtype_microbench.hpp - S32 (screen): the gr_down shape in both dtypes.
//
// The HC read's down projection (`gr_down_kernel`, gr.cu) reads uint16 bf16 weights and does a
// per-element bf16-bits -> f32 conversion plus a scalar f32 multiply; yue2 measured that exact
// pattern at ~29.9 GB/s on this silicon versus ~262 GB/s for fp16 (~9x).  This screen answers
// whether the gap transfers to gr_down's access pattern (one block per output row, 8 warps
// striding the 10240-element reduction, lane-stride loads of a 6.55 MB row set) by running the
// same shape with f16 weights loaded as half2 and accumulated with v_dot2_f32_f16 (f32
// accumulate, RDNA2 full rate).  Same binary, same geometry; adoption is gated separately.
//
// The kernels never synchronize: the bench brackets a launch loop with events.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Arm A: today's loop - per-element bf16 -> f32 + fma.  w_bf16 is hc_lr x hc_dim, row-major.
void gr_dtype_microbench_bf16(const float* x, const uint16_t* w_bf16, float* y,
                              int hc_dim, int hc_lr, void* stream);

/// Arm B: f16 at load - half2 weights, v_dot2_f32_f16 accumulate in f32.  w_f16 holds the same
/// values converted host-side (round-to-nearest-even), the range-changing part of the lever.
void gr_dtype_microbench_f16(const float* x, const void* w_f16, float* y,
                             int hc_dim, int hc_lr, void* stream);

/// Arm C: the default decode path's activations - bf16 xq converted to f16 (EXACT: f16 has more
/// mantissa bits than bf16, so every in-range value maps identically), half2 weights, v_dot2
/// accumulate.  The products equal the bf16 route's; only v_dot2's pairwise f32-accumulate order
/// differs.  Decides whether the lever is "activation-precision change" (arm B, f32 acts) or
/// "summation-reorder only" (this arm).
void gr_dtype_microbench_f16_bf16acts(const uint16_t* xq, const void* w_f16, float* y,
                                      int hc_dim, int hc_lr, void* stream);

}  // namespace strata::kernels