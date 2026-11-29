// S32 (screen): the gr_down shape in both dtypes - copies of the gr.cu loop with the same block /
// warp / lane mapping, not production code.  Arm A reproduces gr_down_kernel exactly (per-element
// bf16-bits -> f32 + scalar fma, warp_sumf + shared partials); arm B is the same shape with f16
// weights loaded as half2 and accumulated through v_dot2_f32_f16 (f32 accumulate).
#if defined(__HIPCC__) || defined(__CUDACC__)

#include "strata/kernels/gr_dtype_microbench.hpp"
#include "strata/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

constexpr int MB_THREADS = 256;

__device__ __forceinline__ float f16_dot2(__half2 a, __half2 b, float c) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__clang__)
    return amd_mixed_dot(a, b, c, false);   // v_dot2_f32_f16, f32 accumulate, full rate on RDNA2
#else
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return fmaf(fa.y, fb.y, fmaf(fa.x, fb.x, c));
#endif
}

// The reduction tail is identical in both arms: xor-butterfly warp sum, shared partials, second
// butterfly - the same shape and order as gr_down_kernel.
__device__ __forceinline__ float mb_warp_sumf(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    return v;
}

__device__ __forceinline__ float mb_block_tail(float acc, int lane, int warp, int nw,
                                               float* part) {
    acc = mb_warp_sumf(acc);
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    float t = 0.0f;
    if (warp == 0) {
        t = (lane < nw) ? part[lane] : 0.0f;
        t = mb_warp_sumf(t);
    }
    return t;
}

__global__ void gr_down_bf16_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int hc_dim, int hc_lr) {
    const int k = blockIdx.x;
    if (k >= hc_lr) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (int) (blockDim.x >> 5);
    const uint16_t* row = w + (size_t) k * hc_dim;
    float acc = 0.0f;
    for (int i = warp * 32 + lane; i < hc_dim; i += nw * 32)
        acc += x[i] * f32_from_bf16(row[i]);
    __shared__ float part[MB_THREADS / 32];
    const float t = mb_block_tail(acc, lane, warp, nw, part);
    if (warp == 0 && lane == 0) y[k] = t;
}

__global__ void gr_down_f16_kernel(const float* __restrict__ x, const __half2* __restrict__ w2,
                                   float* __restrict__ y, int hc_dim, int hc_lr) {
    const int k = blockIdx.x;
    if (k >= hc_lr) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (int) (blockDim.x >> 5);
    const int hc2 = hc_dim / 2;
    const __half2* row2 = w2 + (size_t) k * hc2;
    float acc = 0.0f;
    for (int i2 = warp * 32 + lane; i2 < hc2; i2 += nw * 32) {
        const __half2 hw = row2[i2];
        const __half2 hx = __floats2half2_rn(x[2 * i2], x[2 * i2 + 1]);
        acc = f16_dot2(hw, hx, acc);
    }
    __shared__ float part[MB_THREADS / 32];
    const float t = mb_block_tail(acc, lane, warp, nw, part);
    if (warp == 0 && lane == 0) y[k] = t;
}

__global__ void gr_down_f16_bf16acts_kernel(const uint16_t* __restrict__ xq,
                                            const __half2* __restrict__ w2,
                                            float* __restrict__ y, int hc_dim, int hc_lr) {
    const int k = blockIdx.x;
    if (k >= hc_lr) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (int) (blockDim.x >> 5);
    const int hc2 = hc_dim / 2;
    const __half2* row2 = w2 + (size_t) k * hc2;
    float acc = 0.0f;
    for (int i2 = warp * 32 + lane; i2 < hc2; i2 += nw * 32) {
        const __half2 hw = row2[i2];
        // bf16 -> f32 exact, -> f16 round-to-nearest-even: EXACT for every value f16 can hold.
        const __half2 hx = __floats2half2_rn(f32_from_bf16(xq[2 * i2]), f32_from_bf16(xq[2 * i2 + 1]));
        acc = f16_dot2(hw, hx, acc);
    }
    __shared__ float part[MB_THREADS / 32];
    const float t = mb_block_tail(acc, lane, warp, nw, part);
    if (warp == 0 && lane == 0) y[k] = t;
}

}  // namespace

void gr_dtype_microbench_bf16(const float* x, const uint16_t* w_bf16, float* y,
                              int hc_dim, int hc_lr, void* stream) {
    gr_down_bf16_kernel<<<hc_lr, MB_THREADS, 0, (cudaStream_t) stream>>>(x, w_bf16, y, hc_dim, hc_lr);
}

void gr_dtype_microbench_f16(const float* x, const void* w_f16, float* y,
                             int hc_dim, int hc_lr, void* stream) {
    gr_down_f16_kernel<<<hc_lr, MB_THREADS, 0, (cudaStream_t) stream>>>(
        x, static_cast<const __half2*>(w_f16), y, hc_dim, hc_lr);
}

void gr_dtype_microbench_f16_bf16acts(const uint16_t* xq, const void* w_f16, float* y,
                                      int hc_dim, int hc_lr, void* stream) {
    gr_down_f16_bf16acts_kernel<<<hc_lr, MB_THREADS, 0, (cudaStream_t) stream>>>(
        xq, static_cast<const __half2*>(w_f16), y, hc_dim, hc_lr);
}

}  // namespace strata::kernels
#endif  // __HIPCC__ || __CUDACC__