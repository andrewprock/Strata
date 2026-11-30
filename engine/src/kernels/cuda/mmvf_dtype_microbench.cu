// S34 (screen): the native MMVF GEMV in both weight dtypes - copies of the native_bf16.cu kernel
// structure, not production code.  Arm A reproduces bf16_f32_mmvf_kernel / _multi_kernel (bf16
// bits -> f32 per element, two ordered FMAs per pair, pinned warp + block reduction, the same
// block-size dispatch); arm B is the same structure with f16 weights: half2 loads and
// v_dot2_f32_f16 accumulate (f32, RDNA2 full rate).  The n_in == 2560 router fast path and the
// PDL prefetch are elided - none of the screen's shapes is 2560 and the screen launches on plain
// streams; the elisions do not touch the reduction or the MAC.
//
// Accumulation order in the f16 arms: v_dot2_f32_f16(a, b, c) adds a.x*b.x then a.y*b.y into c -
// the same w0-then-w1 order as the bf16 arms' two ordered FMAs, so the arms differ only in the
// weight value's precision (bf16 -> f16 is exact inside f16's exponent range) and dot2's exact
// per-pair f32 accumulate.
#if defined(__HIPCC__) || defined(__CUDACC__)

#include "strata/kernels/mmvf_dtype_microbench.hpp"
#include "strata/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float m2_dot2(__half2 a, __half2 b, float c) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__clang__)
    return amd_mixed_dot(a, b, c, false);   // v_dot2_f32_f16, f32 accumulate, full rate on RDNA2
#else
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return fmaf(fb.y, fa.y, fmaf(fb.x, fa.x, c));
#endif
}

__device__ __forceinline__ float m2_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

// ---- arm A: bf16, single activation row (the production kernel's plain loop) ----
template <int BLOCK_SIZE>
__global__ void m2_bf16_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                               float* __restrict__ y, int n_in) {
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if (t < 32) partials[t] = 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = m2_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = m2_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// ---- arm B: f16 weights, single activation row ----
template <int BLOCK_SIZE>
__global__ void m2_f16_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                              float* __restrict__ y, int n_in) {
    const int t = threadIdx.x;
    const __half2* row2 = reinterpret_cast<const __half2*>(w + (size_t) blockIdx.x * n_in);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if (t < 32) partials[t] = 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const __half2 w2 = row2[pair];
        const float2 input = inputs2[pair];
        // x is the same bf16-rounded activation the production path feeds: f32 -> f16 RNE of a
        // bf16 value is exact, so the activation side adds no rounding.
        const __half2 x2 = __floats2half2_rn(input.x, input.y);
        acc = m2_dot2(w2, x2, acc);
    }
    acc = m2_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = m2_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// ---- arm A: bf16, up to NT activation rows (the verify window's shape; PDL elided) ----
template <int BLOCK_SIZE, int NT, bool EXACT_T = false>
__global__ void m2_bf16_multi_kernel(const float* __restrict__ x, int64_t ldx,
                                     const uint16_t* __restrict__ w, float* __restrict__ y,
                                     int64_t ldy, int n_in, int n_tok) {
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = __ldg(weights2 + pair);
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (EXACT_T || k < n_tok) {
                const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
        if (EXACT_T || k < n_tok) acc[k] = m2_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[k] = m2_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (EXACT_T || k < n_tok) y[(size_t) k * ldy + blockIdx.x] = acc[k];
}

// ---- arm B: f16 weights, up to NT activation rows ----
template <int BLOCK_SIZE, int NT, bool EXACT_T = false>
__global__ void m2_f16_multi_kernel(const float* __restrict__ x, int64_t ldx,
                                    const uint16_t* __restrict__ w, float* __restrict__ y,
                                    int64_t ldy, int n_in, int n_tok) {
    const int t = threadIdx.x;
    const __half2* row2 = reinterpret_cast<const __half2*>(w + (size_t) blockIdx.x * n_in);
    __shared__ float partials[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const __half2 w2 = __ldg(row2 + pair);
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (EXACT_T || k < n_tok) {
                const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                const __half2 x2 = __floats2half2_rn(input.x, input.y);
                acc[k] = m2_dot2(w2, x2, acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
        if (EXACT_T || k < n_tok) acc[k] = m2_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[k] = m2_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (EXACT_T || k < n_tok) y[(size_t) k * ldy + blockIdx.x] = acc[k];
}

// the production dispatch (native_bf16.cu mmvf_block_size): fewest pair iterations per thread.
constexpr int m2_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

template <int BLOCK_SIZE>
void m2_launch_bf16(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                    int n_in, int n_out, int n_tok, cudaStream_t st) {
    if (n_tok == 1) {
        m2_bf16_kernel<BLOCK_SIZE><<<n_out, BLOCK_SIZE, 0, st>>>(x, w, y, n_in);
        return;
    }
    m2_bf16_multi_kernel<BLOCK_SIZE, 8><<<n_out, BLOCK_SIZE, 0, st>>>(x, ldx, w, y, ldy, n_in, n_tok);
}

template <int BLOCK_SIZE>
void m2_launch_f16(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                   int n_in, int n_out, int n_tok, cudaStream_t st) {
    if (n_tok == 1) {
        m2_f16_kernel<BLOCK_SIZE><<<n_out, BLOCK_SIZE, 0, st>>>(x, w, y, n_in);
        return;
    }
    m2_f16_multi_kernel<BLOCK_SIZE, 8><<<n_out, BLOCK_SIZE, 0, st>>>(x, ldx, w, y, ldy, n_in, n_tok);
}

}  // namespace

void mmvf_dtype_bench_bf16(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                           int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    switch (m2_block_size(n_in)) {
        case 64:  m2_launch_bf16<64>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 96:  m2_launch_bf16<96>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 128: m2_launch_bf16<128>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 160: m2_launch_bf16<160>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 192: m2_launch_bf16<192>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 224: m2_launch_bf16<224>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        default:  m2_launch_bf16<256>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mmvf_dtype_bench_bf16 launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void mmvf_dtype_bench_f16(const float* x, int64_t ldx, const void* w_f16, float* y, int64_t ldy,
                          int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    const uint16_t* w = (const uint16_t*) w_f16;
    const cudaStream_t st = (cudaStream_t) stream;
    switch (m2_block_size(n_in)) {
        case 64:  m2_launch_f16<64>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 96:  m2_launch_f16<96>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 128: m2_launch_f16<128>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 160: m2_launch_f16<160>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 192: m2_launch_f16<192>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 224: m2_launch_f16<224>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        default:  m2_launch_f16<256>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mmvf_dtype_bench_f16 launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels

#else
// A CPU build of this TU has nothing to compile; the bench is GPU-only like its S32 sibling.
namespace strata::kernels {
void mmvf_dtype_bench_bf16(const float*, int64_t, const uint16_t*, float*, int64_t, int64_t, int64_t, int, void*) {}
void mmvf_dtype_bench_f16(const float*, int64_t, const void*, float*, int64_t, int64_t, int64_t, int, void*) {}
}  // namespace strata::kernels
#endif
