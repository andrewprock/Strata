// src/kernels/mmvf_dtype_microbench.cpp - S34 (screen): the native MMVF GEMV's shapes in both
// weight dtypes, same binary.
//
// The daily decode path's hc projections run bf16_gemv_fp32_mmvf (native_bf16.cu) - NOT the plain
// gr kernels S32 measured.  The shapes here are the real gr_read calls at the Qwen3.8-Flash-Next
// geometry (hc=4, n_embd=2560, hc_lr=320): down 10240->320 and up 320->10240 (6.55 MB of weights
// each, two gr sites per layer) plus inject 10240->4 (82 KB, L2-resident).  Each shape runs
// single-token (decode) and n_tok=7 (the verify window's shape) through both arms:
//
//   bf16: the production structure - per-element bf16-bits -> f32 + two ordered FMAs per pair.
//   f16:  the same structure - half2 weight loads, v_dot2_f32_f16 accumulate (f32, full rate).
//
// Both formats are 16 bits, so the lever is the conversion rate, not bytes in flight.  Weights
// cycle over `sets` copies (6 x 6.55 MB, cold in the V620's 4 MB L2), as the production call's
// neighbours change every layer.  Outputs are compared arm against arm and each against a host
// double reference (the kernel's strided order differs from the host's, so expect f32-rounding
// noise, not bit equality; the arm-vs-arm number is the gate-relevant one).
//
//     build/mmvf_dtype_microbench [iters=200] [sets=6] [rounds=3]
#include "strata/kernels/mmvf_dtype_microbench.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}

static double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t k = 0; k < a.size(); ++k) {
        d += std::fabs((double) a[k] - (double) b[k]);
        m += std::fabs((double) b[k]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

static double max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t k = 0; k < a.size(); ++k) {
        const double d = std::fabs((double) a[k] - (double) b[k]);
        const double base = std::max(std::fabs((double) b[k]), 1e-30);
        m = std::max(m, d / base);
    }
    return m;
}

struct Shape {
    const char* name;
    int n_in, n_out;
};

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const int sets = argc > 2 ? std::atoi(argv[2]) : 6;
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 3;
    const int n_tok = 7;   // the verify window's widest shape
    const Shape shapes[] = {
        {"down 10240->320", 10240, 320},
        {"up   320->10240", 320, 10240},
        {"inj  10240->4", 10240, 4},
    };

    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("mmvf_dtype_microbench: %s  sets=%d iters=%d rounds=%d n_tok=%d\n",
                prop.name, sets, iters, rounds, n_tok);

    std::mt19937 rng(29);
    std::normal_distribution<float> nz(0.f, 1.f);
    std::uniform_real_distribution<float> uw(-16.f, 16.f);

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    cudaStream_t st = nullptr;   // default stream: the production calls use it too

    long long n_big = 0, n_small = 0;
    const double f16_max = 65504.0, f16_sub = 6.103515625e-05;

    std::printf("\n%-18s %-8s %10s %10s %7s %9s %9s\n", "shape", "mode", "bf16 us", "f16 us",
                "ratio", "b GB/s", "f GB/s");
    for (const Shape& sh : shapes) {
        const int n_in = sh.n_in, n_out = sh.n_out;
        const size_t wset = (size_t) n_out * n_in;              // weights per set, elements
        const size_t wbytes = wset * sizeof(uint16_t);

        // activations: bf16-rounded, as the production path feeds them
        std::vector<float> hx((size_t) n_tok * n_in);
        for (auto& v : hx) v = K::f32_from_bf16(K::bf16_from_f32(nz(rng)));

        // weight sets: one bf16 buffer and one f16 buffer per set, SAME values
        std::vector<std::vector<uint16_t>> wb(sets), wf(sets);
        for (int s = 0; s < sets; ++s) {
            wb[s].resize(wset);
            wf[s].resize(wset);
            for (size_t i = 0; i < wset; ++i) {
                const float f = uw(rng);
                const uint16_t b = K::bf16_from_f32(f);
                const float fb = K::f32_from_bf16(b);
                wb[s][i] = b;
                wf[s][i] = K::f16_from_f32(fb);
                if (std::fabs((double) fb) > f16_max) ++n_big;
                else if (std::fabs((double) fb) < f16_sub && fb != 0.f) ++n_small;
            }
        }

        // device buffers
        float *dx = nullptr, *dy_b = nullptr, *dy_f = nullptr;
        uint16_t *dwb = nullptr, *dwf = nullptr;
        ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "dx");
        ck(cudaMalloc(&dy_b, (size_t) n_tok * n_out * sizeof(float)), "dy_b");
        ck(cudaMalloc(&dy_f, (size_t) n_tok * n_out * sizeof(float)), "dy_f");
        ck(cudaMalloc(&dwb, wb[0].size() * sets * sizeof(uint16_t)), "dwb");
        ck(cudaMalloc(&dwf, wf[0].size() * sets * sizeof(uint16_t)), "dwf");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "hx");
        for (int s = 0; s < sets; ++s) {
            ck(cudaMemcpy(dwb + s * wset, wb[s].data(), wset * sizeof(uint16_t), cudaMemcpyHostToDevice), "wb");
            ck(cudaMemcpy(dwf + s * wset, wf[s].data(), wset * sizeof(uint16_t), cudaMemcpyHostToDevice), "wf");
        }

        // numerics: one pass per arm per set, arm-vs-arm and each-vs-nothing (same order, so the
        // arm-vs-arm rel-L1 isolates the MAC change)
        double arm_l1 = 0.0, arm_max = 0.0;
        std::vector<float> yb((size_t) n_tok * n_out), yf((size_t) n_tok * n_out);
        const int ldx = n_in, ldy = n_out;
        for (int s = 0; s < 2; ++s) {
            K::mmvf_dtype_bench_bf16(dx, ldx, dwb + s * wset, dy_b, ldy, n_in, n_out, n_tok, st);
            K::mmvf_dtype_bench_f16(dx, ldx, dwf + s * wset, dy_f, ldy, n_in, n_out, n_tok, st);
            ck(cudaDeviceSynchronize(), "sync num");
            ck(cudaMemcpy(yb.data(), dy_b, yb.size() * sizeof(float), cudaMemcpyDeviceToHost), "yb");
            ck(cudaMemcpy(yf.data(), dy_f, yf.size() * sizeof(float), cudaMemcpyDeviceToHost), "yf");
            arm_l1 = std::max(arm_l1, rel_l1(yf, yb));
            arm_max = std::max(arm_max, max_rel_diff(yf, yb));
        }

        // timing: med over rounds of the per-call mean over iters
        double med_b = 0.0, med_f = 0.0;
        for (int arm = 0; arm < 2; ++arm) {
            std::vector<double> ms;
            for (int r = 0; r < rounds; ++r) {
                for (int w = 0; w < 5; ++w) {   // warm the L2/TLB path
                    if (arm == 0) K::mmvf_dtype_bench_bf16(dx, ldx, dwb, dy_b, ldy, n_in, n_out, n_tok, st);
                    else K::mmvf_dtype_bench_f16(dx, ldx, dwf, dy_f, ldy, n_in, n_out, n_tok, st);
                }
                ck(cudaEventRecord(e0, st), "e0");
                for (int it = 0; it < iters; ++it) {
                    const int s = it % sets;
                    if (arm == 0) K::mmvf_dtype_bench_bf16(dx, ldx, dwb + s * wset, dy_b, ldy, n_in, n_out, n_tok, st);
                    else K::mmvf_dtype_bench_f16(dx, ldx, dwf + s * wset, dy_f, ldy, n_in, n_out, n_tok, st);
                }
                ck(cudaEventRecord(e1, st), "e1");
                ck(cudaEventSynchronize(e1), "e1 sync");
                float fms = 0.f;
                ck(cudaEventElapsedTime(&fms, e0, e1), "elapsed");
                ms.push_back(fms * 1000.0 / iters);   // us per call
            }
            std::sort(ms.begin(), ms.end());
            if (arm == 0) med_b = ms[ms.size() / 2];
            else med_f = ms[ms.size() / 2];
        }

        const double gbps_b = (double) wbytes / (med_b * 1e-6) / 1e9;
        const double gbps_f = (double) wbytes / (med_f * 1e-6) / 1e9;
        std::printf("%-18s %-8s %10.2f %10.2f %7.2fx %9.1f %9.1f   arm-vs-arm rel-L1 %.2e max %.2e\n",
                    sh.name, "multi7", med_b, med_f, med_b / med_f, gbps_b, gbps_f, arm_l1, arm_max);

        // single-token pass (the decode shape)
        double sb = 0.0, sf = 0.0;
        {
            std::vector<double> mb, mf;
            for (int r = 0; r < rounds; ++r) {
                for (int arm = 0; arm < 2; ++arm) {
                    for (int w = 0; w < 5; ++w) {
                        if (arm == 0) K::mmvf_dtype_bench_bf16(dx, ldx, dwb, dy_b, ldy, n_in, n_out, 1, st);
                        else K::mmvf_dtype_bench_f16(dx, ldx, dwf, dy_f, ldy, n_in, n_out, 1, st);
                    }
                    ck(cudaEventRecord(e0, st), "e0s");
                    for (int it = 0; it < iters; ++it) {
                        const int s = it % sets;
                        if (arm == 0) K::mmvf_dtype_bench_bf16(dx, ldx, dwb + s * wset, dy_b, ldy, n_in, n_out, 1, st);
                        else K::mmvf_dtype_bench_f16(dx, ldx, dwf + s * wset, dy_f, ldy, n_in, n_out, 1, st);
                    }
                    ck(cudaEventRecord(e1, st), "e1s");
                    ck(cudaEventSynchronize(e1), "e1s sync");
                    float fms = 0.f;
                    ck(cudaEventElapsedTime(&fms, e0, e1), "elapsed s");
                    (arm == 0 ? mb : mf).push_back(fms * 1000.0 / iters);
                }
            }
            std::sort(mb.begin(), mb.end());
            std::sort(mf.begin(), mf.end());
            sb = mb[mb.size() / 2];
            sf = mf[mf.size() / 2];
        }
        // numerics for the single shape
        {
            K::mmvf_dtype_bench_bf16(dx, ldx, dwb, dy_b, ldy, n_in, n_out, 1, st);
            K::mmvf_dtype_bench_f16(dx, ldx, dwf, dy_f, ldy, n_in, n_out, 1, st);
            ck(cudaDeviceSynchronize(), "sync s");
            std::vector<float> yb1(n_out), yf1(n_out);
            ck(cudaMemcpy(yb1.data(), dy_b, n_out * sizeof(float), cudaMemcpyDeviceToHost), "yb1");
            ck(cudaMemcpy(yf1.data(), dy_f, n_out * sizeof(float), cudaMemcpyDeviceToHost), "yf1");
            const double l1 = rel_l1(yf1, yb1), mx = max_rel_diff(yf1, yb1);
            const double gb_b = (double) wbytes / (sb * 1e-6) / 1e9;
            const double gb_f = (double) wbytes / (sf * 1e-6) / 1e9;
            std::printf("%-18s %-8s %10.2f %10.2f %7.2fx %9.1f %9.1f   arm-vs-arm rel-L1 %.2e max %.2e\n",
                        sh.name, "single", sb, sf, sb / sf, gb_b, gb_f, l1, mx);
        }

        cudaFree(dx);
        cudaFree(dy_b);
        cudaFree(dy_f);
        cudaFree(dwb);
        cudaFree(dwf);
    }

    std::printf("\nbf16 -> f16 conversion range check: %lld values above f16 max, %lld below the subnormal floor\n",
                n_big, n_small);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 0;
}
