// src/kernels/gr_dtype_microbench.cpp - S32 (screen): the gr_down shape in both dtypes, same binary.
//
// The HC read's down projection at the Qwen3.8-Flash-Next geometry (hc=4, n_embd=2560 -> hc_dim=10240,
// hc_lr=320): one block per output row, 8 warps striding the 10240-element reduction.  Arm A is today's
// loop (per-element bf16-bits -> f32 + scalar fma); arm B is the same shape with f16 weights loaded as
// half2 and accumulated with v_dot2_f32_f16 (f32 accumulate).  yue2 measured the dtype gap at ~9x on
// this silicon (29.9 vs 262 GB/s); this bench asks whether it transfers to gr_down's access pattern.
//
// The f16 buffer holds the SAME values as the bf16 (host-side round-to-nearest-even per f16_bits.hpp);
// bf16 -> f16 is exact only inside f16's exponent range, and the run's overflow/subnormal counts size
// that range-changing part for the quality gate.  Outputs are also compared (max rel diff between the
// arms, and each against a host double reference over the same bf16 bits) so the adoption gate has a
// number to start from - adoption itself stays behind a full engine-wide gate.
//
//     build/gr_dtype_microbench [iters=300] [sets=6] [rounds=3]
//
// Weights are cycled over `sets` copies (6 x 6.55 MB, cold in the V620's 4 MB L2), as gr_read's call is.
#include "strata/kernels/gr_dtype_microbench.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace K = strata::kernels;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}

static double max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t k = 0; k < a.size(); ++k) {
        const double d = std::fabs((double) a[k] - (double) b[k]);
        const double base = std::max(std::fabs((double) a[k]), 1e-30);
        m = std::max(m, d / base);
    }
    return m;
}

static double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t k = 0; k < a.size(); ++k) {
        d += std::fabs((double) a[k] - (double) b[k]);
        m += std::fabs((double) a[k]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 300;
    const int sets = argc > 2 ? std::atoi(argv[2]) : 6;
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 3;
    const int hc_dim = 10240, hc_lr = 320;   // the real gr_read geometry (hc=4, n_embd=2560)
    const size_t wbytes = (size_t) hc_lr * hc_dim * sizeof(uint16_t);

    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("gr_dtype_microbench: %s  hc_dim=%d hc_lr=%d sets=%d iters=%d rounds=%d (%.2f MB/set)\n",
                prop.name, hc_dim, hc_lr, sets, iters, rounds, wbytes / 1e6);

    std::mt19937 rng(13);
    std::normal_distribution<float> nz(0.f, 1.f);
    std::uniform_real_distribution<float> uw(-16.f, 16.f);   // the magnitude keeps f16's exponent range interesting

    std::vector<float> x(hc_dim);
    for (auto& v : x) v = nz(rng);

    // the default decode path stores the gr activations as bf16 (uint16 xq); arm C feeds those,
    // converted to f16 in-kernel (exact for every in-range value) - the pair that decides the gate
    std::vector<uint16_t> xq(hc_dim);
    for (int i = 0; i < hc_dim; ++i) xq[i] = K::bf16_from_f32(x[i]);
    // weights per set: bf16 (uniform -> bf16 via the shared header) and the f16 conversion of the SAME values;
    // count the range-changing conversions (|v| beyond f16's max -> inf, below the f16 subnormal floor).
    std::vector<std::vector<uint16_t>> wb(sets);
    std::vector<std::vector<uint16_t>> wf16(sets);
    long long n_big = 0, n_small = 0;
    const double f16_max = 65504.0, f16_sub = 6.103515625e-05;   // 2^-14: below this f16s go subnormal
    for (int s = 0; s < sets; ++s) {
        wb[s].resize((size_t) hc_lr * hc_dim);
        wf16[s].resize((size_t) hc_lr * hc_dim);
        for (size_t i = 0; i < wb[s].size(); ++i) {
            const float f = uw(rng);
            const uint16_t b = K::bf16_from_f32(f);
            const float fb = K::f32_from_bf16(b);
            wb[s][i] = b;
            wf16[s][i] = K::f16_from_f32(fb);
            if (std::fabs((double) fb) > (double) f16_max) ++n_big;
            else if (std::fabs((double) fb) < (double) f16_sub && fb != 0.f) ++n_small;
        }
    }
    const double frac = 1.0 / ((double) hc_lr * hc_dim * sets);
    std::printf("f16 conversion of the bf16 values: %.4f%% overflow to inf, %.4f%% below the f16 subnormal floor (precision loss)\n",
                n_big * 100.0 * frac, n_small * 100.0 * frac);

    float *d_x = nullptr, *d_y = nullptr, *d_y2 = nullptr, *d_y3 = nullptr;
    ck(cudaMalloc(&d_x, sizeof(float) * hc_dim), "x");
    ck(cudaMalloc(&d_y, sizeof(float) * hc_lr), "y");
    ck(cudaMalloc(&d_y2, sizeof(float) * hc_lr), "y2");
    ck(cudaMalloc(&d_y3, sizeof(float) * hc_lr), "y3");
    ck(cudaMemcpy(d_x, x.data(), sizeof(float) * hc_dim, cudaMemcpyHostToDevice), "x copy");
    uint16_t* d_xq = nullptr;
    ck(cudaMalloc(&d_xq, sizeof(uint16_t) * hc_dim), "xq");
    ck(cudaMemcpy(d_xq, xq.data(), sizeof(uint16_t) * hc_dim, cudaMemcpyHostToDevice), "xq copy");
    std::vector<void*> db(sets), df(sets);
    for (int s = 0; s < sets; ++s) {
        ck(cudaMalloc(&db[s], wbytes), "w_bf16");
        ck(cudaMalloc(&df[s], wbytes), "w_f16");
        ck(cudaMemcpy(db[s], wb[s].data(), wbytes, cudaMemcpyHostToDevice), "w_bf16 copy");
        ck(cudaMemcpy(df[s], wf16[s].data(), wbytes, cudaMemcpyHostToDevice), "w_f16 copy");
    }

    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    const auto time_arm = [&](auto fn) -> double {
        for (int i = 0; i < 30; ++i) fn(i);
        ck(cudaDeviceSynchronize(), "warm sync");
        cudaEventRecord(e0, st);
        for (int i = 0; i < iters; ++i) fn(i);
        cudaEventRecord(e1, st);
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        return 1000.0 * ms / iters;
    };
    const auto gbs = [&](double us) { return wbytes / (us * 1e3); };

    std::vector<double> us_a(rounds), us_b(rounds), us_c(rounds);
    for (int r = 0; r < rounds; ++r) {   // interleaved arms per round
        us_a[r] = time_arm([&](int i) { K::gr_dtype_microbench_bf16(d_x, (const uint16_t*) db[i % sets], d_y, hc_dim, hc_lr, st); });
        us_b[r] = time_arm([&](int i) { K::gr_dtype_microbench_f16(d_x, df[i % sets], d_y2, hc_dim, hc_lr, st); });
        us_c[r] = time_arm([&](int i) { K::gr_dtype_microbench_f16_bf16acts(d_xq, df[i % sets], d_y3, hc_dim, hc_lr, st); });
        std::printf("round %d: bf16 %7.1f us  %6.1f GB/s   |   f16(f32 acts) %7.1f us  %6.1f GB/s   |   f16(bf16 acts) %7.1f us  %6.1f GB/s\n",
                    r, us_a[r], gbs(us_a[r]), us_b[r], gbs(us_b[r]), us_c[r], gbs(us_c[r]));
    }
    const double ma = std::accumulate(us_a.begin(), us_a.end(), 0.0) / rounds;
    const double mbb = std::accumulate(us_b.begin(), us_b.end(), 0.0) / rounds;
    const double mcc = std::accumulate(us_c.begin(), us_c.end(), 0.0) / rounds;
        std::printf("means:      bf16 %7.1f us  %6.1f GB/s   |   f16(f32 acts) %7.1f us  %6.1f GB/s   |   f16(bf16 acts) %7.1f us  %6.1f GB/s   ratio %.2fx / %.2fx\n",
                ma, gbs(ma), mbb, gbs(mbb), mcc, gbs(mcc), ma / mbb, ma / mcc);

    // outputs: arm A (f32 acts) vs arm B (f32 acts, f16/v_dot2) and arm C (bf16 acts, f16/v_dot2);
    // each against a host double reference over the SAME operands the arm reads (so the act-format
    // difference between A/B and C is kept out of the gate number).
    K::gr_dtype_microbench_bf16(d_x, (const uint16_t*) db[0], d_y, hc_dim, hc_lr, st);
    K::gr_dtype_microbench_f16(d_x, df[0], d_y2, hc_dim, hc_lr, st);
    K::gr_dtype_microbench_f16_bf16acts(d_xq, df[0], d_y3, hc_dim, hc_lr, st);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> ya(hc_lr), yb(hc_lr), yc(hc_lr), yref32(hc_lr), yref16(hc_lr);
    ck(cudaMemcpy(ya.data(), d_y, sizeof(float) * hc_lr, cudaMemcpyDeviceToHost), "ya");
    ck(cudaMemcpy(yb.data(), d_y2, sizeof(float) * hc_lr, cudaMemcpyDeviceToHost), "yb");
    ck(cudaMemcpy(yc.data(), d_y3, sizeof(float) * hc_lr, cudaMemcpyDeviceToHost), "yc");
    for (int k = 0; k < hc_lr; ++k) {
        double a32 = 0, a16 = 0;
        const uint16_t* row = wb[0].data() + (size_t) k * hc_dim;
        for (int i = 0; i < hc_dim; ++i) {
            const double w = (double) K::f32_from_bf16(row[i]);
            a32 += (double) x[i] * w;
            a16 += (double) K::f32_from_bf16(xq[i]) * w;
        }
        yref32[k] = (float) a32;
        yref16[k] = (float) a16;
    }
    std::printf("outputs: f16(f32 acts) vs bf16 max rel diff %.3e | f16(bf16 acts) vs bf16 max rel diff %.3e\n",
                max_rel_diff(ya, yb), max_rel_diff(ya, yc));
    std::printf("         rel L1 vs double ref: bf16 %.3e | f16(f32 acts) %.3e | f16(bf16 acts) %.3e (refs over the arm's own acts)\n",
                rel_l1(ya, yref32), rel_l1(yb, yref32), rel_l1(yc, yref16));
    for (int s = 0; s < sets; ++s) { cudaFree(db[s]); cudaFree(df[s]); }
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_y2);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(st);
    return 0;
}