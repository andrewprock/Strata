// src/kernels/q8_gemv_bench.cpp - MODEL-UPDATE: the dense Q8_0 GEMVs of Unsloth's files (attention, SSM, shared expert,
// hyper-connections, head: all Q8_0 there) at the engine's shapes, 1..6 columns (a verify window's tokens), through
// native_mmvq - the call the engine makes - against the card's memory bandwidth.  Enough copies of each matrix are
// cycled to miss the GPU's last-level cache, as a layer's call does.
//
//     build/q8_gemv_bench [--cols 1,2,3,4,6] [--iters 50] [--bw GB/s]
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {
struct Shape { const char* what; int n_in, n_out; };
const Shape SHAPES[] = {
    {"GDN qkv 2560->10240", 2560, 10240},  {"GDN gate 2560->6144", 2560, 6144}, {"GDN/QSA out 6144->2560", 6144, 2560},
    {"QSA q 2560->12288", 2560, 12288},    {"QSA k/v 2560->512", 2560, 512},    {"HC down 10240->320", 10240, 320},
    {"HC up 320->10240", 320, 10240},      {"shared gate/up 2560->640", 2560, 640}, {"shared down 640->2560", 640, 2560},
    {"head 2560->248320", 2560, 248320},
};
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    size_t from = 0;
    for (;;) {
        const size_t c = s.find(',', from);
        v.push_back(std::atoi(s.substr(from, c == std::string::npos ? std::string::npos : c - from).c_str()));
        if (c == std::string::npos) break;
        from = c + 1;
    }
    return v;
}
}  // namespace

// --bellbench: the router-ring pair the engine launches per MoE layer per verify window (the
// "router+bell" stage: 4.6 ms of a 36.4 ms window on the V620 daily config, 48 layers, each a
// 1-block plan kernel + a 1-block doorbell publish into host-mapped pinned memory with system
// fences). Decomposes the stage: a near-empty 1-block launch as the floor, the plan alone
// (resident_plan: the all-resident path; resident_hits_plan: the partial-VRAM path), the publish
// alone (all experts resident: no payload copy; with misses: the window's rows copied over PCIe
// into the mapped ring), and the pairs, at the engine's shapes (4 tokens x 10 experts, N = 2560,
// 512 experts). 300 timed iterations after 30 warmups.
static void bell_bench(int iters) {
    const int T = 4, K = 10, N = 2560, NE = 512;
    const int entries = T * K;
    const long long capx = 160;   // the engine plans for its max window, not the current one
    const int plan_i32 = (int) ((4 + (capx + 1) + 2 * capx + 1) & ~1ll) + (int) (4 * capx) + 16;
    std::mt19937 rng(11);
    void *d_x, *d_cache;
    ck(cudaMalloc(&d_x, (size_t) T * N * 4), "x");
    ck(cudaMalloc(&d_cache, 1 << 20), "cache");
    std::vector<float> hx((size_t) T * N);
    for (auto& v : hx) v = (float) (int) (rng() % 2000 - 1000) / 64.f;
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x copy");
    int32_t* d_ids;
    ck(cudaMalloc(&d_ids, entries * 4), "ids");
    std::vector<int32_t> hids(entries);
    for (auto& v : hids) v = (int32_t) (rng() % NE);
    ck(cudaMemcpy(d_ids, hids.data(), entries * 4, cudaMemcpyHostToDevice), "ids copy");
    int32_t *d_res_ok, *d_res_miss, *d_res_hits;
    ck(cudaMalloc(&d_res_ok, NE * 4), "res ok");
    ck(cudaMalloc(&d_res_miss, NE * 4), "res miss");
    ck(cudaMalloc(&d_res_hits, NE * 4), "res hits");
    std::vector<int32_t> rok(NE, 0), rmis(NE, 0), rhit(NE, -1);
    for (int e = 0; e < NE; ++e) { rok[e] = e; rmis[e] = e; rhit[e] = (rng() % 1000) < 925 ? e : -1; }   // 92.5% resident
    for (int i = 0; i < entries; ++i) if (rng() % 20 == 0) rmis[hids[i]] = -1;   // ~5% of the window's entries miss
    ck(cudaMemcpy(d_res_ok, rok.data(), NE * 4, cudaMemcpyHostToDevice), "res ok copy");
    ck(cudaMemcpy(d_res_miss, rmis.data(), NE * 4, cudaMemcpyHostToDevice), "res miss copy");
    ck(cudaMemcpy(d_res_hits, rhit.data(), NE * 4, cudaMemcpyHostToDevice), "res hits copy");
    int32_t *d_plan, *d_dst4;
    uint32_t* d_skip;
    ck(cudaMalloc(&d_plan, plan_i32 * 4), "plan");
    ck(cudaMalloc(&d_dst4, 16), "dst4");
    ck(cudaMalloc(&d_skip, 4), "skip");
    ck(cudaMemset(d_skip, 0, 4), "skip zero");
    float *h_xo, *m_xo; int32_t *h_io, *m_io, *h_wo, *m_wo, *h_src, *m_src;
    uint32_t *h_seq, *m_seq;
    ck(cudaHostAlloc(&h_xo, (size_t) T * N * 4, cudaHostAllocMapped), "xo");
    ck(cudaHostAlloc(&h_io, entries * 4, cudaHostAllocMapped), "io");
    ck(cudaHostAlloc(&h_wo, entries * 4, cudaHostAllocMapped), "wo");
    ck(cudaHostAlloc(&h_seq, 64, cudaHostAllocMapped), "seq");
    ck(cudaHostAlloc(&h_src, 16, cudaHostAllocMapped), "src");
    ck(cudaHostGetDevicePointer((void**) &m_xo, h_xo, 0), "xo dev");
    ck(cudaHostGetDevicePointer((void**) &m_io, h_io, 0), "io dev");
    ck(cudaHostGetDevicePointer((void**) &m_wo, h_wo, 0), "wo dev");
    ck(cudaHostGetDevicePointer((void**) &m_seq, h_seq, 0), "seq dev");
    ck(cudaHostGetDevicePointer((void**) &m_src, h_src, 0), "src dev");
    const auto time_us = [&](const char* what, auto&& fn) {
        for (int i = 0; i < 30; ++i) fn(i);
        ck(cudaDeviceSynchronize(), "warm sync");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "evt"); ck(cudaEventCreate(&e1), "evt");
        ck(cudaEventRecord(e0), "rec");
        for (int i = 0; i < iters; ++i) fn(i);
        ck(cudaEventRecord(e1), "rec");
        ck(cudaEventSynchronize(e1), "evt sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        const double us = ms * 1000.0 / iters;
        std::printf("  %-30s %8.2f us/call  %6.2f ms / 48-layer window\n", what, us, us * 48.0 / 1000.0);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    };
    std::printf("bell_bench: T=%d K=%d N=%d NE=%d, %d timed iters\n", T, K, N, NE, iters);
    time_us("floor (1x128 mapped copy)", [&](int i) {
        (void) i;
        K::copy_i32_from_mapped_unless(d_dst4, m_src, 4, d_skip, 999u, nullptr);
    });
    time_us("resident_plan (all resident)", [&](int i) {
        K::resident_plan(d_ids, entries, K, d_res_ok, NE, (const uint8_t*) d_cache, nullptr, 16, d_plan, capx, d_skip, (uint32_t) (i + 1), nullptr);
    });
    time_us("resident_hits_plan (92.5%)", [&](int i) {
        (void) i;
        K::resident_hits_plan(d_ids, entries, K, d_res_hits, NE, (const uint8_t*) d_cache, nullptr, 16, d_plan, capx, nullptr);
    });
    time_us("publish_res (all resident)", [&](int i) {
        (void) i;
        K::doorbell_publish_res((const float*) d_x, d_ids, d_res_ok, NE, (int64_t) T * N, entries, m_xo, m_io, m_seq, nullptr);
    });
    time_us("publish_res (5% entries miss)", [&](int i) {
        (void) i;
        K::doorbell_publish_res((const float*) d_x, d_ids, d_res_miss, NE, (int64_t) T * N, entries, m_xo, m_io, m_seq, nullptr);
    });
    time_us("pair: hits_plan + publish_miss", [&](int i) {
        K::resident_hits_plan(d_ids, entries, K, d_res_hits, NE, (const uint8_t*) d_cache, nullptr, 16, d_plan, capx, nullptr);
        K::doorbell_publish_res((const float*) d_x, d_ids, d_res_hits, NE, (int64_t) T * N, entries, m_xo, m_io, m_seq, nullptr);
    });
    time_us("pair: plan + publish_miss", [&](int i) {
        K::resident_plan(d_ids, entries, K, d_res_ok, NE, (const uint8_t*) d_cache, nullptr, 16, d_plan, capx, d_skip, (uint32_t) (i + 1), nullptr);
        K::doorbell_publish_res((const float*) d_x, d_ids, d_res_miss, NE, (int64_t) T * N, entries, m_xo, m_io, m_seq, nullptr);
    });
    cudaFree(d_x);
    cudaFree(d_cache);
    cudaFree(d_ids);
    cudaFree(d_res_ok);
    cudaFree(d_res_miss);
    cudaFree(d_res_hits);
    cudaFree(d_plan);
    cudaFree(d_dst4);
    cudaFree(d_skip);
    cudaFreeHost(h_xo);
    cudaFreeHost(h_io);
    cudaFreeHost(h_wo);
    cudaFreeHost(h_seq);
    cudaFreeHost(h_src);
}

// S31 --gridstall: the gfx1201 dispatch-stall screen for the V620 (grid_pad.hpp).  An idle kernel
// (one float store per block, no sync in the probe call) timed at neighbours of block counts that
// are multiples of 256, plus the 65536-work-item neighbour at 2048 with a 32-thread block.  A fixed
// ~10 us jump on the multiple is the report's signature; "hidden above ~2048 blocks" should make
// the jump vanish there.  Launch shape only - bitwise-safe by construction.
static void grid_stall_probe(int iters) {
    float* out = nullptr;
    ck(cudaMalloc(&out, 4096 * 4), "grid probe out");
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    struct S { int blocks, threads; };
    static const S SIZES[] = {
        {255, 128}, {256, 128}, {257, 128},
        {511, 128}, {512, 128}, {513, 128},
        {767, 128}, {768, 128}, {769, 128},
        {1023, 128}, {1024, 128}, {1025, 128},
        {1535, 128}, {1536, 128}, {1537, 128},
        {2047, 128}, {2048, 128}, {2049, 128},
        {2047, 32}, {2048, 32}, {2049, 32},
    };
    std::printf("grid_stall_probe: idle kernel, %d iters per size (a fixed jump at a 256-multiple is the stall)\n", iters);
    for (const S& s : SIZES) {
        for (int i = 0; i < 30; ++i) K::native_grid_stall_probe(out, s.blocks, s.threads, st);
        ck(cudaDeviceSynchronize(), "warm sync");
        cudaEventRecord(e0, st);
        for (int i = 0; i < iters; ++i) K::native_grid_stall_probe(out, s.blocks, s.threads, st);
        cudaEventRecord(e1, st);
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("  blocks=%4d thr=%3d: %8.2f us/call%s\n", s.blocks, s.threads, ms * 1000.0 / iters,
                    s.blocks % 256 == 0 ? "  <-- 256-multiple" : "");
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(st);
    cudaFree(out);
}

int main(int argc, char** argv) {
    std::vector<int> cols = {1, 2, 3, 4, 6};
    int iters = 50;
    double bw = 0;
    bool packed = false;   // --packed: time the registered packed copies (STRATA_Q8_PACKED=1 path) and check bitwise
    bool parity = false;   // --parity: every column of a multi-column call is bitwise the single-column call on it
    bool bell = false;   // --bellbench: the router-ring pair decomposition (plan + doorbell publish)
    bool vdrdiff = false;   // --vdrdiff: the S30 VDR=4 screen arm (time it, then max rel diff vs the VDR=2 reference)
    bool gridstall = false;   // --gridstall: the gfx1201 dispatch-stall probe (grid_pad.hpp) on this card
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cols" && i + 1 < argc) cols = ints(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--bw" && i + 1 < argc) bw = std::atof(argv[++i]);
        else if (a == "--packed") packed = true;
        else if (a == "--parity") parity = true;
        else if (a == "--bellbench") bell = true;
        else if (a == "--vdrdiff") vdrdiff = true;
        else if (a == "--gridstall") gridstall = true;
    }
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("q8_gemv_bench: %s\n", prop.name);
    std::mt19937 rng(7);
    if (bell) {
        bell_bench(iters >= 2 ? iters * 6 : 300);
        return 0;
    }
    if (gridstall) {
        grid_stall_probe(iters >= 2 ? iters * 6 : 300);
        return 0;
    }
    for (const Shape& s : SHAPES) {
        const size_t bytes = (size_t) s.n_out * (s.n_in / 32) * 34;
        const int copies = (int) std::max<size_t>(1, std::min<size_t>(16, ((size_t) 512 << 20) / bytes));
        std::vector<uint8_t> host(bytes);
        for (size_t b = 0; b < bytes; b += 34) {   // fp16 scale 0.01 (0x211f), then random int8 weights
            host[b] = 0x1f;
            host[b + 1] = 0x21;
            for (int k = 0; k < 32; ++k) host[b + 2 + k] = (uint8_t) (rng() & 0xff);
        }
        std::vector<void*> w(copies);
        for (auto& p : w) {
            ck(cudaMalloc(&p, bytes), "malloc w");
            ck(cudaMemcpy(p, host.data(), bytes, cudaMemcpyHostToDevice), "copy w");
        }
        // --packed: the STRATA_Q8_PACKED=1 path (native_mmvq.cu): a lossless load-time repack, aligned streaming
        // loads, bitwise-equal outputs. Registered here the way native_dense.cpp registers engine tensors.
        bool packed_here = false;
        std::vector<void*> w2(copies);
        if (packed && K::native_q8_0_packed_eligible(s.n_in, s.n_out)) {
            std::vector<uint8_t> phost(bytes);   // same total size: n_in bytes/row + (n_in/32)*2 scale bytes/row
            K::native_q8_0_pack_host(host.data(), phost.data(), s.n_in, s.n_out);
            for (auto& p : w2) {
                ck(cudaMalloc(&p, bytes), "malloc w2");
                ck(cudaMemcpy(p, phost.data(), bytes, cudaMemcpyHostToDevice), "copy w2");
                K::native_q8_0_packed_register(p, w2[&p - w2.data()], s.n_in, s.n_out);
            }
            packed_here = true;
        } else if (packed) {
            std::printf("  (packed: shape not eligible, skipped)\n");
        }
        const int maxc = *std::max_element(cols.begin(), cols.end());
        std::vector<float> xh((size_t) s.n_in * maxc);
        for (auto& v : xh) v = std::normal_distribution<float>(0.f, 1.f)(rng);
        float *x = nullptr, *y = nullptr, *y2 = nullptr;
        void* xq = nullptr;
        ck(cudaMalloc(&x, xh.size() * 4), "x");
        ck(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x copy");
        ck(cudaMalloc(&xq, K::native_q8_1_bytes(s.n_in, maxc)), "xq");
        ck(cudaMalloc(&y, (size_t) s.n_out * maxc * 4), "y");
        ck(cudaMalloc(&y2, (size_t) s.n_out * maxc * 4), "y2");
        cudaStream_t st;
        ck(cudaStreamCreate(&st), "stream");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        std::printf("\n%s: %.2f MB, %d copies\n", s.what, bytes / 1e6, copies);
        for (int c : cols) {
            K::native_quantize_q8_1(x, xq, s.n_in, c, st);
            for (int i = 0; i < 3; ++i) K::native_mmvq(8, w[i % copies], xq, y, s.n_in, s.n_out, c, st);
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) K::native_mmvq(8, w[i % copies], xq, y, s.n_in, s.n_out, c, st);
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            const double us = 1000.0 * ms / iters, gbs = bytes / (us * 1e3);
            std::printf("  %d col%s: %8.1f us  %7.1f GB/s%s\n", c, c == 1 ? " " : "s", us, gbs,
                        bw > 0 ? (" = " + std::to_string((int) (100 * gbs / bw + 0.5)) + "% of bw").c_str() : "");
if (vdrdiff) {   // S30: the VDR=4 screen arm - the same timing loop as the VDR=2 reference above, then the parity gate
                cudaEventRecord(e0, st);
                for (int i = 0; i < iters; ++i) K::native_q8_0_mmvq_vdr4(w[i % copies], xq, y2, s.n_in, s.n_out, c, st);
                cudaEventRecord(e1, st);
                ck(cudaEventSynchronize(e1), "sync");
                cudaEventElapsedTime(&ms, e0, e1);
                const double us4 = 1000.0 * ms / iters, gbs4 = bytes / (us4 * 1e3);
                std::printf("        vdr4: %8.1f us  %7.1f GB/s%s\n", us4, gbs4,
                            bw > 0 ? (" = " + std::to_string((int) (100 * gbs4 / bw + 0.5)) + "% of bw").c_str() : "");
                std::vector<float> a((size_t) s.n_out * c), b((size_t) s.n_out * c);
                ck(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost), "y down");
                ck(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost), "y2 down");
                double maxrel = 0;
                for (size_t k = 0; k < a.size(); ++k) {
                    const double diff = std::fabs((double) a[k] - (double) b[k]);
                    const double base = std::max(std::fabs((double) a[k]), 1e-30);
                    maxrel = std::max(maxrel, diff / base);
                }
                std::printf("        vdr4 vs vdr2: max rel diff %.3e %s\n", maxrel, maxrel <= 2e-3 ? "(within 2e-3)" : "(EXCEEDS 2e-3)");
                if (maxrel > 2e-3) { std::printf("q8_gemv_bench: vdr4 parity failed\n"); return 1; }
            }
            if (parity && c > 1) {   // S27: the multi-column invariant under any env arm (STRATA_Q8_ROWS/NW)
                void* xq1 = nullptr;
                ck(cudaMalloc(&xq1, K::native_q8_1_bytes(s.n_in, 1)), "xq1 alloc");
                std::vector<float> ym((size_t) s.n_out * c), y1((size_t) s.n_out);
                ck(cudaMemcpy(ym.data(), y, ym.size() * 4, cudaMemcpyDeviceToHost), "ym down");
                bool same = true;
                for (int j = 0; j < c && same; ++j) {
                    ck(cudaMemsetAsync(y, 0, (size_t) s.n_out * 4, st), "memset y");
                    K::native_quantize_q8_1(x + (size_t) j * s.n_in, xq1, s.n_in, 1, st);
                    K::native_mmvq(8, w[0], xq1, y, s.n_in, s.n_out, 1, st);
                    ck(cudaMemcpy(y1.data(), y, y1.size() * 4, cudaMemcpyDeviceToHost), "y1 down");
                    same = std::memcmp(ym.data() + (size_t) j * s.n_out, y1.data(), (size_t) s.n_out * 4) == 0;
                }
                cudaFree(xq1);
                std::printf("        parity vs single-column: %s\n", same ? "identical" : "DIFFERENT");
                if (!same) { std::printf("q8_gemv_bench: parity failed\n"); return 1; }
            }
            if (packed_here) {   // the same call now routes to the packed kernel; check it bitwise
                ck(cudaMemsetAsync(y2, 0, (size_t) s.n_out * c * 4, st), "memset y2");
                K::native_mmvq(8, w[0], xq, y2, s.n_in, s.n_out, c, st);
                std::vector<float> a((size_t) s.n_out * c), b((size_t) s.n_out * c);
                ck(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost), "y down");
                ck(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost), "y2 down");
                const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
                std::printf("        packed check: %s\n", same ? "identical" : "DIFFERENT");
                if (!same) { std::printf("q8_gemv_bench: packed output differs\n"); return 1; }
            }
        }
        for (auto p : w) cudaFree(p);
        if (packed_here) {
            for (const void* p : w2) K::native_q8_0_packed_unregister(p);
            for (auto p : w2) cudaFree(p);
        }
        cudaFree(x);
        cudaFree(xq);
        cudaFree(y);
        cudaStreamDestroy(st);
    }
    return 0;
}
