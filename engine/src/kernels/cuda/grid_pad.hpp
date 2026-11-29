// src/kernels/cuda/grid_pad.hpp - the gfx1201 grid-size dispatch stall workaround, screened for gfx1030.
//
// ROCm/legacy-rocm-build#6689, ROCm/TheRock#8634 (first measured on gfx1201, llama-cpp-rdna-boosts r226 /
// issue #277): a dispatch whose BLOCK COUNT is a multiple of 256, or whose WORK-ITEM count is a multiple of
// 65536, waits ~6-11 us before it runs (a 512-row BF16 GEMV: 17.8 us at 512 blocks vs 8.8 us at 513).
//
// A launch site that can take one extra block (the kernel returns at once for a block past its last row)
// calls grid_stall_padded() and adds that block.  The arithmetic is unchanged: the padded block only runs the
// kernel's row guards.  A one-step pad that would LAND ON ANOTHER TRIGGER is refused (returns false) rather
// than padded for nothing - an unpaddable site must not silently launch a block that stalls again.
//
// SCREEN POLICY: STRATA_GRID_STALL_PAD=1 opts in; the default path stays byte-identical until measured
// (repo rule: new features are opt-in).  To back it out once AMD ships the fix, delete this helper and its
// call sites (grep grid_stall_padded) - the kernels' guards are harmless left in.
//
// MEASURED ON: V620 (gfx1030) 2026-11-29 - screen NEGATIVE: the probe shows no stall at any 256-multiple
// or 65536-work-item grid (3.20 us at 256 blocks to 4.21 us at 2049, smooth ~0.5 ns/block scaling), and
// the STRATA_GRID_STALL_PAD=1 A/B is +/-0.3% noise. The stall is a gfx1201-family workaround; on this
// card the helper and its call site are inert (env-gated, default path byte-identical). See the notes.
#pragma once

#include <cuda_runtime.h>

#include <cstdlib>

namespace strata::kernels {

static inline bool grid_stall_padded(dim3& grid, const dim3& block) {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool on = [] {
        const char* e = std::getenv("STRATA_GRID_STALL_PAD");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (!on) return false;
    const long long nblk = (long long) grid.x * grid.y * grid.z;
    const long long nthr = (long long) block.x * block.y * block.z;
    if (nblk <= 0) return false;
    const bool triggered = (nblk % 256 == 0) || ((nblk * nthr) % 65536 == 0);
    if (!triggered) return false;
    const long long padded = nblk + 1;
    if (padded % 256 == 0 || ((padded * nthr) % 65536 == 0)) return false;   // refused: the pad would stall too
    grid.x = (unsigned) padded;
    return true;
#else
    (void) grid;
    (void) block;
    return false;
#endif
}

}  // namespace strata::kernels
