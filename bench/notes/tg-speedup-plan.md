# TG speed-up plan (gfx1030 / V620)

Recorded 2026-11-23 on branch `v620-gfx1030-tuned` (generation 6: 0.2.20-dev + F-2 + GDN env).
This is the working document for the decode-side speed-up campaign; the migration doc's sections 6.39-6.41
hold the one-line records and point here. Each idea gets a Status update and its verdict appended
below as it is measured, same discipline as the migration doc's experiments.

## Current status (2026-11-27)

- Adopted, tier-confirmed: `STRATA_NO_MMVQ_ROWS2=1` (stage 1) + `STRATA_TSUM=1` (stage 1b).
  The confirmation ladder measures the stack at +2.1/+3.2/+1.8/+3.7% TG (16k/32k/64k/128k),
  PP +-0.4%, bit-exact, no flag interactions. Both are in the daily config.
- Adopted, tier-confirmed (11-28): `STRATA_NO_PCIE_STAGING=1` - build-list item 1, the zero-miss
  staging gate. With `--pcie-frac 0` the pool plans no PCIe share, but the partial-residency
  branch still enqueued the staging fetch (384 empty blocks), the rebase and the PCIe grouped
  run per layer and group; with the flag the graph skips them at capture time (bit-exact,
  graph-safe). Chat screen +0.1/+1.3/+1.4/+0.8% (PCS vs A, med-of-2 rounds); full tier
  (parking off, med-of-2 counted) +TG -0.8/+1.0/+1.9/+2.2%, PP neutral, ahead in 9 of 12
  per-pass-per-tier pairs. In the daily config. Migration doc §6.42.
- Screened, NOT adopted: `STRATA_HEAD_MIX_MULTI=1` - a tier wash twice over (its own sweep and
  the ladder's D-C step).
- Code-complete, bit-exact, wash (11-28): build-list item 2, the native router for the windowed
  routing path (`STRATA_ROUTE_WINDOW_NATIVE=1`, one `route_multi` per window instead of n
  per-token `moe_route` launches). Chat screen dead even (decode 100.0/99.8, 68.7/68.6,
  71.8/71.9, 73.4/73.3); per-token routing was never the bottleneck at T<=8. Disposition
  CLOSED (11-29): keep merged as a clean opt-in fix, off by default - no measured benefit at any
  width, and a default flip would carry churn without a number; revisit only if routing ever
  becomes a per-window cost again (e.g. a much wider default window).
- Closed: EXPDEC (idea 11), the AMD EXP_MODE layouts (idea 12), `STRATA_Q8_PACKED` (no effect on
  gfx1030), `STRATA_SELECT_SIMT` (tie - keep 1), DFlash2 (measured slower than MTP twice
  upstream; the daily drafts with the MTP head).
- Aborted, no verdict: the `STRATA_QFUSE_HC` chat screen (see the section at the end).
- Ideas 1-4 (pack rebuilds) stay declined by choice; idea 10 (second card) is hardware, not code.
- Build list progress: item 1 (zero-miss staging gate) adopted 11-28. Item 2 (batched verify
  routing, +2-4% est.) is code-complete, bit-exact, and measured a wash - see above. Item 3,
  taken as plan idea 1 (the expert-profile rebuild on the real workload distribution), measured
  a wash too - the verdict below. The precompute-hoist reading of item 3 was screened first
  (GU_ROWS 32->128 build to cut staging replication 40x->10x: chat A/B wash, 11-28), so
  expert-kernel staging is not a large TG share either. With items 1-3 measured the engine-only
  build list is exhausted; phase 2 B6X-Q8_0 only if the re-run gap arithmetic says so.
- The daily driver serves the adopted stack; HEAD_MIX_MULTI must not be added on the strength of
  its chat screen alone.
- Benchmark protocol: every tier/bench config must carry `--conversation-cache-mib 0` (parking
  off). The 11-26/27 sweeps ran the daily config's parking on, which costs 16k PP ~9%: a
  same-day arm-A pair measured 1089.0/1087.2 (off) vs 989.0 (on) - migration doc §6.40. The
  flag A/Bs above all shared one protocol and stand; their absolute PP is not comparable to
  the 11-23 Gen-6 medians (1061.6-1037.8, parking off).
- A/B harness gotchas: (1) the daily config's top-level `api_key` makes `ab_engine.py`'s
  `wait_ready` hang on the 401 - A/B configs must be keyless (the `/tmp/route-window-base.json`
  pattern); (2) run the tools with the repo venv python (`~/git/Strata/.venv/bin/python`), the
  system python lacks the `regex` module.
- Re-certification (11-27, parking off, med-of-2 counted): arms A and C re-run over the full
  tier - TG +3.9/+1.4/+6.2/+3.1%, PP neutral. The adoption stands under the correct protocol
  (migration doc §6.41; both rows are in the migration story table).
- Inner-loop re-review (11-29, full section at the end): the per-window GPU budget is dense/head
  Q8_0 ~10-12 ms, routed expert GEMMs 9.62, plan+bell 4.74, GDN scan 3.50, attention ~3.1,
  waits/copy/combine ~2.7, plus the 4.00 ms draft on the critical path. Open queue, ranked:
  (a) LDS-staged persistent dense GEMV (a `STRATA_Q8_LDS` lab knob, bitwise-safe design) - est.
  +6-9% TG; (b) plan+bell consolidation (fuse the plan kernel into the router/topk epilogue,
  the publish into the plan kernel) - +1-3%; (c) expert-GEMM tile retune for V620 (the PP thread,
  now quantified as TG lever #2); (d) grouped small-grid GEMV for the latency-bound shapes
  (HC up runs at 21-31% of peak) - +0.5-1.5%; (e) combine into the expert-GEMM epilogue - NOT
  bitwise, parked pending sign-off; (f) draft profile split (rides (a) if the drafter reuses
  the same kernels). Screens first (this session): `STRATA_FUSE_CONVAB=1` (measured -0.3% on
  gfx1201 only, untested here) and `STRATA_DOORBELL_STORE=1` (#649, no V620 disposition) -
  3-arm counterbalanced tier A/B, shared ref arm.
## The per-token budget

Read from `engine/src/split/src/{engine.cu, moe.cuh, dense.cuh, qdot.cuh, iqdot_hip.cuh, model.cpp}`,
the boot log, and the pack layout. Per generated token the GPU moves roughly:

| Stream | Bytes/token | Source |
|---|---|---|
| Routed experts (48 L x 10 x 2.05 MB) | ~0.98 GB | 23.4 GiB VRAM cache, 89.7% hit; misses read ~2 MB blobs from the 46 GiB page-locked arena over PCIe |
| Forced-Q8_0 dense (qkvz, ssm_out, wo, hc down/up, shared experts) | ~0.85 GB | `dense.bin`, 1.43 GiB total, VRAM, every token |
| Output head (2560 x 248320, Q8_0) | 0.68 GB per window | amortized over the ~4 accepted rows of a spec-5 window |
| KV (int8), GDN state, draft model (Q2_0, 802 MiB) | small | VRAM |

Total ~2 GB/token; at TG ~100 tok/s that is ~200 GB/s effective against the V620's ~672 GB/s peak:
30%. The gap is expert-cache miss stalls, the ~400-kernel-per-token launch chain (explicit streams,
no CUDA graphs), and latency-bound small kernels. TG is not noise here; there is headroom.

## The ten ideas, best first

┌────┬──────────────────────────────────────────────────────────────┬──────────────┬────────────┬──────────────┐
│ #  │ Idea                                                         │ Expect       │ Cost       │ Status       │
├────┼──────────────────────────────────────────────────────────────┼──────────────┼────────────┼──────────────┤
│ 1  │ Expert-cache misses: rebuild expert-profile.bin on the real  │ +3-7%        │ cfg        │ WASH 11-28   │
├────┼──────────────────────────────────────────────────────────────┼──────────────┼────────────┼──────────────┤
│ 2  │ Re-pack forced-Q8_0 dense below Q8_0 (qkvz, ssm_out, wo, hc, │ +5-10%       │ med        │ not started  │
├────┼──────────────────────────────────────────────────────────────┼──────────────┼────────────┼──────────────┤
│ 3  │ Output head Q8_0 -> Q6_K or IQ4_XS (0.68 GB per window, 44%  │ +2-4%        │ lo-med     │ not started  │
├────┼──────────────────────────────────────────────────────────────┼──────────────┼────────────┼──────────────┤
│ 4  │ Router logits F32 -> BF16 (ffn_gate_inp forced F32, 252 MB/t │ +1-2%        │ low        │ not started  │
├────┼──────────────────────────────────────────────────────────────┼──────────────┼────────────┼──────────────┤
│ 5  │ Sweep --spec 5 -> 6/7/8 and --spec-min-p 0.70 (chosen before │ 0-5%         │ triv       │ REJECT 11-24 │
├────┼──────────────────────────────────────────────────────────────┼──────────────┼────────────┼──────────────┤
│ 6  │ Fuse the GDN layer's 6-kernel chain: .ab into the Q8Segs mul │ +2-4%        │ med        │ CLOSED 11-25 │
├────┼──────────────────────────────────────────────────────────────┼──────────────┼────────────┼──────────────┤
│ 7  │ Hugepages + memlock raise for the 46 GiB expert arena (vm.nr │ +1-3%        │ sudo       │ CLOSED 11-25 │
├────┼──────────────────────────────────────────────────────────────┼──────────────┼────────────┼──────────────┤
│ 8  │ Sweep the CPU expert share, round 2: 0.05/0.10 + auto/0.55   │ 0-3%         │ triv       │ CLOSED 11-24 │
├────┼──────────────────────────────────────────────────────────────┼──────────────┼────────────┼──────────────┤
│ 9  │ Fuse attention-layer tail (qsa_select -> attn_part -> attn_f │ +1-2%        │ med        │ CLOSED 11-25 │
├────┼──────────────────────────────────────────────────────────────┼──────────────┼────────────┼──────────────┤
│ 10 │ Second V620 (NCARD=2 layer split): cache capacity -> ~99% hi │ +20-40%      │ $$         │ not started  │
└────┴──────────────────────────────────────────────────────────────┴──────────────┴────────────┴──────────────┘

## Order of attack

1. Config sweeps first (5, 8, then 1's reserve/telemetry levers) — an afternoon of tier benches.
2. Hugepages + memlock boot (7) — CLOSED 11-25: already delivered by the THP fallback (see
   Verdicts); no sudo needed.
3. The dense re-pack trio (2, 3, 4) — one `tools/iq_pack.py` rebuild can test all three; verify with
   the parity harness before adopting.
4. Kernel fusions (6, 9) — CLOSED 11-25 before any kernel work: the decode-timing probe bounds
   everything they could touch at ~0.4 ms of a 27.8 ms window (see Verdicts).

## Measurement discipline

TG drift on this box is +/-3-4% same-binary (proven repeatedly; see migration doc section 5). Any
idea claiming less than ~3% needs med-of-5 or interleaved arms, not the usual med-of-3. PP is the
reliable +/-0.3-0.5% signal and several ideas move PP too (7, 10) — watch both.

## Verdicts (append as measured)

**Idea 5 (--spec sweep) — REJECTED (11-24).** Screening at 32k/128k, soak + med-of-3 per arm,
TIERS=32k,128k, spec-5 baseline from the same day. spec 6: TG -6.8% at 32k, -2.2% at 128k.
spec 8: -5.1% / -0.2%. Deeper windows lose: acceptance decays past depth ~4-5 (per-window logs
showed 69-90% while spec 5 ran), and every rejected drafted row costs compute without payback.
spec 5 stays. spec-min-p untuned (a --spec-min-p sweep below 0.70 with deeper drafts is the only
remaining shape here, not scheduled).

**Idea 8 (--pcie-frac sweep) — NEUTRAL, no adoption (11-24).** Same screening protocol.
pcie-frac 0.05: TG -0.3% at 32k, +1.1% at 128k. pcie-frac 0.10: -0.5% / +0.9%. The 128k lean is
inside the +/-3-4% same-binary TG drift band; PP drifted -1.3 to -1.7% at 32k across all four arms
(warm-box order effect), which does not change the TG read. CPU-computed misses are as good as PCIe
reads at a 10.3% miss rate — revisit only if idea 1 raises the miss rate or the second card lands.

Screening numbers (PP/TG, med-of-3):

| Arm | 32k | 128k |
|---|---|---|
| baseline (spec 5, pcie 0.00, same day) | 1054.8 / 99.6 | 1037.8 / 93.7 |
| spec 6 | 1040.3 / 92.5 | 1038.1 / 91.6 |
| spec 8 | 1036.6 / 94.2 | 1039.4 / 93.5 |
| pcie-frac 0.05 | 1036.6 / 99.0 | 1035.2 / 94.7 |
| pcie-frac 0.10 | 1040.7 / 98.8 | 1038.2 / 94.5 |

**Idea 8, round 2 (auto / 0.55) — CLOSED, 0.00 stays (11-24).** The first round only probed the
bottom of the range; the engine's design-intent operating points are higher: with `--pcie-frac`
omitted the native-pack default is 0.55 DMA, and `STRATA_PCIE_FRAC_DEFAULT=auto` probes the link
in the first decode windows. Both arms ran the same screening protocol. The probe itself measured
**27.9 GB/s host->device** vs the CPU pool's effective **78.5 GB/s** on missed experts and revised
0.55 down to 0.15; the bench says even 0.15 loses. Numbers (PP/TG, med-of-3): pfauto (0.15)
32k 1041.8/95.0, 128k 1039.7/91.9; pfd55 (0.55) 32k 1037.2/97.1, 128k 1036.4/93.3 — vs baseline
32k 1054.8/99.1-99.6, 128k 1037.8/93.7. Reading: DMA misses contend with other PCIe traffic in a
way the probe's bandwidth model does not capture, and the CPU computes a missed expert ~3x faster
than the link can fetch it on this box. The calibration-era 0.00 (6.20) is quantified right, not
folklore. Provenance: pcie-frac 0.35 lost on the 0.1.47 stack too (same sweep that adopted 0.00).
Provisional pass files: strata_tier_pass_20261124_{164401,164650,164939,165545,165835,170125}.

**Idea 9 (attention-tail fusion) — CLOSED 11-25, measured before any kernel work.** Two false starts
first: the decode-fusion edits went into src/split (the opt-in multi-card engine, built OFF) and then
into src/qwen35/q36_engine.cu (which only runs qwen35moe files - this model is qwen4exp and decodes
in src/core/layer.cpp via gemv_quantized). Both were dead code for the daily driver; the q36
experiment was reverted before commit, the split-tree edits were left uncommitted, then reverted on 11-25 after review (never built, unused).

The real-engine read also changed the fusion's shape: the 12 attention (QSA) layers carry separate
attn_q/k/v in MIXED types (Q4_K / IQ3_XS / Q3_K_L per layer, equal on 5 of 12), so a row-concat fuse
is type-gated, and the chain it would trim (q/k/v MMVQ + prep + quantize + wo) turned out to sit in a
slice the engine's own probe measures directly. STRATA_DECODE_TIMING=1, 384-token decode, 208 windows,
27.82 ms/window: GPU-reach wait 20.54 ms, of which VRAM-hit expert MMVs are 20.38 ms - i.e. the
entire non-MoE GPU work (attention, GDN, norms, every projection) is ~0.2 ms per window, and host
submit is ~0.18 ms (plan 0.08 + actq 0.09 + jobs 0.01). The fusion classes (wq/wk/wv combine,
quantize fold into the epilogue, per-row prep merge) and the GDN chain fusion (idea 6) can only attack
that ~0.4 ms: an upper bound of ~1.4% of the window if they deleted it outright, below the +/-3-4% TG
noise. Both close. The same snapshot sizes the remaining levers: experts 20.4 ms (ideas 2/3/4
requant, model changes needing sign-off), draft 2.43 ms (spec shape, tuned), CPU-expert misses 1.18
ms at a 93.6% hit rate (idea 1), commit/emit 0.57, adapt wait 0.50, host 1.77.

**Idea 7 (hugepages + memlock) — CLOSED 11-25, already delivered by the THP fallback.** The engine
tries MAP_HUGETLB first, and on this box it fails by design (vm.nr_hugepages=0; the boot log asks for
23983 2 MiB pages) - then falls back to a 2 MiB-aligned anonymous mapping plus MADV_HUGEPAGE. THP on
this host is madvise mode, so the request lands: the live engine's 47,965 MiB arena region reads
AnonHugePages 47,964 MiB - 99.998% huge-page coverage today, the same 2 MiB granularity a 24,000-page
hugetlbfs reservation would provide. The memlock half was moot all along: the process page-locks the
46.8 GiB arena with an 8 MiB RLIMIT_MEMLOCK (ROCm's cudaHostRegister path does not enforce it here).
What explicit hugepages would still buy: immovable pages only (THP can theoretically split/move under
pressure; pinned.cu cites a gfx11 bug where an in-arena huge-page move reset the GPU mid-prompt -
never observed on gfx1030, and the arena is allocated once at boot into free RAM). If that insurance
is ever wanted: stop the server, `sudo sysctl -w vm.nr_hugepages=24000`, start the server - the boot
log will say hugetlb 2 MiB pages instead of the MADV_HUGEPAGE line - at the cost of ~47 GB of
ordinary RAM. Note for any future A/B: STRATA_NO_LARGEPAGES=1 suppresses both the hugetlb try and the
MADV_HUGEPAGE request, so under THP=madvise it gives an approximate (khugepaged-permeable) 4 KB arm,
not a guaranteed one.

## Idea 11 (2026-11-25): EXPDEC on gfx1030 - screened and closed, banner result only

The daily's routed-expert kernels (`native_expert_grouped`, iq_kernels.cu) run the default path on this
card: `STRATA_EXPDEC=1` is only in the gfx12 defaults table (arch_defaults.cpp), and the native pack's
experts are IQ2_S gate/up (type 22) + IQ4_NL down (type 20), layers 0/1 IQ3_XXS(18)+Q2_0(42) and
IQ2_S(22)+Q2_0(42) (packs/iq3_s/native_experts.txt). `expdec_bench` on the V620, real shape, the daily
pair 22/20 single T=4: def 268.1 us / 294 GB/s vs dec 237.1 us / 333 GB/s (-11.6%); 18/20 flat
(258.5 vs 257.9, b2 -7%). EXPDEC `r2` loses on the V620 (gu rows per lane 2 measured 20% slower than
R 1 at real shape). The kernels run at ~45% of the ~672 GB/s peak with per-expert cost a ~6.1 us vs a
~3.1 us pure-DRAM floor, so the micro-bench still leaves headroom, but a real-engine A/B did not show
it: `ab_engine.py` ref vs EXPDEC:STRATA_EXPDEC=1,STRATA_EXPDEC_D20=1, 3 interleaved rounds, the daily
config (logs/ab-expdec.log, ab-expdec.jsonl): decode tok/s within noise, no arm ahead per round and no
per-request arm ahead on the long prompt. Closed: not worth pursuing on gfx1030. What the screen DID
establish: the 20.38 ms expert slice in the idea-9 timing snapshot is ~2/3 real kernel time
(~13-16 ms by micro-bench arithmetic: ~45 hit groups x ~6 us + entries, x48 layers) and ~1/3
bubbles/copies - a kernel-level fix needs a different shape than EXPDEC's, and the remaining ceiling on
one card is the ~2x between a=6.1 us and the DRAM floor.

## Idea 12 (2026-11-25): the AMD grouped-expert layouts (STRATA_EXP_MODE 1/2) on gfx1030 - screened and closed

The gfx906-era wave64 layouts in iq_kernels.cu build for every HIP arch but default to mode 0
("the CUDA layout") everywhere but gfx906; the V620 is also wave64, so the W64 mode (1) was the
one untested free knob on the biggest slice. expdec_bench, real shapes, the daily's dominant pair
22/20 (46 of 48 layers), server stopped, 20 reps x 5 rounds, output parity "identical" in all runs
(no env, and STRATA_EXP_MODE=1 and =2):
  no env  def: T=1 82.3 us (239.5 GB/s), T=2 147.2 us (267.9); dec 132.8 (296.9)
  MODE=1: T=1 90.3 us (218.3), T=2 169.2 us (233.1) - ~10-15% SLOWER than mode 0 at every shape
  MODE=2: 16/20 T=1 68.0 vs 66.2, T=2 124.0 vs 114.6 (+8%) - also slower
With the env set every arm in the bench collapses to one timing (the env overrides the per-choice
mode), so the comparison is mode-X vs mode-0 def, and mode 0 wins both times. The gfx906-tuned
shapes do not transfer to the V620's memory system; the default layout is the best-known config
for the card's expert kernels. Closed: STRATA_EXP_MODE stays unset. Together with idea 11 this
says the remaining ~2x to the DRAM floor is not reachable by any existing alternative layout -
only a new kernel shape (a wave64 Q8_0 DPP GEMV is still unexplored for the dense/head slice,
and row_dot64's 64-lane __shfl_xor butterfly compiles under HIP, so a hand-tuned variant is
possible, just not via env).

## Idea 3 sizing (2026-11-26): the daily's Q8_0 dense/head slice on the V620 - measured, build target confirmed

`q8_gemv_bench` (registered, built), server stopped, V620 (sm_103, L2 4096 KB), 500-rep medians, cold weights:
  head 2560->248320 (675 MB): 430.6 GB/s (w=1) 421.5 (2) 418.0 (3) 410.9 (4) 361.1 (6) - 1.57-1.87 ms per window
  gdn qkv 2560->10240 (27.9 MB): 374.9-388.3 GB/s at w=1-2, 338.5 at w=6
  gdn gate/out (16.7 MB): 306-370 GB/s; qsa q 2560->12288: 384-405; shared expert + kv (1.4-3.5 MB): 108-305 (latency-bound)
  EVERY shape loses 10-25% GB/s from w=1 to w=6 - the verify width is exactly where the loss lands.
Both existing multi-row knobs are inapplicable to the daily: STRATA_B6_MMVQ_ROWS is the K-quant family
(old IQ3_XXS-era pack; b6_mmvq_bench A-vs-B on the V620: B ~= A, mixed +-5%), and STRATA_Q80_ROWS1 is
native_mmvq's sm_120 Q8_0. The daily's Q8_0 routes quantize_q8_0 + s2_gemv_q8, which has NO rows mode.
Accounting: the idea-9 20.38 ms "VRAM-hit expert MMVs" bucket includes the dense/head GEMVs; split
~12-14 ms routed-expert kernels + ~6-8 ms dense/head. Dense+head runs at 46-64% of the ~672 GB/s peak
vs the 83-84% the gfx12 DPP kernels reach, so a wave64-tuned s2_gemv_q8 (multi-col reuse of the
activation fragment, head included) is worth ~2-3 ms/window ~= +7-11% TG - the biggest measured
single-card lever so far. Next: build it (Idea 3 proper).

## Idea 3, stage 1 (2026-11-26): the dense Q8_0 one-row layout (STRATA_NO_MMVQ_ROWS2=1) - measured, adopted-candidate

The sizing pass found the daily's dense Q8_0 projections (attention, SSM, shared expert, head) route through
native_mmvq, whose layouts are per-card: gfx1201 and sm_86 measured the ONE-row-per-block layout faster (73-79% ->
83-84% of peak on gfx1201) and default to it; other cards, including gfx1030, keep two rows "until measured".
STRATA_NO_MMVQ_ROWS2=1 forces one row everywhere and is bitwise exact (each row keeps its own partials and
reduction). Measured today, server stopped (build-hip/q8_gemv_bench --bw 672, 50 reps, cold weights):
one-row wins at nearly every shape and column count: GDN qkv/gate/out -2..-6%, QSA q -2..-4%, QSA k/v -8..-15%,
HC down 10240->320 -24..-32%, head -2..-3% at 2-4 columns (+4% at 6), shared gate/up +10% at 2 columns only
(5 us scale). Real-engine A/B (ab_engine.py, 3 interleaved rounds, logs/ab-rows1.{log,jsonl}): decode medians
+1.3/+1.6/+0.4/+0.3% (chat0/1/2/long), and both arms produced IDENTICAL token counts on every prompt - the
bitwise-exact claim holds at the engine level. Adopt candidate: set STRATA_NO_MMVQ_ROWS2=1 in the daily config.
Still open after this: a B6-style Q8_0 multi-column kernel (activation fragment reused across rows; B6X covers
only the K-quants) plus wave64 tuning - the remaining gap is the 48-60% of peak the best layout still leaves
against gfx12's 83-84%, which sizes the full idea-3 build at ~+5-10% TG.

Full-tier A/B of the same change (llm-benchmark/bench_strata_tiers.py, TIERS=16k..128k, 4 counterbalanced
boots alternating arm order, 2 counted passes each, med-of-4; logs /tmp/ft-*, ~/engines/logs/ftier-sweep.log):
TG ref -> rows1: 16k 101.2 -> 102.6 (+1.3%), 32k 98.8 -> 97.5 (-1.4%), 64k 95.2 -> 99.9 (+4.9%),
128k 93.5 -> 96.0 (+2.6%). PP dead even at every tier (+-0.1% or better; the reduced strata_bench run's
-1% PP was harness artifact). Absolute levels match the canonical tier-sweep record (PP ~985-1043,
TG ~93-101). Verdict: TG +1.3..+4.9% at three tiers, wash at 32k, PP-neutral, bit-exact outputs -
the layout stays adopted. Supersedes the reduced strata_bench 4K/16K/32K probe run in between.

## Idea 3, stage 2 (planned 2026-11-26): B6X-style Q8_0 multi-column kernel + wave64 tuning - ENGINE-ONLY build

Scope: kernel source + bench + env flag. No pack rebuild, no re-quantization, no model data, no quality
change. All work in engine/src/kernels/cuda/s2_gemv.cu (+ dispatch in layer.cpp gemv_quantized), opt-in
behind an env flag so the default path stays byte-identical until measured (the STRATA_NO_MMVQ_ROWS2
pattern). Bitwise parity (memcmp, exit 1 on diff, mmvf_rows_parity/native_dense_parity templates) is the
acceptance test at every step.

The build itself: the daily's dense/head Q8_0 dot (s2_gemv_q8) re-reads the activation blocks once per
output row; at verify width w=5-7 that is w-fold redundant activation traffic. Two levers:
1. a B6X-style multi-column Q8_0 kernel - activation block loaded once, reused across w rows
   (B6X exists only for the K-quant family today; the Q8_0 path has no rows mode at all);
2. wave64 tuning - DPP row reductions and v_dot4 int8 intrinsics (all present on RDNA2;
   row_dot64's 64-lane __shfl_xor butterfly already compiles under HIP).

Phases (bench-first):
1. Screen cheap variants in q8_gemv_bench (dp4a dot vs per-quad dequant, column-paired loads);
   cold weights, GB/s per shape/width, memcmp exact. Decides the direction before kernel writing.
2. Write the multi-column kernel (w up to 8), bitwise parity vs s2_gemv_q8.
3. Real-engine A/B on the full tier harness (bench_strata_tiers.py, counterbalanced boots), env-flag arms.
4. Adopt only on a measured win: gfx1030 entry in arch_defaults, documented with numbers.

Target: dense+head ~6-8 ms/window of the ~14 ms TG window at 46-64% of peak vs gfx12's demonstrated
83-84% - closing even half is ~+5-10% TG, stacking on stage 1's +1-5%. The ceiling is extrapolated from
Cost: days-scale. Status: phase 1 DONE (below), phase 2 (the kernel) next.


Recon update (11-28, before the first stage-2 session) - the text above predates the TSUM
adoption and needs these corrections:

- The multi-column kernel EXISTS and is ADOPTED. The daily's projection path is
  native_mmvq.cu's P3 ncols=2..8 kernels: `native_mmvq_multi_kernel` (~:1260),
  `SmallTraits<Q80Block, 8>` (:1192), `Q80Block` (:121, static_assert :147), `small_q8_dot`
  (:833), TSUM in `s26_tsum.cuh`. The boot log confirms it: "300 native projection matrices,
  2018.88 MiB of weights, served natively". `s2_gemv_q8.cu` is a 96-line round-186 correctness
  kernel (dequantizing, dp4a deferred) - NOT the daily head path.
- Stage 2 is therefore wave64 MICRO-OPTIMIZATION of the adopted kernel, not a new kernel: the
  bench has it at 46-64% of the 672 GB/s peak (gfx12: 83-84%), and the remaining gap is
  layout/occupancy/memory-pipeline, not missing instructions.
- Instruction facts: on HIP, `STRATA_DP4A` maps to the real `__dp4a` (v_dot4_i32_i8, RDNA2);
  dp4a.hpp's 4x-v_mad fallback is CUDA/Pascal-only. 64-lane __shfl_xor reductions already run
  (native_mmvq.cu:2536). Do not budget a session for porting v_dot4 - it is already compiled in.
- Column invariant: adding columns only scales activation loads, never weight re-reads, and every
  column is bitwise equal to a single-column call. Any variant must keep it: changing the
  thread->block mapping changes the per-thread accumulation order and breaks parity.
- Harness: q8_gemv_bench drives the REAL engine call (native_mmvq) over the true shapes (GDN
  qkv/gate, QSA q, HC, shared, head 2560->248320), --cols picks the widths, --packed toggles the
  registered packed path with a bitwise check. It CANNOT run while the daily server holds VRAM
  (HSA alloc failure) - stop ~/bin/strata-serve first, restart after.
- Variant checklist for the sweep (bench-first, one knob at a time, memcmp-exact): warps per
  block (NW), ROWS per block for Q8_0, threads per 32-byte block (T=4 today; T=8 with one int
  per thread), activation staging width, unroll factor. Grid rule today: ROWS<=2 -> 4 minBlocks,
  else 1.
Phase 1 screen (2026-11-26, q8_gemv_bench --bw 672 on the V620, cold weights, memcmp-exact, 30 reps):
- STRATA_Q8_PACKED=1 (the packed Q8_0 decode layout, +10-12% on gfx1151 dense shapes) has NO effect on
  gfx1030: within +-1% at every shape x column count, bitwise identical. Closed - the gfx1151 win does not
  transfer. (Packed-shape heads were skipped as ineligible; the eligible shapes showed the same flatness.)
- STRATA_TSUM=1 (the transposed cross-warp summation, `kTsum`, in the multi-column path) is a real,
  free, bitwise-exact win in the multi-column kernel. Medians, ref -> TSUM:
  GDN qkv 2560->10240: 2c +1.3%, 3c +1.5%, 4c +2.9%, 6c +5.6%, 8c +5.4%;
  GDN gate 2560->6144: 2c +1.9%, 4c +4.6%, 6c +8.3%, 8c +7.9%;
  QSA q 2560->12288:   2c +1.2%, 4c +2.5%, 6c +5.6%, 8c +4.7%;
  head 2560->248320:   4c +2.5%, 6c +11.4%, 8c +13.7%.
  Width 1 is the exact kernel and is untouched. Packed+TSUM = TSUM alone.
- Why it matters: the daily's spec-5 verify windows are 5-7 wide, exactly the columns where TSUM pays,
  and the dense/head slice is the stage-1 target. Micro-bench suggests ~+2-4% TG at verify-heavy widths;
  the full tier harness decides. Next: engine A/B of STRATA_TSUM=1 on bench_strata_tiers.py, then
  phase 2 (the B6X-style multi-column kernel) only if the residual gap justifies it.

- Full-tier A/B (2026-11-26, /tmp/tsum-tier.sh, same counterbalanced methodology as stage 1:
  2 boots per arm, 3 passes each, med-of-passes; both arms on the adopted rows1 baseline;
  logs ~/engines/logs/tsum-tier-sweep.log, /tmp/tsum-*-r*.log), medians, ref -> TSUM:
  | tier | ref TG | TSUM TG | TG d  | PP d  |
  | 16k  | 102.0  | 101.0   | -1.0% | +0.1% |
  | 32k  |  98.6  | 102.1   | +3.5% | -0.3% |
  | 64k  |  97.8  |  99.5   | +1.7% | -0.0% |
  | 128k |  96.0  |  96.6   | +0.6% | +0.2% |
- Verdict: adopt. Positive at 3 of 4 tiers (mean ~+1.2% TG), PP dead neutral, bit-exact outputs;
  the 16k -1.0% is inside the +/-1-2% boot noise and is the shortest-window tier (least TSUM
  benefit expected). 32k +3.5% is the strongest single-tier result of the campaign and is the
  tier where stage-1's rows1 was a wash, so TSUM composes with rows1 rather than overlapping it.
  Micro-bench predicted +2-4% at verify-heavy widths; the engine delivers +1.7-3.5% there.
  Daily-config change (STRATA_TSUM=1) recorded 2026-11-26. Phase 2 (the B6X-style
  multi-column kernel) stays conditional: with stage 1 + TSUM adopted, re-run the dense/head
  share arithmetic before deciding the remaining gap justifies days of kernel work.

## Idea 3, stage 1c (2026-11-27): STRATA_HEAD_MIX_MULTI=1 - screened, tier wash, NOT adopted

The drafter's multi-row head-mix path (CUDA-default-on, HIP opt-in via the gfx12 defaults table,
mtp.cpp). Chat A/B (3 interleaved rounds, logs/ab-headmix.log): decode medians +0.4/+0.6/+2.6/+0.6%
(ref 100.2/68.6/70.2/72.5), token counts identical on every request - bit-exact, but 3 of 4 inside
the noise floor. Full tier (headmix-tier.sh, same counterbalanced methodology, med of 4 counted
passes): ref TG 103.6/100.0/99.5/95.2 vs headmix 103.3/99.1/98.8/96.1 = -0.2/-0.9/-0.7/+1.0%,
PP +-0.1%. Verdict: a tier wash. NOT adopted; the daily config keeps rows1+TSUM only. Two
independent measurements (this sweep and the ladder's D-C step below) agree it is noise-level.

## Confirmation sweep (2026-11-27): 4-arm cumulative flag ladder - adopted stack +2.1-3.7% TG

One-sweep replication of all three stages under identical same-day conditions (ladder-tier.sh,
2 counterbalanced boots per arm A,B,C,D then D,C,B,A, 1 soak + 2 counted passes each, med of 4
counted passes; arm A = session-start env minus the three flags, everything else unchanged):
A none / B +rows1 / C +TSUM / D +headmix, TG tok/s:

  tier |   A     B     C     D   | B-A   C-B   D-C   |  D-A
  16k  |  99.7  99.9  101.8 103.7 | +0.2  +1.9  +1.9  | +4.0%
  32k  |  97.1  99.0  100.2 100.8 | +2.0  +1.2  +0.6  | +3.9%
  64k  |  97.0  98.2  98.7  100.6 | +1.2  +0.5  +1.9  | +3.6%
  128k |  94.2  96.5  97.7  97.4  | +2.5  +1.2  -0.3  | +3.5%

PP +-0.4% worst cell - prompt-path neutral throughout. Every step is direction-consistent with
its historical stage measurement inside boot noise; no flag interaction in either direction.
Headline for the record: adopted stack (A->C) is +2.1/+3.2/+1.8/+3.7% TG; the full ladder
(A->D, including the unadopted headmix) is +3.5-4.0% at every tier. Campaign total from the
adopted config: ~+2.7% mean TG, bit-exact, PP-neutral - from three closed screens (EXPDEC,
EXP_MODE, Q8_PACKED), one tie (SELECT_SIMT), and two adopted env flags.

## STRATA_QFUSE_HC - screen aborted 2026-11-27, no verdict

The drafter's fused-quantize HC step (default only on gfx1201, #3264). The chat A/B was killed
mid-run when the headmix tier sweep took the server. One complete round exists
(logs/ab-qfuse.log, round 0, single measurements): ref chat0 99.4 / chat1 68.4 / chat2 71.6 /
long 73.7 vs qfuse 94.0 / 68.9 / 69.3 / 63.9 decode tok/s - qfuse behind on 3 of 4 (long -13%),
but a single round sits inside the +-3-4% chat noise and cannot carry a verdict either way.
CLOSED 11-28 (negative): the ab_engine rerun (3 rounds, med-of-3 decode tok/s, A vs QFUSE_HC=1)
puts the fusion behind on 3 of 4 (chat0 93.9 vs 100.5, chat2 69.7 vs 72.2, long 65.3 vs 73.4 = -11%,
chat1 even). The flag list is now fully screened.

Adaptive-tier policy screen (11-28, from the idea-1 findings - the ~10% misses are churn-policy
constrained): EAGER arm = --adapt-min-gain 0.5 --adapt-every 2 (defaults 1.5 / 4), 3 rounds med-of-3
vs the same A baseline: chat0 100.9 (+0.4%), chat1 71.6 (+4.1%), chat2 73.3 (+1.5%), long 67.0 (-8.7%).
More eager adaptation buys a little on short chats and costs -8.7% on long decode - the swap work
outweighs the hit-rate gain. Wash leaning negative; not adopted, no tier run.

## Idea 1 (2026-11-28): expert-profile rebuild on the bench trace - wash, rejected

The plan's premise: decode TG loses to expert-cache misses (89.7% hit) and a profile ranked by the
real workload's routing fixes the placement. Measured in three steps.

1. Oracle trace (`collect_profile_traces.py --mode routing`, 3 one-shot runs on the tier bench's own
   prompt texts - regular-32k/64k/128k, uuid-prefixed, 512 decode tokens each): the decode regime
   touches only ~240-260 distinct experts per layer (min 174, max 301), ~5,300-5,600 routed entries
   per layer. A perfect per-layer top-256 profile covers 99.85-99.96% of routed entries at the
   12,334-slot cache - the working set fits; placement is not structurally impossible.
2. Rebuilt profile (`make_profile_mix.py` on the 3 traces, weight 1:1:1 ->
   `terminal/data/expert-profile-bench.bin`): static coverage at 12,334 slots = **99.88%** vs the
   shipped profile's **52.49%** (whose slots are also uneven across layers, 168-368). Top-set
   overlap only 6,510 of 12,334 - a genuinely different ranking, not a nudge.
3. Full tier A/B (`ep-tier.sh`, parking off, 3 passes, med-of-2 counted; arm A = shipped profile,
   arm B = traced profile, otherwise byte-identical configs): TG +0.2/+1.2/-1.2/-0.8%
   (16k/32k/64k/128k) - wash inside the +/-3-4% band, B ahead 2 of 4 tiers. PP neutral.

Direct check (`STRATA_VERIFY_PROFILE=1`, one 32k request per profile on a fresh boot): 87.6% hit
(shipped) vs 89.0% (traced). A 47-point better static seed moves the runtime hit rate ~1.4 points:
the adaptive tier converges past the profile within the request itself, so the steady-state hit
rate is the adaptive policy's, not the seed's. REJECTED: the profile is only a warm-up seed, and
even the warm-up (PP) shows nothing at the tier; the remaining ~10% misses are churn-policy
constrained and their cost overlaps with GPU work (the CPU pool) rather than stalling the window.
The plan's "+3-7%, biggest lever" estimate came from the expert-profile gap arithmetic - falsified
on this rig. Provenance: traces `/tmp/bench-traces/c0{0,1,2}.trace` (ephemeral), tier results
`strata_tier_pass_20261128_07*.json`, logs `/tmp/ep-{A,B}-r*.log`.

Incident for the record: during the direct check a script bug (`json.dump` to the profile path)
briefly overwrote both profile files (08:09, after the tier A/B had finished). Both restored the
same morning - `git checkout` for the shipped one, a re-run of `make_profile_mix.py` for the traced
one - and the hit check re-run on the restored files. No engine state beyond the two profile files

was touched.

## Stage-2 gate re-run (2026-11-29): the dense/head share arithmetic under the adopted stack - gate PASSES

The conditional the 11-26 TSUM adoption set: re-measure the dense/head share with rows1+TSUM+PCS live
before deciding stage 2. Procedure: daily config + `STRATA_DECODE_TIMING=1` (pass 1) and +
`STRATA_VERIFY_PROFILE=1` (pass 2), server stopped, one 32k prompt (regular-32k.txt),
384-token temperature-0 decode, two requests per boot; scripts `/tmp/dt-run.sh`, `/tmp/dt-run2.sh`;
log lines in `~/engines/logs/daily-engine.log` ("strata decode timing" / "strata decode GPU stages").
The GPU-stage profile (kProfPer stages, GDN/QSA split, `Verifier::profile_report`, verify.cpp:3222)
is the precise attribution tool - use it instead of the old VRAM-hits arithmetic (that counter is a
COUNT of hit groups per layer-window, not milliseconds; the idea-9 "20.38 ms" reading conflated them).

Production window (pass 1, warm request 2): 98 windows, 3.92 tokens/window, 36.88 ms/window
(~106 tok/s at 32k) = GPU-reach wait 27.32 + per-layer host 2.59 + draft 4.00 + commit/emit 0.51.
Adapt wait 0.10, swaps 13.3/window, hit rate 95.5%. The window is ~2x wider than the idea-9
snapshot's 1.85 tokens/window (that snapshot was an early chat decode; do not compare absolutes).

GPU-stage profile (pass 2, warm request, 37.54 ms summed, avg T 4.27):
  routed expert kernels ("VRAM hits"): 9.62 ms/window (7.28 GDN + 2.34 QSA; ~40.7 hit groups per
    layer-window, ~4.9 us each - consistent with the EXPDEC micro-bench)
  DENSE/HEAD Q8_0 slice: ~10-12 ms/window - q8+qkv gemv 2.98 + GDN out-proj 1.88 + QSA q+q-idx 1.43
    + QSA q8 kv 0.15 + QSA out-proj 0.63 + head 1.87 + shared+quant 2.36 (includes quantize and the
    HC down/up GEMVs) + the GDN gate GEMV (~1.7, not separately stamped)
  GDN scan (conv/ab/z/rec): 3.50; attention+scores+topk+kv: ~3.1; plan+bell 4.74 (host gaps on the
    GPU timeline); waits/copy/combine ~2.7
Caveat: prof_on_ disables fuse_rows/sh_fork/fuse_ab, so waits inflate; the dense GEMV stages
themselves are not fused paths and cross-check against the micro-bench (36 layers x 71.3 us c4
qkv = 2.57 ms vs stage 2.98; head 1.62 vs 1.87).

Micro-bench re-run under the adopted flags (q8_gemv_bench --bw 672 --iters 50, cols 1-8,
STRATA_NO_MMVQ_ROWS2=1 STRATA_TSUM=1, /tmp/q8bench-adopted.log; flags verified active by an
on/off A/B - e.g. QSA k/v c4 6.6 -> 5.2 us, HC down 9.9 -> 7.1):
  the widths the engine actually runs are c=4-5 (avg T 4.27). There: GDN qkv 58%, QSA q 60%,
  head 62-63%, GDN gate 54%, out 53% of the 672 GB/s peak; small shapes latency-bound (QSA k/v 42%,
  shared 39-47%, HC up 21-31%); HC down 73-80% (the card CAN run these kernels near 80%+ when the
  shape is right). Every big shape still loses 10-25% GB/s from c=1 to c=6-8.
  vs gfx12's demonstrated 83-84% on the same kernel family.

Arithmetic: the dense/head slice is ~27-32% of the production window (10-12 of 36.9 ms) and runs at
~53-60% of peak. Closing HALF the gap to gfx12's 83-84% saves ~2-3 ms/window = +4-5% TG; closing it
fully is +8-10%. Both clear the +/-3-4% TG noise bar. VERDICT: the gate PASSES - stage 2 phase 1
(the bench-first variant screen) is justified.
Concrete targets the screen should hit first:
  - the head 2560->248320 (675 MB, 1.6-2.4 ms/window, ONE kernel): collapses 64% (c2) -> 62% (c4)
    -> 50% (c6) -> 41% (c8). Likely a grid/occupancy artifact of packing columns per block; a
    variant that keeps the grid wide at high c is worth ~+1-2% TG alone.
  - the wide-column falloff on every big shape (qkv/gate/out/q): the T=4-threads-per-32-byte-block
    and activation staging knobs aim exactly there.
Provenance: /tmp/dt-{cfg,cfg2,body,out-*}.json, /tmp/dt-server{,2}.log, /tmp/q8bench-adopted.log
(ephemeral); the "GPU stages" lines are quoted in full in the daily-engine log of 11-29.

## Stage-2 phase 1, the bench-first variant screen (2026-11-29): no adoptable knob at the operating mix - stage 2 CLOSED

Knobs implemented as lab envs in `native_mmvq.cu`, default off (the adopted path is byte-identical
without them; the `launch_bounds` change only touches the new ROWS=4 instantiation):
- `STRATA_Q8_ROWS=2|4`: rows per block on the Q8_0 rows1 path. Bitwise-safe - each row keeps its own
  partials and cross-warp reduction (the rows1 property), so a column stays bitwise the single-column
  call. ROWS=4 is capped at NCOLS<=4 (tmp[NCOLS][ROWS] plus the TSUM v[P] registers).
- `STRATA_Q8_NW=1|2|8`: warps per block (default 4). Changes the per-thread block order (kbx = tid/T
  steps by BPI, which scales with NW), so outputs are only float-equal - screen arms, never a default
  without a fresh parity route. No NW x ROWS cross arms were built.
- `q8_gemv_bench --parity` (new): per shape and column count, every column is re-run through the
  single-column call and memcmp'd - the multi-column invariant under any arm. 70/70 identical on
  base, r2 and r4. The NW arms fail it by construction and were screened without it.
- The checklist's activation-staging knob was dropped without a build: within one block-iteration
  each activation block is read by exactly one thread-group (T=4 threads split the 32-byte block),
  so there is no intra-block reuse to stage - the reuse is across blocks, which is what ROWS amortizes.

Protocol: two passes per arm (pass 1 warms clocks, discarded - a cold first shape reads ~25% fast:
qkv c1 70.6 us warm-up-pass vs 54.2 us right after an idle gap), `--bw 672 --iters 50 --cols
1,2,...,8` (note: `--cols 1-8` parses as {1}; ints() splits on commas). One run per arm, so deltas
under ~2% are noise; the c>=6 deltas are far above it. Scripts `/tmp/q8screen.sh`, `/tmp/q8join.py`
(rescued to bench/scripts/).

Results (us at each c; delta vs the adopted base arm; base = rows1+TSUM, 672 GB/s peak):

GDN qkv 2560->10240: base 70.1/70.6/71.2/73.1/78.8/86.5/94.0 (c2..c8, 59->44%)
  r2: -1.1/-1.6/-1.7/-1.2/+3.2/+7.2/+8.5%   nw1: -2.7/-2.7/-2.2/-0.8/+5.1/+12.0/+14.9%
  nw2: -0.7/-0.7/-0.4/+1.1/+5.8/+11.1/+13.2%  nw8: +1.6/+2.1/-0.3/-8.3/-8.8/-11.0/-10.0%
QSA q 2560->12288: base 82.4/83.0/83.5/85.8/92.9/102.3/111.2 (60->45%)
  r2: -1.3/-1.4/-1.8/-1.2/+3.4/+7.7/+8.8%   nw1: -2.5/-2.2/-2.3/-0.7/+5.7/+12.4/+15.0%
  nw2: -0.8/-0.6/-0.6/+0.9/+5.9/+11.5/+13.5%  nw8: +2.2/+2.5/-0.2/-8.6/-8.9/-10.9/-10.1%
GDN gate 2560->6144: base 45.6..59.2 (54->42%): r2 -0.2..-1.7 then +1.4/+5.3/+6.6; nw1 -1.3..+0.2
  then +3.8/+9.5/+13.7; nw2 +0.4..+1.1 then +5.0/+9.7/+11.8; nw8 +1.8/+1.5/-0.4 then -6..-10%
GDN/QSA out 6144->2560: base 45.5..53.8 (55->46%): r2 -0.2..-2.4 (no win at any c); nw1 -8.4..-11.0
  EVERYWHERE; nw2 -0.7..-3.7; nw8 +1.3..+0.8 c2-4 then -0.2..-1.5 (this shape wants wide blocks)
QSA k/v 2560->512: base 4.8..5.9 (43->35%): r2 -6..-8.5%; nw1 -18..-21%; nw2 +2..+7%; nw8 -4..-11%
HC down 10240->320: base 6.3..8.3 (82->62%): nw1 -69..-101% (320 blocks x 64 threads = 14% of a
  wave - the grid needs wide blocks); nw2 -14..-29%; nw8 -6..-18%; r2 flat
HC up 320->10240: every arm within 1% of base at every c (runs the small-K layout, not the rows1
  path: n_in/DIV=10 < BPI=64)
shared gate/up 2560->640: base 5.5..9.0 (48->29%): r2 wash; r4 +5.0/+1.6/0/+1.3/0/0/0; nw2
  +10.9/+7.5/+9.1 (the one shape where narrow blocks win at low c); nw1/nw8 -2..-7%
shared down 640->2560: all arms within 2% of base
head 2560->248320 (1 copy, 675 MB): base 1578.9/1592.0/1612.0/1673.0/1900.4/2130.7/2397.6 (64->42%)
  r2: -1.6/-1.6/-1.0/-0.4/+4.5/+6.1/+7.0%   nw1: -3.8/-3.4/-2.6/-0.1/+5.8/+9.8/+10.4%
  nw2: -1.6/-1.7/-1.3/-0.3/+2.0/+4.9/+7.0%
  r4: -2.3/-2.3/-1.6/-0.3/-0.2/-0.1/-0.0%

What the numbers say (measured, not fitted): at c8 the big shapes all sit at a consistent ~2.1-2.3
TB/s of ACTIVATION re-read traffic (each of the n_out blocks re-reads the c columns' 32-byte blocks
from L2: n_out x c x (n_in/32) x 32 B), which is the wide-column falloff the gate section flagged -
not a head grid/occupancy artifact (the head's grid is 248320 blocks; the falloff is the activation
traffic growing with c while the weight stream stays fixed). ROWS and narrow NW both amortize or
spread that traffic, hence their c>=6 wins; NW=8 goes the wrong way. At c2-5 the same shapes are
NOT bandwidth-bound (act traffic 0.8-1.6 TB/s) and not latency-chain-bound (NW=8, one load round
trip per thread, is neutral at c4) - the remaining 53-62%-of-peak is the cost of streaming 34-byte
blocks with wave64 scheduling, which none of these knobs touches.

Verdict: at the engine's operating mix the screen finds nothing to adopt. The daily runs `--spec 5`
on the 16-row HIP build: spec windows are c<=6 and decode averages 3.92 tokens/window, so c2-5
dominates and every arm is a wash there (the c6-8 wins land only on lookup windows and the wide
tiers). Rough best case (r2 or nw1 gated to c>=6 on the wide shapes) is ~+0.1-0.3% TG - an order
below the +/-3-4% noise bar. Stage 2 is CLOSED as diminishing returns at this operating point; the
lab envs stay merged (default off) for anyone running lookup-heavy or wide-window configs, where
nw1/r2 at c7-8 are worth +5-15% per kernel. Closing the campaign as adopted: staging gate (item 1)
+ rows1 + TSUM + no-PCIE-staging, ~+2.7% mean TG over the tiers. The remaining dense/head gap
(~10-12 ms/window at 53-62% of peak) would need a different kernel architecture on RDNA2 (aligned
weight repacking is the packed path, measured no-effect; cross-block activation reuse would need
persistent blocks), not a knob - re-open only with new hardware evidence or a gfx12-class layout
port.

## Inner-loop re-review (2026-11-29): copies, level-pushing, V620 arch - the candidate list

Re-review of the decode inner loop for throughput: fewer copies, work hoisted a level or two up,
V620-specific fixes. Baseline is the 11-29 gate re-run: 36.88 ms/window (32k, avg 3.92 tok/w),
GPU stages (avg T 4.27): routed expert GEMMs ("VRAM hits") 9.62, dense/head Q8_0 slice ~10-12,
plan+bell 4.74, GDN scan 3.50, attention ~3.1, waits/copy/combine ~2.7; plus draft 4.00,
commit/emit 0.51, per-layer host 2.59 (outside the GPU). Hardware: 72 CUs, wave64, no matrix
cores, LDS 64 KB/workgroup (128 KB/CU shared with the 16 KB vector L1).

Already fused or gated (do not redo): the q8_1 image is quantized once per layer and shared
(q8+qkv/q-idx, q8+kv-idx, qdedup); fuse_wait folds the plan+CPU waits; sh_fork overlaps the shared
expert; PDL dependent launches; fuse_hits folds hit counts into the combine; conv+ab fusion exists
opt-in; the doorbell x publish is residency-gated (elementwise.cu:329 - the x copy over PCIe runs
only on layers with a non-resident routed expert; ids + doorbell always go).

Candidates, ranked by (estimated TG x confidence / effort):

1. LDS-staged persistent dense GEMV (lab STRATA_Q8_LDS). The flagship. Persistent grid (~1-2
   waves: 72 CU x 8 blocks x 256 thr), each block stages its activation chunk in LDS once, then
   sweeps the rows it owns (grid-stride), applying the chunk to every row before the next chunk.
   Kills the per-block activation re-read (the 2.1-2.3 TB/s c8 ceiling from the stage-2 screen):
   head c8 goes 5.1 GB of L2 traffic -> ~G x 23 KB (~15-25 MB); qkv c4 105 MB -> ~50 MB. Also
   attacks the c2-5 regime, which is latency-bound (the NW=8-neutral result): LDS hits (~30 cyc)
   replace the L2 round trip in the per-thread load chain. Bitwise-exact: per-row thread->block
   mapping, accumulation order, warp_sum and the cross-warp tree stay the rows1 layout; only the
   load path changes. Screenable in q8_gemv_bench --parity. Shapes in order of win: head
   2560->248320 (biggest n_out/G), QSA q 12288, qkv 10240, GDN gate 6144, out-proj/shared 2560.
   Estimate: dense slice 10-12 ms at 53-62% -> 75-85% saves ~2.5-3.5 ms/window = +6-9% TG.
   Effort: one kernel template + launcher gate, one session to first numbers.
2. plan+bell consolidation (4.74 ms/window, 13%). Per layer: resident_plan (one block, O(n^2)
   in shared, verify_kernels.cu:1754) + doorbell_publish_res (one block, 1024 thr) + the waits.
   Two tiny launches + fences x 108 layers. Fuse the plan into the router/topk epilogue (ids are
   already there) and/or the publish into the plan kernel (it computes what the publish needs);
   the waits stay. Realistic +1-3% TG. Medium confidence - part of the 4.74 is serial
   dependency, not launch overhead.
3. Routed-expert GEMM tile retune (the PP thread, now quantified as TG lever #2): 9.62 ms/window
   at ~4.9 us per expert group. The i8_expert tiles were tuned on a 6700 XT; a V620 pass
   (72 CU, wave64) at +20% saves ~1.9 ms = ~+5% TG. Same bench-first protocol, expert_parity
   for bitwise.
4. Small-grid grouped GEMV for the latency-bound shapes (HC up 21-31%, shared 39-47%, QSA k/v
   42%): batch hc0/hc1 up (+ shared gate/up) into one grouped launch - shared grids, one launch
   less per layer, more blocks resident. The stage-2 screen showed small grids need wide blocks
   (NW=1 collapses HC down), so the grouped kernel keeps 256-thread blocks. Est +0.5-1.5% TG,
   cheap kernel.
5. Combine into the expert GEMM epilogue (skip the expert-output buffer + the combine kernel):
   saves a copy+pass but CHANGES accumulation order - not bitwise, needs the quality sign-off
   route like a pack re-quant. Only if 1-4 leave headroom.
6. Draft (4.00 ms/window, critical path: the next window cannot start before it): check whether
   mtp.draft_long reuses the same dense GEMV kernels (then candidate 1 helps it for free) and
   whether the draft head (draft-vocab subset) has the same shape. Profiling split first.

Cheap env screens before any code (one boot each, parking off, tier A/B if a wash is not enough):
STRATA_FUSE_CONVAB=1 (the conv+ab fusion, measured -0.3% on gfx1201 only - untested on V620,
where the a/b dot chain may weigh differently), STRATA_DOORBELL_STORE=1 (the #649 stored ring -
one store instead of a PCIe read-modify-write per layer; no V620 disposition in the notes).

Order: the two env screens -> candidate 1 (bench-first with --parity, then tier A/B) ->
candidates 2-4 as the screen results dictate. Candidate 3 stays in the PP campaign unless the
user wants it pulled forward - it is TG-relevant and quantified now.

Screen results (2026-11-29, same session): 3-arm counterbalanced tier A/B (ref / +CONVAB /
+DOORBELL, 2 rounds reversed boot order, pass 1 soak, med of 4 counted passes, parking off,
daily-config lineage, /tmp/loop-tier.sh -> bench/scripts/loop-tier.sh):

- STRATA_FUSE_CONVAB=1: 16k -0.4%, 32k +0.5%, 64k -1.4%, 128k -0.5%. Wash, same sign pattern as
  gfx1201's -0.3%. NOT adopted (stays default-off).
- STRATA_DOORBELL_STORE=1: 16k -1.4%, 32k -1.9%, 64k +0.8%, 128k +0.3%. Wash with a slight
  negative lean at short context. NOT adopted (stays default-off).
- PP flat in every arm (+/-0.2%) - the runs are comparable. Neither flag has a V620 disposition
  left open; both are closed with tier numbers.

Next: candidate 1, the LDS-staged persistent dense GEMV (bench-first with --parity, then tier A/B).

Candidate 1 verdict (2026-11-29, same session): the LDS-staged persistent dense GEMV is SCREENED
AND CLOSED - it does not clear the bar. Implemented as STRATA_Q8_PERSIST (lab, default off) in
native_mmvq.cu: a persistent grid (SM x 4 row groups, launch_bounds as the one-shot kernel) whose
blocks grid-stride over the rows, rows-outer/k-inner so every row keeps the rows1 per-thread block
order, warp_sum and cross-warp reduction (bitwise; --parity identical, 69/70 checks per arm); mode
2/4 add the activation set staged once per block in dynamic shared memory (gated <= 48 KiB).

- Screen (q8_gemv_bench --bw 672 --iters 50, cols 1-8, pass 1 discarded): the persistent grid LOSES
  at the 2-5 column mix everywhere. rows1 plain: -28 to -74%; rows2 plain: -8 to -25%; + staging:
  -7 to -35% (and -55 to -86% at 8 columns: the staging costs 2-3 blocks/CU of occupancy).
- Three codegen variants tried on the k-loop (plain, #pragma unroll 2, a software-pipelined one-ahead
  weight prefetch): unroll 2 spills at 4+ columns (-95 to -344%), the pipeline loses another ~25%
  over plain. The one-shot kernel's compiler-scheduled plain loop wins - the hardware block turnover
  (a retiring block is replaced the cycle its reduction ends, with no barrier) already provides the
  latency hiding the in-block row loop was meant to add, and schedules the weight loads better.
- The one measured positive: rows2 (+/- staging) at 7-8 columns, qkv +3.4/+8.6%, q +3.5/+9.3%,
  head +4.7/+12.3% - the same wide-column class the S27 ROWS/NW arms mapped, worth ~+0.1-0.3% TG
  under a gated c>=7 policy at the operating mix (avg 3.92 tok/window). Below the noise bar, as before.
- Disposition: keep the kernel merged, off by default (it is the only bitwise-safe c>=7 lever found;
  a wide-window or lookup-heavy config moves the mix toward 7-8 columns where it wins). The
  candidate's premise - that per-block activation re-reads are attackable by persistence - is
  falsified on V620: the L1 does not hold the activation set across an in-block row sweep (the
  weight stream evicts it), and staging it costs the occupancy that the wide-column regime needs.
  (Unconfirmed static analysis, not a measurement: the L1-eviction reading of the staging-vs-plain
  gap; what is measured is every number above.)


## Candidate 2 (2026-11-29): plan+bell consolidation - CLOSED, the stage was a misattribution

Candidate 2 set out to cut the "plan+bell" stage (4.58 ms/window, 12.6% of 36.4 ms) by fusing the
per-(layer, group) 1-block plan kernel with the doorbell publish into one launch. Measured first:

- Micro-bench (`q8_gemv_bench --bellbench`, 300 iters, engine shapes T=4, K=10, N=2560, NE=512,
  mapped host ring): 1x128 launch floor 4.3 us; resident_plan 4.7; resident_hits_plan 4.5;
  doorbell_publish_res 5.4 (all resident) / 10.2 (with misses, the 40 KB PCIe copy); pair 14.4 us
  -> 0.69 ms/48-layer window. The pair is additive (no overlap) and matches launch-floor physics.
- The engine's stage-17 number could not be reconciled with that, so stage 17 was split with a new
  profile stamp 15 ("pre-plan") before the plan launch (verify.cpp; the names arrays for the trace,
  the per-T report and profile_report all gained the name), and one window's raw GPU stamps were
  dumped (TEMP diagnostic, since removed).
- Warm steady-state per-layer timeline (window 41): routing proj+topk 25-27 us, idle before the
  plan 2.6 us, plan+bell kernels 9.6-10.2 us. The old stage-17 span was [out-proj end -> publish
  end] for GDN layers - because GDN layers stamp no indices 7-14, the delta loop silently pulled
  hc1-up (~58 us) and the routing (~25 us) into it. The GPU is NOT starved: the host enqueues the
  plan 2.6 us after the routing finishes.
- Corrected profile: plan+bell 0.47 ms/window (1.3%), pre-plan 6.80 ms (out-proj + hc1-up +
  routing), VRAM hits 9.4 ms (25%), shared+quant 2.33 ms, head 1.84 ms.
- Disposition: fusing plan+publish saves ~4-5 us/layer (~0.2 ms, +0.5% TG) - below the noise bar.
  CLOSED. The stamp-15 split stays merged: it makes the decode GPU-stage report honest, and the
  stage names now say what they measure.
- New facts for the queue (unconfirmed static reading of the warm timeline, not follow-up work):
  routing proj+topk is 25 us/layer for a 2.6 MB weight read (~100 GB/s effective, 10x off peak) -
  a fused/faster router kernel is worth ~0.7-0.9 ms (+2-2.5% TG) if the top-k can join the GEMV
  epilogue; VRAM hits (9.4 ms) remains the largest single stage.
Queue after this: candidate 2 (plan+bell consolidation, +1-3%), candidate 3 (expert-GEMM tile
retune - PP campaign, TG lever #2, +5%), candidate 4 (grouped small-grid GEMV, +0.5-1.5%).

## External review (2026-11-29): ~/git/llama-cpp-rdna-boosts + ~/git/yue2-rocm-v620

Reviewed the two repos the user pointed at. The llama.cpp patch set (fork 919794500, tip r367,
18 blocks) is RDNA-tuned llama.cpp for the same model family; two of its RDNA2 items were
validated on a V620 by the block contributor (r334, PR #338 - their V620, not the released
tree, and no RDNA2 device in that maintainer's fleet). YuE2 is a music model; its kernels are
not reusable but it carries one hard gfx1030 fact. What transfers to Strata:

1. **MoE rows-abreast K walk** (block 10, `GGML_CUDA_MOE_ROWS_ABREAST`, hunks in
   patches/0010 ~22480-22560). Quantized MUL_MAT_ID **1.26-1.32x at n=1..8 on the V620**,
   bit-identical (each row's K-blocks stay in the same order, so partial sums are unchanged).
   RDNA2-only compile gate. The loop walks K-blocks once with all rows side by side instead of
   an item loop with a divide per (row, K-block): the weight K-block is read once and reused
   across rows, and activations for all rows stay hot. This is a proven design for the expert
   GEMM side of candidate 3 - candidate 3 moves up the queue carrying it.
2. **Q8_0 VDR 2->4** (block 07): 2-4 blocks through one integer chain before one
   scale/convert/fma. Exact by bound (|dot| <= 16*31*127 * scale < 2^22 in int32) - the same
   exactness class as rows1. A candidate for the dense q8 GEMV inner loop and the 53-62% of
   peak gap stage 2 closed on; needs the --parity route before any default.
3. **Grid-stall pad** (r226, issue #277): a fixed ~10 us stall when a grid dimension is a
   multiple of 256, hidden above ~2048 blocks; pads the grid by one block when the shape hits
   the multiple. Bitwise-safe (launch shape only). Cheap screen for Strata's mid-size grids
   (expert GEMMs, cache gathers).
4. **RDNA2 FA tile-cap removal** (block 05) + yue2's GQA-paired split-KV decode (429 GB/s =
   84% of peak on the same V620, both Q heads of a KV head in one block): prefill-side 1.3-2.15x
   on RDNA2 tiles; the decode side says check whether Strata's QSA decode re-reads KV per Q
   head. PP campaign item with a TG-side check.
5. **Adaptive MTP draft depth** (block 02): controller sets draft depth from acceptance
   (clamp 15). Strata runs fixed --spec 5. A separate acceptance/latency campaign, not a
   per-window TG lever - parked.
6. **bf16 emulation on gfx1030** (yue2, measured): emulated bf16 GEMV 29.9 GB/s vs fp16
   262 GB/s (~9x). Check whether any Strata hot path computes emulated bf16 (the hc-read
   kernels read uint16 weights; the router projection's ~104 GB/s effective looks
   small-launch-latency, not bf16-bound - unconfirmed static reading).

Not applicable: WMMA iu8 verify family (RDNA4-only), graph replay width 16 (llama.cpp graph
capture), BF16 KV (Strata runs int8 KV), UMA GTT expert store (APU), ternary weights, narrow
one-warp RMS_NORM (needs ncols <= 128; Strata's norms are 2560-wide), MOE_HOST_POOL transport
ladder (llama.cpp host-pool architecture, no Strata equivalent).

Revised queue:
1. Candidate 3 (expert-GEMM tile retune) - now armed with the rows-abreast K-walk design
   (1.26-1.32x bit-identical on a V620 at n=1..8). Compare Strata's expert kernel loop against
   it first; tile retune only if the loop shape is already right.
2. Cheap screens: grid-stall pad (bitwise-safe), q8_0 VDR-style inner loop (parity-gated).
3. Router fusion (proj+topk, ~25 us/layer for 2.6 MB, +2-2.5% TG estimate).
4. Candidate 4 (grouped small-grid GEMV, +0.5-1.5%).
5. Parked: adaptive MTP depth; GQA-paired QSA decode check (whether Strata re-reads KV per
   Q head) as a five-minute read before deciding.

## External review 2 (2026-11-29): v620, rdna2-vllm-rocm7, flash-attention-rdna2, llama.cpp-1-bit-turbo

Second round of repo reviews. flash-attention-rdna2 is the strongest source (exact HIP
FlashAttention for gfx1030, built from scratch on v_dot2_f32_f16, measured on an RX 6800 XT
- same silicon class as the V620). The other three are build recipes, a vLLM fork pointer,
and a 1-bit llama.cpp fork. What transfers:

**flash-attention-rdna2 (kernels/, PLAN.md):**
1. **`__shfl_xor` compiles to `ds_bpermute_b32` (an LDS op) on HIP - they replaced it with DPP
   and won.** Generic, bitwise-identical, and our kernels use cross-lane reductions in the q8
   GEMV (warp_sum, the cross-warp pass), the norms and top-k. Cheap screen candidate.
2. **Polynomial exp() on FMA instead of `v_exp_f32`**: the transcendental is quarter-rate on
   RDNA2 while FMA is full rate (FA-4's trick, transfers directly). Changes ulps -> parity route
   needed; targets the attention softmax family.
3. **Packing pairs into half2 before an LDS write** removed 32 `v_perm` from the hot PV loop.
   Same class of trick anywhere we stage blocks through LDS.
4. Their decode attention (paged KV, GQA 4, ctx 32768) runs at **505-528 GB/s = 99% of HBM
   bandwidth**; prefill forward reaches 19.8 of 36 TFLOP/s (55% of the v_dot2 issue ceiling,
   target 68%). A decode attention at 99% of peak says the ceiling exists - our QSA decode
   stages have headroom.
5. Negative results, measured (PLAN.md §7): small tiles for occupancy -35%; GQA reuse inside
   a block 0%; K/V register prefetch 0% (Infinity Cache bandwidth-bound at 1.7 TB/s - the same
   conclusion stage 2 reached for the dense GEMV's activation stream); BR 160/192 at BC=32
   -13%. Their 14.2->17.1 TFLOP/s wins came from ISA-level work (`rga.exe` dumps), not from
   tile-size searches. Methodology worth copying: a lab stand with one build, template-parameter
   variants, and gates where "green but same time" means reject.
6. Per-stage FA forward profile (causal S=8192): loads 15.7%, GEMM1 35.7%, softmax 4.4%,
   P->LDS 7.7%, GEMM2 36.4%.

**rdna2-vllm-rocm7:** RDNA2's 64 KB LDS is a hard wall for triton prefill attention
(BLOCK_M=128 needs 80 KB and aborts; they cap at BLOCK_M=64). Corroborates the LDS budget we
already work within. Pointer for later: the opengfx1030/vllm-rdna fork carries
`rdna_hybrid_w4a16` and skinny-GEMV decode paths (code not in this repo).

**v620 (~/git/v620):** build infra (CI images for vLLM/llama.cpp/Strata on ROCm 7). No kernel
tuning, but it points at Hipfire (Kaden-Schutt/hipfire, beta - a RDNA2 engine with custom tuned
kernels) as another possible reference; unreviewed.

**llama.cpp-1-bit-turbo:** 1-bit Q1_0_G128 models, RotorQuant KV, EAGLE3/PHANTOM-X
speculators. Not applicable to iq3_s, except: **RotorQuant KV** (3/4-bit Planar/IsoQuant,
ICLR 2026) is a quality-changing KV lever below our int8 KV - parked pending user sign-off,
with their in-tree FA-over-quantized-KV as the existence proof. Speculator alternatives are
app-level, parked like adaptive MTP depth.

Queue additions: cross-lane reduction DPP screen (bitwise-identical, cheap, touches the q8
GEMV's hottest reduction); polynomial-exp softmax (parity-gated); LDS half2-packing where we
stage through LDS. Everything else slots into the existing queue.

## Static reads (2026-11-29): the five-minute checks and candidate 3's loop comparison

Three reads from the revised queue, done without a build. Two close, one opens a lever.

**GQA-paired QSA decode check: closed, no action.** `qsa_decode_attn.cu` already has the
yue2 structure: `attn_chunk_body` is one block per KV head (`blockIdx.y = kvh`) and loads all
G = 12 query heads of that head into `sq[G][HD]` shared memory (12 KB) before the cell loop,
so each KV chunk read serves all 12 heads. No per-Q-head KV re-read. The 429 GB/s yue2
measured on this same V620 is the shape Strata already runs; the headroom claim stands, but
there is no structural fix to make - any gain would be ISA-level, like FA's own wins.

**gr.cu dtype check: CONFIRMED emulated bf16 on a hot path.** Every accumulation in
`gr.cu` (`gr_down_kernel`, `gr_gate_kernel`, `gr_inject_kernel`, the inject and mean passes)
reads `uint16_t` weights and does a per-element `bf16_bits_to_f32` + scalar f32 multiply -
the exact pattern yue2 measured at 29.9 GB/s vs fp16's 262 GB/s (~9x) on this silicon. The
HC family is ~12% of PP, so the ceiling on that slice is real. Lever: convert the HC weights
to f16 once at load and accumulate over f16 (or pair them through `v_dot2_f32_f16`).
Numerics: bf16 has 8 mantissa bits and f16 has 10, so a bf16 value inside f16's range
converts exactly, but f16's exponent range (6.1e-5 .. 65504) can overflow or flush values a
bf16 weight holds - this is range-changing, not bit-identical, and so it needs the same
quality gate as any default change. First step before any kernel work: a microbench of the
gr_down shape (warp-per-row, 10240-wide reduction) in both dtypes, same binary, to confirm
the 9x transfers to this access pattern; the router projection's ~104 GB/s stays attributed
to small-launch latency until measured otherwise.

**Candidate 3 (rows-abreast K walk): the port is redundant - Strata's loop is already
rows-abreast.** The fork's 1.26-1.32x was measured against llama.cpp's item loop, where the
baseline walks rows one at a time and pays a divide per (row, K-block) to find each row's
expert. `i8_kernel` never had that shape: entries are grouped by expert on the host
(`grp_start`), tiled (`i8_tiles_kernel`, one `tile_off` binary search per block, not per
row/K-block), and each block then walks the K super-blocks once (`for st < ns`, double-
buffered global->LDS) with all BM tile entries resident in shared memory. In the inner
`blk` loop the thread reads its weight rows from LDS once and reuses them across all 16 (TM)
entries; activations are staged once per super-block and reused across the 4 (or 2) weight
rows. That is the rows-abreast design plus the grouping llama.cpp's patch had to synthesize
inside the loop. Candidate 3 therefore reduces to the tile-size retune itself (BM/TM/
variant-A-vs-B, `I8_BLK_UNROLL`, gfx1031 spill history in the comments) - a template-
parameter lab stand on the V620, same methodology as the FA repo's one-build stand, and the
retune should read their negative results first (small tiles for occupancy: -35%).

Queue after this round: (1) cheap screens - grid-stall pad (bitwise-safe), cross-lane DPP
reduction (bitwise-identical), q8_0 VDR 2->4 (parity-gated); (2) gr.cu microbench, then the
f16-at-load conversion behind a quality gate if the 9x transfers; (3) router fusion;
(4) grouped small-grid GEMV; (5) tile retune if the lab stand is wanted at all.

## Cheap screens + gr microbench (2026-11-29, second session): grid-stall REJECT, VDR4 REJECT, DPP ADOPT-CANDIDATE, gr dtype 2.1x-quality-gated

All four runs on the V620, server stopped, cold weights cycled past the 4 MB L2. The S29/S30/S31
screen infrastructure (STRATA_WARP_DPP, STRATA_Q8_VDR4, STRATA_GRID_STALL_PAD + grid_pad.hpp) was
already wired in the tree; this session plumbed the missing q8_gemv_bench --vdrdiff flag (with its
own timing loop), added q8_gemv_bench --gridstall (S31 probe kernel in native_mmvq.cu), and wrote
gr_dtype_microbench (S32, new device TU + host bench + CMake targets).

**1. Grid-stall pad (S31): REJECT on gfx1030 - the stall does not reproduce.** Probe (idle kernel,
one float store per block, timed at 255..257 / 511..513 / 767..769 / 1023..1025 / 1535..1537 /
2047..2049 blocks, block=128, plus 2047..2049 at block=32 for the 65536-work-item trigger, 300
iters): per-call time scales smoothly with block count (3.20 us at 256 blocks to 4.21 us at 2049,
~0.5 ns/block) with NO jump at any multiple of 256 or at the work-item trigger - where gfx1201
reports a fixed ~10 us. Real-kernel A/B confirms (q8_gemv_bench, STRATA_GRID_STALL_PAD=1 vs off):
+/-0.3% across every shape and column count, i.e. noise. grid_pad.hpp and its call site stay
(env-gated, default path untouched - they become inert on this card); the header's "screen
pending" note is now answered: the pad is a gfx1201-family workaround, not a gfx1030 lever.

**2. Q8_0 VDR 2->4 (S30): REJECT - slower at every width, and the parity gate trips at w=6.**
q8_gemv_bench --vdrdiff (GDN qkv 2560->10240, --bw 672): vdr4 vs vdr2 1c 72.9 vs 72.0 us
(+1.2%), 2c 74.3 vs 71.7 (+3.6%), 3c 74.8 vs 73.1 (+2.3%), 4c 76.7 vs 75.9 (+1.1%),
6c 100.0 vs 83.5 (+19.8%). Max rel diff vs the vdr2 arm: 0 (ncols=1, same small kernel),
5.8e-4 / 5.8e-4 / 1.48e-3 (within 2e-3), then 2.132e-3 at 6 cols - over the gate, so the run
aborts there. The llama.cpp block-07 +4.2% at verify width 8 does not transfer to Strata's
V620 q8 path on this shape; the integer chain's exactness holds, but float-partial reordering
pushes a marginal parity fail. STRATA_Q8_VDR4 stays off; SmallTraitsQ80Gen and the wrapper stay
(env-gated) for a future card, or can be reverted.

**3. Cross-lane DPP (S29): ADOPT CANDIDATE - the single best knob from this round.** bitwise by
construction (tplain<16> adds the same pairs as the xor butterfly, fp-add commutes; fmaxf exact)
and q8_gemv_bench --parity reports "identical" at every shape/column under STRATA_WARP_DPP=1.
Timing (means of two ref runs bracketing one DPP run, --bw 672; the pad run doubles as a drift
check): GDN qkv -0.4/-1.3/-1.9/-3.2/-6.2% at 1/2/3/4/6 cols; GDN gate -0.3..-7.3%; GDN/QSA out
-0.2..-2.5%; QSA q -0.2..-6.3%; QSA k/v -2.0/-7.0/-8.2/-10.9/-14.3%; HC down 0..-10.8%;
HC up -4.7..-20.5%; shared gate/up -3.3..-14.3%; shared down -9.2..-21.6%; head -0.0/-0.0/-0.0/
-6.1/-6.6% (head at 1-3 cols exactly 0; the row reductions are a small part of a bandwidth kernel
there, and the win grows exactly where the verify width multiplies the reduction work). The
ds_bpermute (LDS round-trip) -> DPP row_xmask / permlanex16 swap is the FA-rdna2 win reproduced
on this card. Next: engine-level A/B (ab_engine.py ref vs STRATA_WARP_DPP=1, identical-token
check like rows1), then set the flag in the daily config. STRATA_WARP_DPP stays opt-in until
that passes.

**4. gr_down dtype microbench (S32): the 9x transfers as 2.1x, and the f16 arm changes the
activation precision - quality-gated.** gr_dtype_microbench (hc_dim=10240, hc_lr=320, 6 x 6.55 MB
sets cycled cold, 300 iters, 3 interleaved rounds, same binary): bf16-emulated (today's gr.cu
loop: per-element bf16-bits->f32 + fma) 24.2 us / 270.4 GB/s mean vs f16-at-load (half2 loads,
v_dot2_f32_f16 f32 accumulate) 11.6 us / 565.0 GB/s - a 2.09x speedup, NOT the ~9x yue2 measured
for their emulated-bf16 GEMV (29.9 GB/s). gr_down's warp-per-row-piece shape is already at 270
GB/s; the emulated conversion is not 9x-priced here. Numerics: f16 conversion of the same bf16
values is range-exact on this data (0.0000% overflow to inf, 0.0004% below the f16 subnormal
floor from |w| < 2^-14), but arm B rounds the ACTIVATIONS to f16 for the half2 dot: f16 vs bf16
max rel diff 2.1e-1 (near-zero-sum rows blow up the relative metric), rel L1 vs a host double
reference 1.9e-4 vs the bf16 arm's 1.3e-7. So the lever is real (~2x on a ~12%-of-PP slice,
~+2% PP) but it is an activation-precision change, not bit-identical - it sits behind the full
engine-wide quality gate tied to the activation contract (docs/activation-contract.md and the
bf16_gemv_parity contract test), exactly as the earlier static read said.

Queue after this round: (1) DPP engine-level A/B + daily-config adoption (the measured candidate) -
run it per the tier protocol (parking off with --conversation-cache-mib 0, med-of-2 counted, drift
gates, like rows1; the daily server config carries no conversation-cache flag so the A/B must set
it explicitly); (2) f16-at-load behind the activation quality gate, only if the ~2x on the HC slice
is wanted; (3) router fusion (proj+topk, +2-2.5% TG est.); (4) grouped small-grid GEMV; (5) tile
retune if the lab stand is wanted. Grid-stall pad, VDR4, plan+bell, LDS persistent GEMV, EXPDEC,
STRATA_EXP_MODE, head-mix: all closed as measured on this card.

Raw logs for this round (archived): ~/engines/logs/2026-11-29-{gridstall-probe,vdr4-screen,dpp-ref1,
dpp-on1,dpp-ref2,pad-on1,gr-dtype}.log. All screens and the microbench are reproducible from
build-hip/q8_gemv_bench and build-hip/gr_dtype_microbench; the grid-stall probe re-ran clean after
the first pass (server idle, 300 iters) - the 512-block cell reads 3.62 us vs 3.22/3.49 at 511/513,
a ~0.1-0.4 us scheduling wobble, not the gfx1201 fixed ~10 us stall, and the real-kernel pad A/B
(QSA k/v at 512 blocks, pad=1 vs off) is +/-0.3%, so the reject holds.

## DPP engine-level A/B (11-29): the S29 adoption gate (runbook, then result)

Candidate: STRATA_WARP_DPP=1 - bench win -3..-21% at the verify widths, bitwise per q8_gemv_bench
--parity (see the cheap-screens section above). Gate, rows1-style: ab_engine.py, 3 interleaved
rounds, parking off, keyless config; adopt only if the decode medians are not worse and the token
gate holds (identical completion_tokens + identical first-80 chars per prompt across arms), then
set the flag in the daily config and re-certify with the full-tier bench_strata_tiers sweep
(parking off, med-of-4) like rows1.

Config: /tmp/dpp-ab.json = daily (/home/drewster/strata-v620-iq3_s-T9-v6.json) minus `api_key`,
plus `--conversation-cache-mib 0`; exe stays build-hip/strata (the binary carrying the warp_dpp
symbol). Arms: A = ref (adopted stack), B = STRATA_WARP_DPP=1. Command (this repo's tools, the
Strata venv python - harness gotcha (2)):

  ~/git/Strata/.venv/bin/python terminal/tools/ab_engine.py /tmp/dpp-ab.json \
    A:exe=/home/drewster/git/v620-gfx1030-tuned/build-hip/strata \
    B:exe=/home/drewster/git/v620-gfx1030-tuned/build-hip/strata,STRATA_WARP_DPP=1 \
    --rounds 3 --log ~/engines/logs/2026-11-29-ab-dpp.jsonl --port 8090

Daily server is stopped for the run (VRAM) and restarted after. Token gate: diff `n` (usage
completion_tokens) and the text prefixes per (round, arm, tag) from the jsonl; any mismatch
rejects the adoption regardless of the timing.

**Result (same day, both gates run): ADOPTED - set STRATA_WARP_DPP=1 in the daily config.**

Gate 1 - ab_engine chat A/B (3 interleaved rounds, keyless /tmp/dpp-ab.json, parking off, logs
~/engines/logs/2026-11-29-ab-dpp.jsonl): decode medians A vs B = chat0 101.1 vs 100.8 (-0.3%),
chat1 69.4 vs 70.0 (+0.9%), chat2 73.0 vs 72.8 (-0.3%), long 74.0 vs 74.2 (+0.3%) - flat, inside
the +/-3-4% same-binary drift. Token gate PASSES: identical completion_tokens and identical first
80 chars on all 24 rows. The bitwise claim holds at the engine level (construction-exact, as the
kernel --parity said).

Gate 2 - full-tier sweep (bench_strata_tiers.py, 4 counterbalanced boots alternating arm order,
2 counted passes per arm per tier, med-of-4, logs ~/engines/logs/2026-11-29-ft-dpp-<boot>-<arm>.log):
PP dead even at every tier (+-0.15%); TG ref -> DPP = 16k 100.0 -> 99.2 (-0.85%), 32k 99.7 -> 101.9
(+2.21%), 64k 99.0 -> 99.3 (+0.35%), 128k 96.7 -> 97.1 (+0.47%). The 32k cell is above the
per-pass spread (A 98.3/99.5/99.8/100.5, B 98.8/101.1/102.6/104.0); 16k's -0.85% is inside noise
and partly a boot1 warm-up outlier (A 16k pass 103.0 is the high cell of the whole column).

Decision: ADOPT. Three of four tiers faster, mean +0.5%, the 32k (wide-window) tier clearly
faster, PP untouched, token gate passed - and the change is bitwise-safe, so there is no quality
risk to carry a neutral chat screen. The chat A/B flatness matches the kernel bench's own +0.0% at
1-3 columns: the daily single-stream chat workload does not spend its verify width where DPP wins.
Adoption = STRATA_WARP_DPP=1 in the daily config env; no PP re-certification needed (this run
measured it directly, dead even). If a future workload is more verify-width-heavy, re-measure at
that config; the knob is a plain env flag.

## f16-at-load, arm C added (11-29, same day): the quality gate collapses on the default bf16-act path

The first microbench compared arm B (f32 acts -> f16, v_dot2) against arm A (f32 acts, bf16
weights) and reported 2.1e-1 max rel diff / 1.9e-4 rel L1 - which looked like an activation-
precision change. It was an artifact of the bench's F32 ACTIVATIONS: gr.cu's default decode path
reads bf16 activations (uint16 xq), and bf16 -> f16 is EXACT (f16 has more mantissa bits), so the
products are the same values; only v_dot2's pairwise f32-accumulate order changes. Added arm C
(gr_down_f16_bf16acts: bf16 xq converted in-kernel bf16->f32->f16, half2 weights, v_dot2) to
gr_dtype_microbench; run logs ~/engines/logs/2026-11-29-gr-dtype-armC.log.

Means (300 iters, 6 x 6.55 MB sets cold, 3 interleaved rounds): bf16 24.5 us / 267.8 GB/s |
f16(f32 acts) 11.7 us / 561.5 GB/s | f16(bf16 acts) 11.6 us / 562.8 GB/s - ratio 2.10x both arms.
Numerics: rel L1 vs a host double reference over the arm's OWN operands - bf16 1.329e-07 |
f16(f32 acts) 1.866e-04 (the f32->f16 act rounding; NOT the decode path) | f16(bf16 acts)
7.515e-08 (indistinguishable from today's bf16 path; the v_dot2 reorder is ~1e-8). 0.0000%
overflow, 0.0004% of weights below the f16 subnormal floor.

So the f16 lever is NOT precision-changing on the default path: it is 2.10x at the gr_down shape
(~12%-of-PP slice, ~+2% PP equivalent) at the current accuracy. The gate is now the ENGINE one,
not a numerics one: implement f16-at-load behind a flag (weights converted once at load; the gr
kernels take the same bf16 xq, convert in-kernel to f16, half2 v_dot2 accumulate), pass the
existing gr parity harnesses (gr_parity/gr_multi_parity), then ab_engine + the full-tier sweep
exactly like DPP. The f32-activation variant (fp32_activations gr path) keeps the 1.9e-4-class
delta - the flag's default must read bf16 activations.

Queue after this round: (1) f16-at-load IMPLEMENTATION (flag + load conversion + gr kernel pair +
parity + ab_engine + tier sweep) - the gate question is answered, this is the next project;
(2) router fusion (proj+topk, +2-2.5% TG est.); (3) grouped small-grid GEMV; (4) tile retune.

Tier-run harness now versioned: bench/scripts/strata_tier_ab.sh (env-parameterized, counterbalanced
boots, EXE= and KEY=VAL arm specs, VRAM-drain guard, per-run logs <outprefix>-<boot>-<A|B>.log).
The DPP run above was executed with its /tmp prototype; future adoptions (f16 next) use this one.

**11-29, f16-at-load milestone 1 (gr.cu pair) - DONE, gr_parity green.** Scope check first, and it changed
the shape of the project: a flag-gated f16 COPY at load costs +1,236 MiB (hc tensors 1,223.8 + output_hc
12.5 MiB of arena bytes, from the pack index) and the daily config measured 29.8/30 GiB used with ~220 MiB
free - but VRAM is soft here (the model already streams experts; a copy would just evict more experts),
and in-place costs nothing. In-place chosen, which drags prefill in: the hc arena bytes are read by
prefill's gemm family too (prefill.cpp bf16_proj down/up/inject at 5132/5159/5161 on gfx1030 - the fused/
hcd variants need STRATA_PF_PAD, which is off on this card), plus verify's head/final mixer, fused_gr
(STRATA_GR_FAST, off), native_mmvf and the FP32-activation experiment. Converting in place WITHOUT prefill
would silently feed prefill garbage bits. So the full project is: (1) gr.cu f16 kernels [DONE this
session], (2) load-side in-place conversion + refusal wiring, (3) prefill gemm f16-weight route (the piece
the plan's "~+2% PP" actually lives in - gr.cu never runs in prefill), (4) ab_engine + strata_tier_ab.sh
sweep.

What landed: gr.cu gains the arm-C f16 pair (gr_down_f16_kernel with Track F's inject block,
gr_gate_f16_kernel, gr_gate_mean_f16_kernel, gr_inject_f16_kernel; gr_f16_dot2 = amd_mixed_dot /
v_dot2_f32_f16 under HIP, fma fallback elsewhere; reduction tails copied verbatim from the bf16 kernels,
loops walk pairs), a gr_set_f16_weights/gr_f16_weights_enabled setter pair, and loud refusals:
f16 requires the DEFAULT bf16 activation contract (thrown under FP32 activations or native MMVF, in both
gr_read and gr_read_multi) and even hc*n_embd/hc_lr (half2 pairing). NO env var feeds the flag yet - the
setter is meant to be called by the loader AFTER converting buffers; setting it without conversion would
read bf16 bits as f16, which is why milestone 2 must own the env wiring together with the conversion.
gr_parity.cpp gains an f16 block: host bf16->f16 conversion of its own fixtures (f16_bits.hpp), f16 run vs
default run vs reference, byte-identical default-path restore check, null-inject sentinel under f16, and
the FP32-activation refusal. Results at 2560/4/320: vs default rel-L1 5.392e-09, vs reference mixed
2.993e-08 / inject 5.690e-08 - better than S32's 7.5e-8 estimate; all pre-existing gr_parity tests still
green (0 failures).

M2 DONE (11-30): loader conversion + env wiring + refusal matrix, still gated. gr.cu adds
gr_f16_convert_kernel + public gr_hc_convert_f16_inplace (elementwise bf16->f32->f16 RNE, NOT idempotent;
fprintf+exit on launch failure). weights.cpp adds WeightTable::hc_convert_f16(err): walks the gr-read set
(per layer hc_{attn,ffn}_{down,up,inject}; the final mixer's output_hc_{down,up} - no inject there), refuses
non-resident / hc_q8 / non-bf16 forms, converts in place, sets gr_set_f16_weights(true), prints the tensor
count and MiB. weights.hpp adds bool gr_prefill_f16_ready() - the milestone-3 gate, hardwired false until
the bf16_proj f16-weight route lands. generate.cpp (right after the gr setter block, ~6077) reads env
STRATA_GR_F16 and runs the refusal matrix BEFORE converting: --gr-fp32-activations -> refuse, --gr-native-
mmvf -> refuse (this also covers the fused gr read, which rides native), prefill route not ready -> refuse
with the reason, then convert. gr_parity gains "device f16 conversion == host: byte-identical". strata and
gr_parity build clean; all gr_parity tests green. NOT live-testable yet: the refusal path runs after model
load (server holds the VRAM), and gr_prefill_f16_ready()=false means the flag is still inert by design -
enabling STRATA_GR_F16=1 today dies loudly with the prefill reason, exactly as intended.

M3 DONE (11-30): the prefill f16-weight route - the PP side is bit-identical by construction. Finding that
changes the shape of the milestone: on this card the FP16 prompt path (STRATA_HIP_PROMPT_F16, default on for
gfx1030 via prompt_f16_resolve) ALREADY converts every hc weight bf16->f16 RNE into a scratch (bf16_to_f16_rows
in Gemm::bf16's f16_io_ branch, gemm.cu ~1177) before the rocBLAS f16 GEMM, on every prefill call. So
f16-at-load does not change any byte entering the prefill GEMMs - it only moves the conversion from per-call
scratch to one time at load, and drops the conversion pass (a full read+write of all 1.24 GiB of hc weights per
layer's hc projections). Changes: Gemm::bf16 gains bool w_f16 (gemm.hpp/gemm.cu; f16_io_ branch: when w_f16,
call f16_inplace(X, W, ...) on the tensor directly - the same call Gemm::f16 already makes); bf16_proj gains
w_f16 and passes it through; the four plain hc call sites (prefill.cpp 5132 down / 5159 up / 5176 inject; the
second hc half-loop 9328/9329/9330) pass strata::kernels::gr_f16_weights_enabled(). The 9328-cluster's hc_q8
view variant stays untouched (hc_q8 refused at the loader). gr_prefill_f16_ready() flips to true. Refusal
matrix additions (generate.cpp): STRATA_HIP_PROMPT_F16 set but not "1" -> refuse (the rdna2_sgemm path reads
bf16 words), STRATA_PF_HCDOWN / STRATA_HCD_EXACT / STRATA_HC_UPMIX / STRATA_HEAD_MIX_MULTI =1 -> refuse
(direct-bit readers with no f16 form; all opt-ins, default off on this card - HCD_EXACT is a gfx1151 default,
not gfx1030). STRATA_WMMA_GEMM needs no refusal: the RDNA3-only WMMA path declines the shape on gfx1030 and
falls through. gr_parity unchanged and all green; strata + gr_parity build clean. Numerics: decode f16 kernels
(M1 rel-L1 5.4e-9), prefill bit-identical products, verify rides the same gr_read kernels.

M4 GATE 1 RETRACTED (11-30, ~02:30): the ~01:00 token gate was measured against a binary that did not
contain the f16 work at all. Cause: during the WARP_DPP capture investigation the f16 tree (M1+M2+M3,
445 lines) was git-stashed to test the pre-M1 binary and NOT popped; build-hip/strata was rebuilt from
that stashed tree. Arm B's STRATA_GR_F16=1 was therefore a dead flag: both arms ran the identical
f16-free binary, the 12/12 token identity was trivial, and the decode medians (chat0 -0.9%..long +0.5%)
were noise between same binaries. The logs (~/engines/logs/2026-11-30-ab-f16.jsonl) stay on disk as an
A/A calibration record, not a gate. Fresh state after recovery: stash popped, tree restored (no
conflicts), gates re-run against the real f16 binary below.
URGENT SIDE FINDING (11-30 ~01:30), separate from f16: STRATA_WARP_DPP=1 (adopted 11-29) breaks the
verify-window graph capture TONIGHT - every boot with the flag fails at the first chat request with
"window warm-up: a window failed: verify layer 0: native MMVQ launch: operation failed due to a
previous error during capture" then "kv_stream: reset" and the request 503s; 4/4 boots reproduce
(two ab_engine A arms, one stash-binary boot, one retry; config env or process env both trigger).
WITHOUT the flag the same binary/config boots and serves cleanly (all 7 window widths capture, chat
OK). Attribution done properly: git-stash rebuilt the pre-M1 binary and it fails identically WITH
WARP_DPP and passes WITHOUT it - the f16 diff is exonerated; the trigger is WARP_DPP itself.
Yesterday's evidence: the ab_engine arm-B boots (WARP_DPP + chat) passed the token gate ~21:00, and
the full-tier boots never exercise the capture path at all (no window lines in the ft-dpp logs), so
the adoption's server-level capture coverage was thinner than it looked. No system change found
(6-day uptime, no driver/kernel update since 11-25, no amdgpu faults in the journal tonight).
Until this is understood, the daily config should NOT run STRATA_WARP_DPP=1 (drop it), and the
f16 tier sweep below runs both arms WARP_DPP-free so the candidate is measured clean.

M4 GATE 2 RETRACTED (11-30, ~02:30): the ~01:10-01:47 full-tier sweep (strata_tier_ab.sh, 4 boots,
/tmp/f16-ab2.json, logs ~/engines/logs/2026-11-30-ft-f16-<boot>-<A|B>.log) suffers the same defect as
gate 1 - arm B ran the pre-M1 binary with a dead STRATA_GR_F16 flag. The measured deltas (TG 16k +1.9%,
mean +0.46%; PP flat) are an A/A noise sample between identical binaries, NOT an f16 effect; the
"plan's +2% PP is not supported" claim drawn from it is withdrawn with it. Any future f16 claims need
a fresh sweep against a binary whose nm/strings show the f16 kernels. Lesson recorded: after ANY
git-stash used for attribution, verify the working tree and rebuild BEFORE the next measurement
(check: grep STRATA_GR_F16 in the tree + strings on the binary).

S34 MMVF DTYPE SCREEN (11-30, ~07:45): the f16 lever does NOT transfer to the kernel the daily path
actually runs - f16-at-load is PARKED. The discovery chain: the daily config is --native mode, which
hard-sets gr_native_mmvf (generate.cpp:5133), so the hc projections inside gr_read run
bf16_gemv_fp32_mmvf (native_bf16.cu), not the plain gr kernels S32 measured; enabling STRATA_GR_F16
there refuses loudly (the M2 refusal matrix working as designed - bf16_gemv_fp32_mmvf reads the
tensors as bf16 words, f16 bits would be garbage). The S34 screen (build/mmvf_dtype_microbench,
engine/src/kernels/cuda/mmvf_dtype_microbench.cu, copies of the production kernel structure, real
gr_read shapes, weight sets cycled cold past the 4 MB L2, med-of-3, V620 while the daily server ran):
  down 10240->320  single  11.68 -> 11.58 us  (1.01x)  bf16 arm at 561 GB/s effective
  down 10240->320  multi7  54.79 -> 49.83 us  (1.10x)  ~120-132 GB/s (guarded NT=8 loop)
  up   320->10240  single  24.56 -> 24.55 us  (1.00x)  267 GB/s - latency-bound, not conversion-bound
  up   320->10240  multi7  70.72 -> 71.32 us  (0.99x)
  inj  10240->4    single   5.84 ->  5.90 us  (0.99x)  82 KB, L2-resident, launch-latency-bound
  inj  10240->4    multi7  29.31 -> 22.07 us  (1.33x)  small absolute win, tiny shape
Arm-vs-arm rel-L1 3e-08 class (max 2e-05), range check 0 inf / 144 subnormals - numerics were never
the obstacle. The obstacle: S32's 2.1x belonged to the plain gr kernel's conversion-bound loop
(~30 GB/s effective); the MMVF kernel already hides the bf16->f32 conversion behind in-flight loads
(561 GB/s on the shape that carries the bytes), so half2 + v_dot2 has nothing to unhide. Weighted
over the real window mix the ratio sits ~1.0-1.05 - below every adoption bar. Decision: f16-at-load
PARKED, not reverted: the committed machinery (f16 kernels, in-place conversion, prefill route,
refusal matrix) stays dormant and default-off, keeps the default path byte-identical, and the
refusal matrix keeps native mode safe. Daily config runs without STRATA_GR_F16 (removed 11-30).
Side finding feeding the next candidate: the up projection (320->10240, 160-thread blocks of
one-pair work, 10240 blocks) runs at 267 GB/s - latency-bound; the grouped small-grid GEMV idea
targets exactly this shape class, and router fusion sits next to it in the queue.

PRE3 VALIDATION TIER (11-30, ~09:20-09:58): the last 3 commits (f16 code 0ce360bd5, docs
95eaeccbd, S34 f54e68f88) are serving-neutral, as designed. strata_tier_ab.sh 4 counterbalanced
boots, arm A = binary at b1edf6674 (pre-f16-code, built in a worktree, 0 GR_F16 strings), arm B =
HEAD binary; both arms daily env (no WARP_DPP, no GR_F16), parking off, logs
~/engines/logs/2026-11-30-ft-pre3-<boot>-<A|B>.log. PP med-of-4 ref->HEAD: 16k +0.00%, 32k -0.01%,
64k +0.07%, 128k -0.36%. TG: 16k -1.50%, 32k -2.10%, 64k +0.15%, 128k +0.83% - all inside
tonight's wide decode spread (32k passes 94.8-106.7 tok/s; the DPP-era wash band is +/-3-4%), and
nothing in the diff executes when the flag is off. Token gate: ab_engine 2 rounds, the two binaries
side by side - 8/8 (round,req,prompt) rows identical completion_tokens and text prefixes. Verdict:
no regression; the B arm's numbers are the new daily-config baseline after the WARP_DPP withdrawal:
PP 1054.2 / 1046.3 / 1047.2 / 1029.5 tok/s, TG 98.6 / 100.4 / 101.8 / 97.5 tok/s (med-of-4,
16k/32k/64k/128k) - the reference for the next candidate's sweep.

REBASE THREE-ARM TIER (11-30, ~16:26-17:19): rebase of the 44-commit local branch onto
origin/main (589 upstream commits, engine 0.1.66 -> 0.1.70), then run_3arm_cycle.sh
(soak + 3 counted sweeps per arm, one boot per arm, tiers 16k/32k/64k/128k, daily env,
parking off). Arm A = old base + patches (binary preserved at
~/engines/backup/strata-2026-11-30-armA-oldbase+patches, 0.1.66), arm B = new main
(0.1.70, 0 GR_F16 strings), arm C = new base + patches (build-hip, 0.1.70).
PP med-of-3 (A/B/C): 16k 1015.6/1026.8/1025.6, 32k 1015.3/1026.5/1028.2,
64k 1022.2/1036.0/1037.1, 128k 1011.6/1027.4/1029.0. TG: 16k 101.3/100.9/102.4,
32k 103.8/98.8/100.2, 64k 100.9/96.6/99.5, 128k 95.8/96.8/97.1.
Reads: PP - the upstream rebase brings ~+1.0-1.7% (B=C>A at every tier); the patches
stay PP-neutral on the new base (A->C -0.11%..+0.16%). TG - all inside the wash band;
no per-arm claim beyond "no regression". Design caveat: single boot per arm in fixed
order b,a,c - weak for TG, adequate for the PP effect.
TOKEN GATE A vs C: 4/8 rows DIVERGE deterministically (chat2 208->205 tokens, long
148->139, text diverges mid-reply; chat0/chat1 identical) - EXPECTED: the gate compares
engine 0.1.66 vs 0.1.70, and upstream engine releases change tokens. Earlier same-version
gates (pre3) passed 8/8. Not a regression signal; 0.1.70's quality to be judged in use.
Process notes: (1) rebase was clean, 44/44 commits, no conflicts; (2) the first "arm B"
build was garbage twice - once gfx1100 (upstream CMake default; -DCMAKE_HIP_ARCHITECTURES
=gfx1030 must be passed explicitly), once byte-identical to arm C (cmake -S engine
resolved the main tree, not the worktree; ALWAYS give cmake an absolute source path and
md5sum the binaries before an A/B run); (3) the rebased terminal/ needs the release
checkout's venv (import regex at server start) - ab_engine must run under
/home/drewster/git/Strata/.venv/bin/python. Daily server restored on C (build-hip, 0.1.70
+ patches) with GR_F16 and WARP_DPP out of the env.

## Qwen4-35B-A3B bring-up + full tier (2026-12-06)

Build: q4_lite geometry compiled for HIP/gfx1030 from the patched tree (0.1.75.2+patches)
with `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1030
-DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_TESTS=OFF`
-> /tmp/build-q4lite/strata. Zero compile errors; engine reports 0.1.75.2.
Model per docs/QWEN4_35B.md: unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M (35.2 GB, sizes match
HF metadata), qwen4_split_gguf.py -> trunk40 view (1021 tensors, 320 splits, MTP block
left out), iq_pack.py --compat-bf16 -> pack-trunk40 (901 tensors, 252 native, arena
0.75 GiB), uniform expert profile 40x256 (10240 pairs).
Run config /tmp/q4.json: --pack pack-trunk40 --native/--native-dense-gguf trunk40.gguf
--ple-gguf shard-2 --expert-profile expert-profile.bin --expert-cache auto --prefill 4096
--max-context 139264 --kv int8 --spec 2 --vram-reserve-mib 512 --conversation-cache-mib 0.
Server: ready at 139264 context on 127.0.0.1:8080; 25.5/30 GiB VRAM used; chat probe
correct ("Paris"); thinking on by default (15/16 completion tokens were reasoning).

Full tier, med-of-3 counted sweeps (n=3, single boot, thinking on, lookup drafting
spec 2 — no MTP sidecar for Qwen4 yet per the doc), 135168 ctx, 1024 predict:

| tier | PP tok/s | TG tok/s |
|------|---------:|---------:|
| 16k  | 1689.7 | 89.7 |
| 32k  | 1670.3 | 89.3 |
| 64k  | 1673.2 | 87.2 |
| 128k | 1659.2 | 83.9 |

Context only (NOT an A/B — different model, drafting differs, thinking on):
against the daily Qwen3.8 IQ3_S tier record (med-of-3, PP 1033-1044, TG 102.5/101.1/98.8/97.8),
Qwen4 UD-Q4_K_M is ~+60% PP at every tier and ~-12% TG. Do not treat as a swap
recommendation without like-for-like runs.

### Qwen4 + MTP drafter re-tier (2026-12-06, later)

The first tier ran WITHOUT a drafter: the runtime cannot read the published sidecar
(fc_* vs nextn.hc_* layout), so --spec 2 was lookup-only. tools/mtp_qwen4_rt.py converts
the sidecar (2.01 GB -> mtp/rt: dense.bin 1.15 GB + experts.bin 856 MB Q8_0); running
with --mtp mtp/rt --spec 4 loads a 2.2 GB drafter (VRAM 25.5 -> 27.7 GiB).

Full tier, med-of-3 counted sweeps, same protocol as above, 135168 ctx, 1024 predict:

| tier | PP tok/s | TG tok/s | TG vs no-MTP |
|------|---------:|---------:|-------------:|
| 16k  | 1672.1 | 114.5 | +27.6% |
| 32k  | 1661.0 | 113.9 | +27.5% |
| 64k  | 1669.1 | 110.4 | +26.6% |
| 128k | 1656.0 | 104.0 | +24.0% |

Against the daily Qwen3.8 IQ3_S tier record (102.5/99.8/96.5/95.3 TG), Qwen4+MTP now
decodes FASTER at every tier (+9 to +14%) while keeping ~+60% PP. The "daily is faster
TG" verdict from the no-drafter run does not hold once the drafter is installed.
Drafts counters still report None/None (acceptance not surfaced by the harness).

## POWER-Strata patch set: build + full tier (2026-12-12)

Source: ~/power-strata-vs-upstream.patch (698 KB, POWER8 ppc64le host's full local tree:
ppc64le CPU experts, huge pages/NUMA, plus a stack of gfx1030 HIP kernels — RDNA2 QSA
prompt attention (default on gfx103x), register __shfl_*_sync, i8 dense GEMMs (opt-in),
GDN tile/hc_dot2 variants (opt-in), STRATA_RDNA_Q80 (opt-in), Q4_OPT for q4_lite).
Applied to upstream e654c3151 (v0.2.28 line, engine 0.1.75.0) in worktree
/tmp/v620-power, `git apply` clean (79 files), built HIP/gfx1030 with the usual flags
-> /tmp/build-power/strata (zero errors). NO local v620 commits included.
Tier config /tmp/power-bench.json = daily config with exe swapped; daily env (no
opt-in flags — this is the patch's default path), single boot, warmup + med-of-3:

| tier | PP tok/s | TG tok/s | vs daily C (med-of-3) PP / TG |
|------|---------:|---------:|------------------------------|
| 16k  | 1204.3 | 104.2 | +16.6% / +1.7% |
| 32k  | 1250.7 | 104.3 | +20.8% / +4.5% |
| 64k  | 1265.7 | 101.9 | +21.3% / +5.6% |
| 128k | 1243.8 |  99.0 | +20.0% / +3.9% |

PP win is far outside the wash band at every tier. TG is at/above the top of the band
(n=1 boot, spec-decode inflated, drafts unreadable by the harness). Likely PP carrier:
the default-on RDNA2 QSA prompt attention + register shuffles; the opt-in int8/GDN/hc
kernels were NOT enabled — headroom left. No verify timeouts during the run.
Candidate next steps: counterbalanced power-vs-daily sweep (4 boots) to confirm TG;
screen the opt-in flags (STRATA_DENSE_I8=1/2, STRATA_GDN_TILE, STRATA_RDNA_Q80) on
this base; then decide adoption path (patch set vs our 43 local commits).

### Env-stack A/B on the power base (2026-12-12)

Discovery: the power-base tier above already ran with 3 of our 4 adopted env flags
live — STRATA_NO_MMVQ_ROWS2, STRATA_TSUM, STRATA_NO_PCIE_STAGING all exist in the
e654c3151+patch source and were read from /tmp/power-bench.json's env; only
STRATA_HC_MIX_H16 is absent there (silently ignored). So the +20% PP result was
their kernels composed WITH our env stack, not instead of it.
A arm (env stack stripped -> /tmp/power-bench-noenv.json), same boot count and
protocol (single boot, warmup + med-of-3):

| tier | PP off | TG off | PP on | TG on | TG delta (on vs off) |
|------|-------:|-------:|------:|------:|---------------------:|
| 16k  | 1204.6 | 100.7 | 1204.3 | 104.2 | +3.4% |
| 32k  | 1240.1 |  99.1 | 1250.7 | 104.3 | +5.2% |
| 64k  | 1267.1 |  98.2 | 1265.7 | 101.9 | +3.8% |
| 128k | 1246.9 |  97.2 | 1243.8 |  99.0 | +1.9% |

PP: a dead heat — our env stack adds nothing to their prefill (their prompt-path
rewrite supersedes; HC_MIX_H16 absent anyway). TG: the stack still pays, +1.9 to
+5.2%, positive at all four tiers, outside the wash band at 32k/64k. n=1 boot per
arm (med-of-3 sweeps), so counterbalanced confirmation is wanted before adoption,
but the all-tiers-positive sign is consistent.
Conclusion: the two change sets compose. Our three env flags keep paying on their
kernels; HC_MIX_H16 is the one true port candidate (their hc_dot2 path needs a
semantic merge); their ~30 opt-in flags (DENSE_I8, GDN_TILE, RDNA_Q80, ...) are
unscreened headroom.

### Daily-driver full tier re-run (2026-12-12/13)

Fresh tier against the live daily server (v620-gfx1030-tuned branch,
build-hip/strata 0.1.75.2+patches, daily config + env, single boot, warmup +
med-of-3), same protocol as all tier records:

| tier | PP tok/s | TG tok/s | vs 3-arm C record |
|------|---------:|---------:|-------------------|
| 16k  |  997.1 | 103.3 | PP -3.5%, TG +0.8% |
| 32k  | 1035.7 | 105.6 | PP +0.0%, TG +4.5% |
| 64k  | 1044.8 | 101.2 | PP +0.1%, TG +2.4% |
| 128k | 1034.3 |  98.6 | PP -0.2%, TG +0.8% |

PP matches the historical record (the 16k PP dip is the tier's known boot-noise
slot). TG reads slightly above the record at 32k/64k — within run-to-run spread,
not a claim. Confirms the daily branch is at its recorded performance: PP
~1000-1045, TG ~99-106.

### Combined build: power base + F-2 port (2026-12-13)

The combined candidate = power-base branch + our HC_MIX_H16 (F-2 hc skip-widen)
cherry-picked onto it (commit 5463d2347, one conflict in prefill.cpp resolved by
keeping their hc_dot2_upmix/hc_dot2_inject fast paths in front and applying the
F-2 set_f16_no_widen lever only on the fall-through plain bf16_proj; the
diagnostic STRATA_HC_UPMIX_CHECK block dropped). Build clean:
/tmp/build-power-combined/strata.

Full tier (single boot, warmup + med-of-3, daily env stack incl. HC_MIX_H16):

| tier | PP tok/s | TG tok/s | vs power+env | vs daily |
|------|---------:|---------:|--------------|----------|
| 16k  | 1203.4 | 103.3 | PP -0.1%, TG -0.9% | PP +20.7%, TG +0.0% |
| 32k  | 1247.3 | 100.1 | PP -0.3%, TG -4.0% | PP +20.4%, TG -5.2% |
| 64k  | 1266.1 | 102.3 | PP +0.0%, TG +0.4% | PP +21.2%, TG +1.1% |
| 128k | 1244.6 |  97.2 | PP -0.2%, TG -1.8% | PP +20.3%, TG -1.4% |

Verdict: HC_MIX_H16 is REDUNDANT on the power base — PP dead even with
power+env, TG in the wash band. Their hc_dot2 prompt paths supersede F-2.
The shipping combined candidate is therefore simply power base + our env
stack (NO_MMVQ_ROWS2, TSUM, NO_PCIE_STAGING; HC_MIX_H16 flag can stay unset).
Composition result: their patch owns PP (+20% vs daily, supersedes all our
PP work), our env stack owns TG (+2-5% on their kernels). Both needed.

### Daily driver switched to the combined build (2026-12-13)

The daily config /home/drewster/strata-v620-iq3_s-T9-v6.json now points exe at
/home/drewster/engines/power-combined/strata (md5 462b0babc6ab32231309c62d947be380;
copy of /tmp/build-power-combined/strata). Tree = upstream e654c3151 + power-strata
patch set + F-2 port (branch power-base, commit 5463d2347). Env stack unchanged
(NO_MMVQ_ROWS2/TSUM/NO_PCIE_STAGING active; HC_MIX_H16 set but measured redundant
on this base). Previous daily binary = build-hip/strata (0.1.75.2 + our 43 commits),
config backup at strata-v620-iq3_s-T9-v6.json.bak-pre-power.
Measured basis: single-boot tiers (PP +20.3-21.2% vs old daily, TG wash) — the
counterbalanced 4-boot confirmation is still pending and should be run before
closing the adoption.

**Attribution**: The power-strata patch set (~/power-strata-vs-upstream.patch, imported
as commit a54fb595e on branch power-base) was initially built by **TheLibrarian** from
the hix2 repo (https://github.com/BlivionIaG/hix2). Credit for the i8_dense/2,
i8_expert2/3, qsa_prompt_attn, rdna_mmvq, hc_dot2 and GDN tile kernels — and the
+20% PP measured on gfx1030 — belongs there; our part was porting/validating it
(apply, build, tier, env-stack A/B, adoption).

### Session wrap (2026-12-14)

State: daily driver = Swift-Qwen4-35B-A3B (IQ3_S) on 1M context, engine
/home/drewster/engines/qwen4/strata, config ~/strata-swift-q4-iq3s.json
(LAN 0.0.0.0:8080, conv-cache-mib 49664 now set). 541k-token needle test
passed (recall at 87% depth, ~1420 tok/s effective). Rollback configs kept:
strata-qwen4-ud-q4km.json (base Qwen4+MTP), strata-v620-iq3_s-T9-v6.json
(old Flash-Next, .bak-pre-power also present).

Findings recorded this session:
- Conv-cache does NOT exist in the q4lite engine: q4_main.cpp has zero wiring
  for it (generate.cpp serve path has 71 refs — Flash-Next only). Within a
  live session KV reuse is healthy (83% controlled, survives interlopers,
  101k-token prompt revived in 1 s); across restarts/gaps = full re-prefill.
  Port scoped but not attempted; watch upstream.
- GLM-5.3 / GLM-5.3-Flash unsupported (no glm5_next/glm_moe_dsa in upstream);
  Flash is architecturally close to what we run (GDN + hc + 288-expert MoE)
  but its 11 full-attn layers need MLA+DSA indexer kernels. Maya-XS (IQ1_S,
  73 GB) is the bookmark for when glm5_next lands.
- Slowdown incident root-caused: ComfyUI (port 8188, PID 703684) had held
  6.6 GB VRAM since Dec 7 -> smaller expert cache -> more RAM fetches. Also
  one verify-timeout (layer 38) killed an engine; not seen since.
- Attribution: TheLibrarian / hix2 credit lives inside the power-patch commit
  (history rewritten, tree byte-identical, pushed). README-gfx1030.md
  rewritten (297->152 lines) and pushed.
- pi clients: other-machine access fixed via host 0.0.0.0; summarizer stalling
  against the single-slot engine is pi-side (point it at a cloud model).

Open items for next session:
1. Counterbalanced 4-boot: combined build vs old Flash-Next daily (TG parity
   claim still single-boot; PP +20% is solid).
2. Screen the power patch's opt-in flags (DENSE_I8=1/2, GDN_TILE, RDNA_Q80,
   EXPERT_I8E/I8L...) — unscreened headroom on the now-daily base.
3. Conv-cache port to q4lite (restart/revival economics) or watch upstream.
4. Swift vs base Qwen4 quality/behavior in real use; borrowed MTP drafter
   acceptance watch.


### Session wrap (2026-12-27): v0.2.44 TG regression root-caused

v0.2.44 (main `464a7bde8`, engine 0.1.96) measured ~5% lower TG than the 0.2.37 daily on
the Q8XL tier bench (full tier in strata-migration.md §12). Root cause found the same day:
commit `d9725c33f` dropped `STRATA_PCIE_SIDE=1` from the gfx103 defaults; restoring it
brings the full tier back (TG 119.9/121.5/120.5/115.9 vs A 122.0/121.8/120.4/116.5; 16k
no-MTP smoke 94.2 -> 99.7, and A with `PCIE_SIDE=0` drops to 94.5). No decode kernel
changed — it is purely the default switch.

Committed and pushed in `~/git/strata-pcie-fix`, branch `fix/gfx103-pcie-side-default`
(`3c4e01861`, one line in engine/include/strata/core/gfx103_extra.hpp,
VERIFY_ASYNC_LAUNCH/PAL_SDMA stay opt-in). Built with §12 flags; startup log shows 22
switches incl PCIE_SIDE with no env var; 16k no-MTP smoke 100.1 TG / 19.91 ms/decode-step.
PR **Niko1221/Strata#12051** opened.

Also done: `STRATA_PCIE_SIDE=1` added to `strata-q8xl-0244-envstack.json` (`40e426070`);
`~/git/strata-bisect` worktree reset and removed; `/tmp/bins` and raw JSONs kept.
Later decision: daily **switched to v0.2.44 (engine 0.1.96) + env stack + runtime
`STRATA_PCIE_SIDE=1`** via `strata-daily-q8xl.json` (exe `build-q4lite-0244/strata`), restarted
on 8080 with the `OK` smoke passing; PR #12051 remains open upstream but does not block daily.
Details: strata-migration.md §13.
