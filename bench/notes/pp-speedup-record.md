# PP speed-up record (gfx1030 / V620)

Recorded 2026-11-23 on branch `v620-gfx1030-tuned` (generation 6: 0.2.20-dev + F-2 + GDN env).
The prompt-processing campaign is mature - records set, the working stack adopted, the rest measured
and closed - so this is the consolidated state-of-PP document, not an open plan like
`tg-speedup-plan.md` (its decode-side companion). Full details of every item live in the migration
doc's sections 4-6 and 10; this file is the map.

## Hardware constraints

**RDNA2 has no matrix cores.** Every WMMA kernel in the tree (Aurora experts, the GDN chunked scan,
the upmix WMMA path) is `__gfx11xx__`/`__gfx12xx__` guarded - gfx1030 has one accelerant, the byte
dot `v_dot4_i32_i8` (dp4a), plus packed-FP16 VOP3P ALU ops. INT8 compute runs at quarter rate (= FP32),
so packed FP16 is the only 2x path. Upstream already absorbed the dp4a lesson (`i8_expert.cuh:27`:
three-operand `v_dot4_i32_i8` with src2 = 0 on gfx1030-1032) - the idea from our llamacpp-mmq patches
survives, the patches do not (stranded pre-0.2.16).

## Where the PP time goes (phase shares, 11-19, STRATA_PREFILL_TIMING=1)

Stable across 16k/32k/64k/128k, shares of the GPU timeline:

| Phase family | Share | Note |
|---|---|---|
| Expert GEMM (i8_expert tiles) | 26-28% | biggest single phase; a 10% kernel win = only ~2.5-3% overall PP |
| GDN family (recurrence + out proj + conv/gates) | 28-29% | as large as the experts; gfx1030 runs the non-WMMA scalar path - now the most interesting research target |
| QSA attention family (attn + proj + select) | ~26% | pure SIMT |
| HC family (write/read/up/mix/inject) | ~12% | F-2 lives here |
| Everything else | <= ~4% each | router+shared, combine, host grouping, dequant, ple, embed |
| Host staging | +2-3% on top | 4,102 ms on 133,410 ms wall at 128k |

## The five loops that matter

1. **MoE expert tile GEMM** (`engine/src/kernels/cuda/i8_expert.cuh`): 64 rows x 16 tokens per block,
   K in 128-value stages, one shared-memory decode per tile, 8 dp4a + integer scale algebra per 32
   values, exact integer arithmetic. Tuned on a 6700 XT, not a 72-CU V620 - the main retune target.
2. **Dense projection GEMMs** (`engine/src/prefill/gemm.cu` -> rocBLAS): FP16-in/FP32-accumulate
   (default-on gfx103x). This is F-2's loop. Mostly harvested; opt-in own SGEMM
   (`STRATA_RDNA2_SGEMM=1`, not bit-identical, never tested here) remains.
3. **Expert GEMV + PLE, decode** (`native_mmvq.cu`, `ple.cu`): bandwidth-bound; cache hit rate,
   PCIe and PLE batching decide it - see the TG plan doc.
4. **GDN recurrence** (`native_gdn.cu`): gfx1030 runs the direct scalar form (chunked WMMA scan is
   gfx11+). Latency-shaped, fixed per-layer cost; the quad path env halved it (adopted, gen 6).
5. **Attention + HC GEMVs** (`qsa*.cu`, `gr.cu`, `kv_q8.cu`): pure SIMT; warp-per-row lesson
   documented in gr.cu's header (first version cost 262 ms/token).

## Adopted (what the gen-6 stack is made of)

┌────────────────────────────────┬──────────┬────────────────────────────────────────────────────────┬──────────────────────┐
│ What                           │ When     │ Result                                                 │ Status               │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ ROCm tuning table (upstream PR │ 10-14    │ Reading +1.2-2.7% every tier, writing unchanged        │ in gen-6 stack       │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ SIMT1 scorer (upstream PR #115 │ 10-14    │ 64k +2.7%, 128k +8.6% reading speed                    │ in gen-6 stack       │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ DPP wave-reduce (a small kerne │ 10-14    │ Reading +0.3-1.0%, bit-identical; now upstream         │ in gen-6 stack       │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ Batched expert reading (PLE)   │ 10-19    │ Reading +11.6-14.0% every tier                         │ in gen-6 stack       │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ 5-token drafting + window      │ 10-15    │ Writing +6.2-8.5%, reading flat                        │ in gen-6 stack       │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ F-2 (skip-widen, STRATA_HC_MIX │ 10-24    │ -3.2% GPU timeline at 33k, bit-identical; +1.0-2.2% on │ in gen-6 stack       │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ CPU offload + persistent hc    │ 11-03    │ TTFT -12% short prompts; writing +2.3-4.8%             │ in gen-6 stack       │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ STRATA_HIP_PROMPT_F16 (FP16 pr │ 0.2.16   │ Default-on for gfx103x (11-14% faster upstream)        │ default in gen-6     │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ GDN quad path (STRATA_GDN_HEAD │ 11-19/23 │ +4.1-5.2% PP every tier on 0.2.20; bit-exact           │ in gen-6 stack       │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ Patched expert kernels (MMQ/VO │ 11-04    │ Reading +0.9-1.4% every tier on pre-0.2.16 bases       │ retired 11-23 (no up │
├────────────────────────────────┼──────────┼────────────────────────────────────────────────────────┼──────────────────────┤
│ Strata base bumps (0.2.10/0.2. │ 11-05..2 │ +0.4% then +3.2-3.3%; 0.2.20 parity with F-2/GDN re-te │ gen 6 = 0.2.20-dev   │
└────────────────────────────────┴──────────┴────────────────────────────────────────────────────────┴──────────────────────┘
## Rejected (do not re-test without new evidence)

┌──────────────────────────────────┬────────────────────────────────────────────────────────┐
│ What (PP-side)                   │ Why, in one line                                       │
├──────────────────────────────────┼────────────────────────────────────────────────────────┤
│ SIMT2 scorer                     │ loses reading speed on every tier, -9.9% at 128k       │
├──────────────────────────────────┼────────────────────────────────────────────────────────┤
│ rocBLAS self-tune on this card   │ 56/112 shapes pick differently but tier deltas +/-0.2% │
├──────────────────────────────────┼────────────────────────────────────────────────────────┤
│ DOT2 attention score path        │ 1.9x faster micro-bench, 1.48x SLOWER in-engine (fixed │
├──────────────────────────────────┼────────────────────────────────────────────────────────┤
│ reduce12 warp_sum port           │ 1.71x slower on this chip                              │
├──────────────────────────────────┼────────────────────────────────────────────────────────┤
│ fused_gr/gr kernel extension     │ only 2 of 19 call sites convert bit-identically        │
├──────────────────────────────────┼────────────────────────────────────────────────────────┤
│ gr_upmix GEMM port               │ the real waste was the widen step, not the GEMM - beca │
├──────────────────────────────────┼────────────────────────────────────────────────────────┤
│ k-quant experts (Q4_K_XL/Q5/Q6/Q │ no GPU kernels exist for k-quant experts; engine hard- │
├──────────────────────────────────┼────────────────────────────────────────────────────────┤
│ INT8 compute conversions         │ INT8 runs at quarter rate = same as FP32; packed FP16  │
├──────────────────────────────────┼────────────────────────────────────────────────────────┤
│ GDN out-norm decouple (F-3)      │ kernel timings moved, end-to-end tok/s did not; hash c │
└──────────────────────────────────┴────────────────────────────────────────────────────────┘
Full one-line verdicts (including the TG-side and serving-side rejections): migration doc section 4.2.

## Open PP threads

- **I8 expert tile retune for the V620** (72 CU, 32 GB) - the tile shape and VGPR budget were tuned
  on a 6700 XT; upstream measured 1.10-1.35x over MMQ on a 6700 XT, our card was never the target.
- **GDN family on gfx1030** - now the largest non-expert phase; the quad path is harvested, the
  out-norm decouple is rejected, but the scalar recurrence itself is un-researched territory.
- **STRATA_RDNA2_SGEMM=1** - opt-in own dense SGEMM, author-side +56% on an RX 6800, not
  bit-identical, never measured on this box.
- **Hugepages/memlock** - listed in the TG plan (idea 7) but it helps PP's expert reads too.

## Records

Current generation-6 tier medians (PP/TG): 1061.6/103.6, 1054.8/99.6, 1048.4/94.7, 1037.8/93.7 -
first configuration over 1000 PP at every tier. Full history: migration doc section 5.

## External deep dive (2026-11-29): ~/git/llama-cpp-rdna-boosts + ~/git/yue2-rocm-v620, PP side

The full TG-side review is in tg-speedup-plan.md ("External review"). This section maps the same
two repos onto the PP loops above, newest evidence first. The llama.cpp set (fork 919794500, tip
r367, 18 blocks) has RDNA2 items validated on a contributor's V620 (r334, PR #338) - with the
standing caveat that they are NOT on the released tree (TODO #361 waits on re-validation; the
known failure mode of the FA cap removal is `GGML_ASSERT(max_blocks_per_sm > 0)`, a hard abort,
not a rate loss). YuE2's kernels are not reusable but carry measured gfx1030 facts.

**1. GDN family (28-29% of PP - the largest non-expert phase).**
llama.cpp block 03 ships a fused chunked GDN prefill kernel ONLY for RDNA4 (WMMA) and gfx11
(first-gen WMMA): `gated_delta_net_chunked_bf16.cu` / `..._gfx11.cu`, ports of libr4d's
`r4d_gdn_kkt_solve_k128_c64` + `r4d_gdn_chunk_scan_k128_v128_c64` (k = head dim 128, c = 64-cell
chunk). Even llama.cpp's RDNA2 path runs the sequential kernel (block 10's RDNA2 chunked gate
falls back - no WMMA on gfx1030). So there is no ready RDNA2 chunk kernel anywhere; but the
chunk-scan ALGORITHM is arch-neutral and the sources are Apache-2.0 (radiance, pinned at
`third_party/radiance/`, license travels with a port). A RDNA2 port would use scalar v_fma or
packed fp16 (v_pk_fma_f32) instead of WMMA fragments: O(L) sequential recurrence -> O(L/64)
chunk scans with a small matmul form. This is the biggest identified PP research item.
Caveats carried by block 03: the BF16 chunked path was once a prefill-logit regression
(their issue #113) - gate a port on a logit comparison; exactly one chunked kernel per device
class; their measured win over upstream's MMA alternative was +3.2% (gfx1151, qwen35 4B).

**2. Expert GEMM (26-28%).**
- Block 08's fused MoE gate+up+GLU MMQ prefill (`has_gate`, r138): one kernel computes gate+up
  and applies the GLU multiply - halves the activation reads and drops the separate GLU pass.
  Check whether Strata's i8_expert tiles run gate and up as separate passes over the same
  activations; if so, fusing them is bit-safe only if the GLU multiply stays out of the
  integer chain (gate it like every fusion).
- Block 10's rows-abreast K walk is decode-side (n=1..8, 1.26-1.32x on a V620); the PP expert
  GEMM runs many more rows per expert, so the V620 tile retune stays the lever here - but the
  K-block-read-once principle is the same shape of fix.
- Block 06: MMB (dequantize-to-WMMA prefill GEMM) is designed OFF on RDNA2 (no WMMA) - not a
  port candidate. Its sibling `mmf32` (plain SIMT tiled F32 GEMM, m <= 256, BN=256 below m=64,
  fixed reduction tree, no atomics) measured +4.2% pp512/pp2048 on gfx1201 but went opt-in on
  RDNA3 after -1.3..-2.2% at pp2048 on gfx1100 - the tile needs per-arch shaping. Lesson for
  `STRATA_RDNA2_SGEMM=1` (author-side +56% on an RX 6800, never measured here): measure before
  believing, expect the tile to need RDNA2-specific shaping, and note their fixed-reduction-tree
  construction is how they made a custom GEMM deterministic.

**3. QSA attention (~26%).**
- Block 05 r334: the r76-era RDNA2 tile caps were PURE LOSS - gfx1030 took 8-column prefill
  tiles where every arch takes 32/64 (contributor, gfx1030: D=128 f16 prefill 1.88x, D=512
  2.15x, D=576 1.33x, D=128 decode 1.21x, FLASH_ATTN_EXT 7405/7405 after). The lesson
  generalizes: compute occupancy from the kernel's VGPRs/LDS against a WGP instead of
  conservative caps. Check Strata's scorer/attention tile selections for the same pattern.
- Block 05 r208: RDNA2 prefill `q_global` threshold 16 -> 64 + the D=256 ncols2 cap lift.
- yue2 (same V620): GQA-paired split-KV flash decode, both Q heads of a KV head in one block,
  429 GB/s = 84% of peak; split BN=512 sized for the 128 MB Infinity Cache. Decode-side, but it
  is the existence proof for the pairing idea.
- Cross-check against the rejected table: DOT2 scoring was 1.9x faster as a micro-bench and
  1.48x SLOWER in-engine - micro-bench wins in this family have not transferred before.

**4. HC family (~12%).**
yue2 measured emulated bf16 GEMV at 29.9 GB/s vs fp16 262 GB/s on gfx1030 (~9x). Strata's dense
projections are FP16-in/FP32-acc (STRATA_HIP_PROMPT_F16 default-on) so rocBLAS is safe; but the
HC read kernels (gr.cu reads w_down/w_up/w_inject as uint16_t) need a dtype check - if the pack
stores bf16 there and the kernel does emulated bf16 math rather than an explicit convert,
converting the dense weights to f16 at load is a lever. Unconfirmed static reading - check
gr.cu's math before planning anything.

**5. Transport/staging (host +2-3%).**
llama.cpp r369's H2D staging pipeline vs gather (+8.1% at 40% residency coverage on a 2-card
tensor split, crossover ~70%) is built on llama.cpp's host-expert-pool architecture; Strata runs
its own expert cache and pcie-frac 0.00 by adopted decision. Not portable. The only transferable
principle: if PCIe staging is ever revisited, pick stage-vs-gather by a measured per-device
crossover (theirs: exposure bytes per token vs a calibrated 38 us/token), not by a residency
percentage.

**6. Everywhere.** The grid-stall pad (r226): a fixed ~10 us stall when a grid dimension is a
multiple of 256, hidden above ~2048 blocks; pad by one block when the shape hits the multiple.
Bitwise-safe launch-shape change; PP grids are mostly large but mid-size launches may hit it.

Licensing note: the libr4d-derived chunk-GDN sources are Apache-2.0 (radiance 04247d1125, NOTICE
must travel with a port); the rest of the patch set is MIT.

PP queue after this dive: (1) GDN chunk-scan port research (novel, largest phase), (2) expert
gate+up+GLU fusion check + the V620 tile retune, (3) attention/occupancy cap review,
(4) gr.cu dtype check, (5) grid-stall screen. The prior open threads (i8 expert tile retune,
scalar GDN recurrence research, STRATA_RDNA2_SGEMM measurement, hugepages/memlock) all stand.
## External deep dive 2 (2026-11-29): flash-attention-rdna2, v620, rdna2-vllm-rocm7, 1-bit-turbo

PP-side nuggets from the second review round; the TG-side notes are in tg-speedup-plan.md.

**flash-attention-rdna2** (exact HIP FlashAttention for gfx1030 on v_dot2_f32_f16, measured on
an RX 6800 XT):
- Prefill forward per-stage profile (causal S=8192, 32.08 ms): K/V loads 15.7%, GEMM1 35.7%,
  softmax 4.4%, P->LDS 7.7%, GEMM2 36.4%. The two GEMMs are 72% of the time and run on v_dot2
  (no matrix cores on RDNA2); raw v_dot2 issue ceiling ~36.9 TFLOP/s at 2.0 GHz, their kernel
  reaches 19.8 (55%), pure-MAC mix 28.7. A QSA attention family at 26% of PP that spends its
  GEMM time near 55% of the issue ceiling has measured headroom - but note our rejected-table
  lesson: micro-bench wins in this family did not transfer in-engine (DOT2).
- The techniques that paid on this arch: ISA-level work via rga.exe (DPP reductions instead of
  __shfl_xor -> ds_bpermute_b32; half2-packing before LDS writes); warp-specialized loader and
  compute waves overlapping (no cp.async on gfx1030, loaders stage through registers). The
  techniques that did NOT pay: small occupancy tiles (-35%), GQA reuse inside a block (0%),
  K/V register prefetch (0% - Infinity Cache bandwidth-bound at 1.7 TB/s, matching our own
  stage-2 conclusion on the activation stream).
- Not applicable to us: cp.async/TMA/TMEM/wgmma/FP8 tensor paths.

**rdna2-vllm-rocm7:** RDNA2's 64 KB LDS cap aborts triton prefill attention at BLOCK_M=128
(80 KB required) - anything we size against LDS must stay under 64 KB per workgroup on
gfx1030. The repo is otherwise a build recipe; the opengfx1030/vllm-rdna fork it builds carries
rdna_hybrid_w4a16 and skinny-GEMV decode kernels we have not reviewed.

**v620 (~/git/v620):** CI build infra only. Pointer: Hipfire (Kaden-Schutt/hipfire beta) claims
custom tuned RDNA2 kernels - unreviewed reference.

**llama.cpp-1-bit-turbo:** RotorQuant KV (3/4-bit rotated quant, ICLR 2026) is a quality-
changing KV-compression lever below our int8 KV (parked pending sign-off; their in-tree
flash-attention-over-quantized-KV is the existence proof). EAGLE3/PHANTOM-X speculation and
1-bit models: not applicable.

PP queue additions: the ISA-level screening method (rga.exe instruction counts + a variant
stand with gates, reject-if-not-faster) is the review's biggest process export; fold it into
the attention and GEMM loops' research. The DPP-reduction and polynomial-exp items are recorded
in the TG plan; both touch PP kernels too (attention softmax, dense projections' reductions).
