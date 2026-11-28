# bench/scripts - the campaign's redo scripts

Rescued from /tmp (ephemeral) on 2026-11-29. The notes reference them by their /tmp
names; the names are unchanged here. Paths inside the scripts still point at /tmp
scratch files - fix those when re-running.

Tier / A/B harness (counterbalanced full-tier runs, parking off, med-of-2 counted):
- pcs-tier.sh - the TSUM+ROWS2+PCS ladder arms A/B (migration doc 6.42)
- pcs_parity.py - the bit-exact parity check for the PCS adoption
- ep-tier.sh, vp-run.sh, vp-req-A.py, vp-req-B.py - the expert-profile verify passes (6.43)
- tsum-tier.sh - the TSUM full-tier A/B (tg-speedup-plan, stage-1 TSUM section)
- parkoff-run.sh, parkoff-tier.sh - the parking-off protocol arms (6.40-6.41)
- ladder-tier.sh, run_3arm_cycle.sh, headmix-tier.sh - earlier sweeps
- collect_tiers.py - tier result collection

Decode-timing gate (tg-speedup-plan, "Stage-2 gate re-run", 11-29):
- dt-run.sh - daily config + STRATA_DECODE_TIMING=1, 32k prompt, 384-token decode
- dt-run2.sh - the same + STRATA_VERIFY_PROFILE=1 (the GPU-stage attribution)

Stage-2 screen (tg-speedup-plan, "Stage-2 phase 1 ... screen", 11-29):
- q8screen.sh - the STRATA_Q8_ROWS / STRATA_Q8_NW arm sweep of q8_gemv_bench
- q8join.py - joins arm logs into a per-shape per-column comparison table
