# Strata on Radeon V620 (gfx1030) - tuned branch

One V620 (gfx1030, 32 GB) on a Threadripper PRO box, tuned for the
Qwen3.8-Flash-Next IQ3_S model. The goal is the fastest reading speed
(prompt processing) the card can give without giving up writing speed
(token generation) or stability.

Everything measured is recorded in `bench/notes/` (`tg-speedup-plan.md` is the
main log; `strata-migration.md` is the master record). This README is the
short version of where things stand.

## Current state (2026-12-22) — Qwen4-35B-A3B UD-Q8_K_XL

**The daily driver is upstream `v0.2.44` (engine 0.1.96) + the env stack +
`STRATA_PCIE_SIDE=1`**, serving Qwen4-35B-A3B UD-Q8_K_XL (near-lossless 8-bit, 1M context,
int8 KV, MTP spec 4). The tier table below was recorded on `v0.2.37` (engine 0.1.89) + env;
0.2.44 + `PCIE_SIDE` matches it within noise.
`bench_strata_tiers.py` med-of-4:

| tier | PP tok/s | TG tok/s |
|---|---:|---:|
| 16k | 1754 | **122.8** |
| 32k | 1778 | **123.1** |
| 64k | 1762 | **121.8** |
| 128k | 1719 | **116.5** |

That is **+22-23% TG and +23% PP** over the 0.1.75.2 daily below, in a ~8.5 bpw
quant. The 0.2.37 Qwen4 overhaul supersedes the power-base patch set: the old
combined build (patch set + env stack) measured PP ~1200-1270 / TG ~97-104 on
UD-Q4_K_XL; plain 0.2.37 already does PP ~1490 / TG ~115-120 on the *heavier*
Q8_XL, and the env stack composes on top (PP +19%, TG +2-5%). Build and record:
`README` section "2026-12-22" below; configs `strata-daily-q8xl.json` +
`run-daily-q8xl.sh`, exe `~/git/strata-0.2.37/build-q4lite/strata`.
v0.2.44 pull check (12-27): main `464a7bde8` (engine 0.1.96) + env stack matched PP
(1740/1762/1750/1711) but measured ~5% lower TG at every tier (115.8/115.8/114.0/109.8).
Root cause found (12-27): `d9725c33f` dropped `STRATA_PCIE_SIDE=1` from the gfx103
defaults; restoring it brings the full tier back to TG 119.9/121.5/120.5/115.9 (med-of-4;
0.2.37 daily is 122.0/121.8/120.4/116.5). Fix committed and pushed
(`fix/gfx103-pcie-side-default`), PR #12051 open on Niko1221/Strata; workaround config
`strata-q8xl-0244-envstack.json` has `STRATA_PCIE_SIDE=1`. **Daily is now 0.2.44 + env +
`STRATA_PCIE_SIDE=1`** (`strata-daily-q8xl.json`, restored on 8080); PR remains open
upstream but no longer blocks daily. Record and next steps: `bench/notes/strata-migration.md` §13.

## Current state (2026-12-13)

**The daily driver is the combined build**: upstream `e654c3151` + the
power-strata patch set + our F-2 port. It serves Qwen3.8-Flash-Next IQ3_S
at ~1200-1270 PP and ~97-103 TG tok/s - about **+20% prompt processing over
the previous daily driver at equal writing speed**.

The power-strata patch set was initially built by **TheLibrarian** from the
hix2 repo (https://github.com/BlivionIaG/hix2). Credit for the RDNA2 kernels
it adds (i8_dense/2, i8_expert2/3, qsa_prompt_attn, rdna_mmvq, hc_dot2, GDN
tile) belongs there. Our part: porting, validating on this card, and the
environment stack on top.

Branches:

- `v620-gfx1030-tuned` (this branch, on the fork): the old daily line
  (0.1.75.2 + our commits) plus all measurement records. The engine it builds
  (`build-hip/strata`) is the rollback binary.
- `power-base` (local worktree `/tmp/v620-power`, not pushed): the patch
  import commit + the F-2 port. The daily binary is built from this.
  The patch file `~/power-strata-vs-upstream.patch` is the durable artifact.

## Measured (med-of-3 counted sweeps per boot, tier bench)

PP / TG in tok/s at the 16k/32k/64k/128k context tiers, parking off,
Qwen3.8-Flash-Next IQ3_S:

| Build (single boot each) | 16k | 32k | 64k | 128k |
|---|---|---|---|---|
| old daily (this branch, 0.1.75.2 + ours) | 997.1 / 103.3 | 1035.7 / 105.6 | 1044.8 / 101.2 | 1034.3 / 98.6 |
| power base, env stack **off** | 1204.6 / 100.7 | 1240.1 / 99.1 | 1267.1 / 98.2 | 1246.9 / 97.2 |
| power base, env stack **on** | 1204.3 / 104.2 | 1250.7 / 104.3 | 1265.7 / 101.9 | 1243.8 / 99.0 |
| **combined (adopted daily)** | 1203.4 / 103.3 | 1247.3 / 100.1 | 1266.1 / 102.3 | 1244.6 / 97.2 |

Reading the table:

- The +20% PP is the patch set's work (their qsa_prompt_attn and i8 kernels),
  and it is measured **with** our env stack already active - the wins compose.
- Our env stack (rows2, TSUM, no-PCIe-staging) is still the TG carrier on
  their base: without it the same build loses 2-5% TG at every tier.
- Our F-2 port (HC_MIX_H16) is redundant on the power base - their hc_dot2
  paths supersede it. The flag stays set in the config but earns nothing.
- TG differences between these single boots are inside the +/-4% wash band;
  the counterbalanced multi-boot confirmation run is still pending.
- For reference, Qwen4-35B-A3B (UD-Q4_K_M, MTP drafter) was also tiered on
  this card: PP 1656-1672, TG 104-114. Different model, not a swap comparison;
  see the notes.

## What this branch itself carries

Against upstream main, the branch's own functional change is one:

- **F-2: hyper-connection skip-widen (prefill)** - feed packed fp16 halves
  straight to the GEMM instead of widening to fp32 first. Env flag
  `STRATA_HC_MIX_H16=1`. Measured +1.0-2.2% PP on 0.2.x-era bases; redundant
  on the power base (kept for the rollback build). Parity test:
  `engine/tests/hip/upmix_gemm_bench.cpp`.

Everything else the daily runs is upstream code selected by environment
variables (below), plus dormant machinery from parked experiments (the
f16-at-load project: default-off, byte-identical default path).

Older branch generations carried MMQ VOP3P patches; upstream's own-kernel
rewrite made them moot and they are retired (see git history:
`v620-0215-f2-mmq`).

## The daily config

`~/strata-v620-iq3_s-T9-v6.json`. Engine:
`/home/drewster/engines/power-combined/strata`. Model: the IQ3_S GGUF shards
plus the IQ3_S pack, MTP drafter (`--mtp .../mtp/rt --spec 5`,
`--mtp-draft-vocab .../draft_vocab_en.bin`, `--spec-min-p 0.70`),
`--kv int8`, `--kv-resident 32768`, `--max-context 262144`,
`--pcie-frac 0.00`, `--ple-io ram`, `--expert-cache auto`,
`--vram-reserve-mib 200`, conversation cache 49664 MiB.

Environment variables and why each is set:

| Variable | Value | Why |
|---|---|---|
| `STRATA_NO_MMVQ_ROWS2` | 1 | dense Q8_0 one-row layout; TG carrier (+2-5% with the power base) |
| `STRATA_TSUM` | 1 | measured with rows2 as the stage-1 TG pair |
| `STRATA_NO_PCIE_STAGING` | 1 | zero-miss expert staging gate; TG |
| `STRATA_GDN_HEAD` / `STRATA_GDN_PP` | 1 / 2 | GDN quad path; bit-exact, big PP win on current bases |
| `STRATA_HIP_PROMPT_F16` | 1 | fp16 prompt buffers |
| `STRATA_SELECT_SIMT` | 1 | SIMT1 faster than SIMT2 here |
| `STRATA_HC_PERSIST` | 1 | persistent hyper-connection kernel |
| `STRATA_SH_STREAM` | 1 | calibration result |
| `STRATA_PLE_BATCH` | 1 | calibration result |
| `STRATA_PREFILL_CPU_SHARE` | 1 | +2% PP on this CPU |
| `STRATA_HC_MIX_H16` | 1 | F-2; redundant on the power base, kept for the rollback build |
| `STRATA_ROCBLAS_TUNING` | absolute path | gfx1030 rocBLAS tuning table (`tools/hip/`) |
| `STRATA_WATCHDOG_S` | 300 | restart the engine if a request stalls |

For benchmarking: add `--conversation-cache-mib 0` and remove
`--kv-resident` (parking off), as all recorded numbers above were.

## Build

```sh
cmake -S engine -B build-hip \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1030
cmake --build build-hip --target strata -j 16
```

gfx1030 builds with warnings (upstream tests gfx1100+; the card is fine).
Always build clean for measurements: incremental rebuilds after a flag change
produce false comparisons. Verify what you built is what you benchmark
(`md5sum` the binary; after any stash, check `strings <binary> | grep` for a
new-code symbol). For the power base: same recipe from the `/tmp/v620-power`
worktree.

Serve the standard way:

```sh
cd ~/git/Strata
.venv/bin/python terminal/serve/server.py --engine strata --config <config.json> --port 8080
```

## Method (what makes numbers comparable)

`bench_strata_tiers.py` (github.com/vedmichv/llm-benchmark) sends a real-text
prompt at 16k/32k/64k/128k context (`NUM_CTX=135168`, `NUM_PREDICT=1024`)
and records PP and TG per tier. Rules:

1. Discard the first sweep after a boot (cold caches, 2-3% slow).
2. Three counted sweeps per boot; median PP per tier is the result.
3. TG on this box drifts +/-4% between identical runs - only large or
   direction-consistent TG deltas mean anything, and adoption claims need a
   counterbalanced multi-boot run (interleaved boot order, med-of-4).
4. Parking off for benches; same day, same config, same model file.
5. One full arm takes ~25 minutes.

## Hardware

AMD Radeon PRO V620 (gfx1030, 40 CU, 32 GB GDDR6, ~180 W stock), Threadripper
PRO 3975WX (32c/64t), 207 GB RAM, local NVMe, Ubuntu 26.04 VM on Proxmox,
ROCm 10.0. Every number above was measured on this box.

## 2026-12-22 — Qwen4-35B-A3B UD-Q8_K_XL, 1M ctx, upstream v0.2.37 + env stack (new record)

Engine: upstream main at `v0.2.37` (`7c98495a3`), engine 0.1.89, built
`-DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1030
-DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_BUILD_TYPE=Release` in `~/git/strata-0.2.37/build-q4lite`
(the overhaul removed the need for the old q4lite/Flash-Next binary split; geometry is
still compile-time but the 0.2.37 Qwen4 overhaul subsumes the power-base patch set).
Model: Unsloth UD-Q8_K_XL (62.3 GB, 2 shards) → `q8xl-trunkview.gguf` via
`qwen4_split_gguf.py` → `packs/q8xl` via `iq_pack.py --compat-bf16`; PLE from shard 2,
`--ple-io ram`, expert cache auto, int8 KV, 1M context, MTP spec 4 @ min-p 0.5,
conversation cache auto (daily) / 0 (bench).

The env stack (rows2, TSUM, no-PCIe-staging, GDN_HEAD/GDN_PP, SELECT_SIMT, HC_PERSIST,
SH_STREAM, PLE_BATCH=1, PREFILL_CPU_SHARE) still composes with the 0.2.37 engine:
PP +19 %, TG +2-5 % over plain 0.2.37; both together are +22-23 % TG and +23 % PP over
the 0.1.75.2 daily that ran this morning. Depth-6 MTP A/B from the radiance side was
not repeated here; spec 4 held on the new engine.

`bench_strata_tiers.py`, med-of-4 (JSONs: `llm-benchmark/results/strata_tier_pass_20261222_06*.json`):

| tier | PP tok/s | TG tok/s |
|---|---:|---:|
| 16k | 1754 | **122.8** |
| 32k | 1778 | **123.1** |
| 64k | 1762 | **121.8** |
| 128k | 1719 | **116.5** |

Run history on this card (TG 16k / 128k): 0.1.75.2 daily 100.8 / 94.8 → plain 0.2.37
119.8 / 115.2 → **0.2.37 + env stack 122.8 / 116.5**. Configs: `strata-q8xl.json` (bench),
`strata-q8xl-0237-envstack.json` (record arm), `strata-daily-q8xl.json` (daily, now on the
0.2.37 exe), `run-daily-q8xl.sh`.

## 2026-12-27 — v0.2.44 pull: three-arm check (not adopted)

Main was pulled to v0.2.44 (`464a7bde8`, engine 0.1.96) and benched against the daily
(0.2.37 + env stack) on the same Q8XL bench config, med-of-4 (`bench_strata_tiers.py`,
parking off, temp 0, 16k/32k/64k/128k):

| arm | PP 16k / 128k | TG 16k / 128k |
|---|---:|---:|
| A: daily 0.2.37 + env stack (re-run) | 1747.6 / 1715.7 | 122.0 / 116.5 |
| B: v0.2.44 bare | 1481.4 / 1477.3 | 117.7 / 107.1 |
| C: v0.2.44 + env stack | 1740.5 / 1710.8 | 115.8 / 109.8 |

PP is identical on C vs A (-0.4%) but **TG is ~5% lower at every tier** (16k 122.0 → 115.8,
128k 116.5 → 109.8; context degradation -4.5% → -5.2%). The env stack still pays the same
on the new main (C vs B PP +16-18%, TG +2.5% at 32k+). MTP acceptance is unchanged
(251/304 vs 249/311 drafts accepted at 128k), so the loss is not the drafter.
**Not adopted: daily stays on 0.2.37 + env stack.** Record: `bench/notes/strata-migration.md`
§12. Configs `strata-q8xl-0244.json` / `strata-q8xl-0244-envstack.json`; main binary
`~/git/Strata/build-q4lite-0244/strata`; raw passes `llm-benchmark/results/strata_tier_pass_20261227_08*/09*.json`.
