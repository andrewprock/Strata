# Mistral NemoChonk-Nano-95B-A7B on one Radeon Pro V620 (gfx1030)

**Status 2026-12-27: working.** The `ncx` runtime built for HIP + PR #11686 + the
ISTA-DASLab GSQ-RCO IQ3_S quant + the DMTP5 drafter serves the model on one V620
at **~922 tok/s prefill / ~73 tok/s decode at 16k** — **2.4× the prefill** of the
trunk `strata-nemochonk` engine on Q4_K_XL (~380 tok/s), with decode flat to better
at long context.

Everything below is what it took to get there, from a clean tree to a serving
endpoint. `v620-mistral` = PR #11686 (`f06fddee8`) + one local commit (`613c0f7eb`,
the CMake HIP fix) + this file + configs/bench artifacts.

---

## 1. Results (med-of-4, 16k / 32k / 64k / 128k, temp 0)

| tier | control: `strata-nemochonk` 0.1.96 + PR #11686, Q4_K_XL | **ncx + IQ3_S + DMTP5 + PR #11686** | PP speedup |
|---|---:|---:|---:|
| 16k | PP 382.5 / TG 79.6 | **PP 921.6 / TG 72.9** | **2.41×** |
| 32k | PP 361.5 / TG 75.2 | **PP 869.0 / TG 72.1** | **2.40×** |
| 64k | PP 346.6 / TG 71.8 | **PP 814.3 / TG 80.2** | **2.35×** |
| 128k | PP 324.8 / TG 64.4 | **PP 725.8 / TG 78.7** | **2.23×** |

Raw runs: `bench/notes/mistral/nemochonk_tier_20261227_053149.json` (control),
`bench/notes/mistral/nemochonk_tier_20261227_075434.json` (ncx + IQ3_S + MTP).
Harness: `bench/notes/mistral/bench_nemochonk_tiers.py`
(`NC_BASE=http://127.0.0.1:8080 NC_MODEL=nemochonk-nano-95b-iq3s python3 ...`).

The control arm is the **trunk engine with PR #11686 compiled in** — identical to
the 0.2.44 baseline (PP 378–391 at 16k) because the PR's fast path gates on
`w.is_iq()` and Q4_K_XL is a k-quant: **the kernels are inert there**. The 2.4×
is the PR + the IQ3_S quant + the ncx runtime together.

Side effects worth noting:
- **Expert residency**: `vram_experts=10,151–11,247` of `14,336` slots (71–78 %),
  expected hit mass 97–98 %, measured expert-cache hit 95.9–98.2 % in smoke runs.
  The trunk GGUF engine sits at 47.9 %. This is because the IQ quant is ~37 GB
  instead of ~50 GB and the ncx planner sizes the pool to free VRAM.
- **Decode gets better with context** (72.9 @16k → 78.7 @128k) rather than
  degrading like the control.
- MTP is on (`mtp: 1` in `/metrics`, engine arg `--dmtp5 ...`).

---

## 2. The two runtimes (read this first — it is the whole source of confusion)

`engine/src/nemochonk/` builds **two independent engines**:

| | `strata-nemochonk` (3 MB) | `ncx` (14 MB) |
|---|---|---|
| what | trunk Strata engine for NemoChonk | "ncx runtime, NemoChonk .strata v3.1" |
| loader | `nc_engine.cu` / `nc_gguf.hpp` | `ncx/ncx_pack.cpp` + `ncx/ncx_main.cu` |
| formats | GGUF **k-quants** (Q4_K_XL, MXFP4), .strata | .strata packs, GGUFs **incl. IQ** (IQ2_XXS/IQ3_XXS/IQ3_S/IQ4_XS) |
| kernels | `nc_engine.cu` | `ncx_kernels.cu` + its own AVX2/512 CPU expert pool (`ncx_cpuexp`) |
| protocol | `--serve` stdin/stdout | **same** `--serve` stdin/stdout (same `server.py` drives it) |

`ncx --version` prints `strata-nemochonk 0.1.96 (ncx runtime, NemoChonk .strata v3.1, HIP)`.

**PR #11686** (`Alon-W/Strata`, branch `perf/ncx-rdna2-prefill-hhs-gm16`, commits
`93719a9db` + `f06fddee8`, base `464a7bde8` = 0.2.44) touches **only files under
`ncx/`**: `ncx_hip_iq.cuh` (fused 128-row GM=16 IQ grouped prefill kernels),
`ncx_kernels.cu/.hpp` (templated `k_decode_iq_h_hip`), `ncx_main.cu` (HHS FP16
`trunk_f16`/`bf16_linear`, GDP projections written straight into the fused row).
They only compile into the `ncx` target — the trunk binary is untouched.

Why you need **both**:
- the trunk engine **cannot load IQ GGUFs** (`nc_qtype_from_gguf` has no IQ
  members; `nc_qtype_is_kquant` likewise) → the PR's kernels can never fire there;
- `ncx` can load IQ GGUFs, but was **never built for HIP** (CMake wrapped it in
  `if(NOT NEMOCHONK_HIP)`) → unlocked by the local CMake fix below.

The fused path gate (`ncx_main.cu:1252`):
`hip_f16_on && arch.cls == RDNA2 && w.is_iq() && M > 8 && M <= Tcap && (K & 7) == 0`
(plus GDP split-in requires all 4 projections `is_iq()`; `w.is_iq()` is the ncx
`code_is_gguf_iq` set C_IQ1_S..C_IQ2_S).

---

## 3. Build (one V620, gfx1030)

Prereqs: ROCm/HIP with hipcc for gfx1030, CMake, ninja (`~/.local/bin/ninja` —
there is no system ninja), python venv `~/git/Strata/.venv`.

### 3.1 Get the tree

```sh
git -C ~/git/Strata worktree add ~/git/strata-pr11686 -b v620-mistral alon-w/perf/ncx-rdna2-prefill-hhs-gm16
# (the branch v620-mistral = f06fddee8 + 613c0f7eb CMake fix + this doc)
```
`alon-w` remote = `https://github.com/Alon-W/Strata.git`.

### 3.2 The CMake HIP fix (`613c0f7eb`, already in this branch)

In `engine/src/nemochonk/CMakeLists.txt`:
- `ncx` target: **drop `ncx/ncx_peer.cu`** (CUDA PTX inline asm only — `mov.u64
  %globaltimer`, `ld.acquire.sys`, `"=l"` constraints — hipcc rejects it); add a
  `if(NEMOCHONK_HIP)` block that
  - sets `LANGUAGE HIP` on `ncx/ncx_main.cu ncx/ncx_kernels.cu ncx/ncx_vision.cu`
    **and** `ncx/ncx_peer_hip_stub.cpp` (CMake silently *drops* `.cu` files of a
    CUDA-less target without this property; the stub also has to be HIP because
    the force-included `cuda_runtime.h` shim makes host g++ choke on `amd_hip_bf16.h`),
  - `target_sources(ncx PRIVATE ncx/ncx_peer_hip_stub.cpp)` — the tree already
    ships this stub for exactly this purpose; it satisfies the two-GPU peer symbols.
- link `ncx_cpuexp` unconditionally (the AVX2/512 CPU expert pool is pure C++;
  the `if(NOT NEMOCHONK_HIP)` guard around the link was stale).
- guard the CUDA-only `ncx_vision` and `ncx_cpu_expert_test` blocks with
  `if(NOT NEMOCHONK_HIP) ... endif()`.

### 3.3 Configure + build

```sh
cd ~/git/strata-pr11686/engine/src/nemochonk
cmake -G Ninja -B build-hip-nc-pr \
  -DNEMOCHONK_HIP=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DSTRATA_NATIVE_EXPERTS=ON \
  -DCMAKE_BUILD_TYPE=Release
PATH=$HOME/.local/bin:$PATH cmake --build build-hip-nc-pr -j 60 --target ncx
```

- **`-DNEMOCHONK_HIP=ON` is the required flag** (the doc's `-DNEMOCHONK_HIP_ARCH`
  is ignored; architecture comes from `CMAKE_HIP_ARCHITECTURES`).
- ~8 min on 60 cores (dominated by HIP compiles).
- Verify: `build-hip-nc-pr/ncx --version` →
  `strata-nemochonk 0.1.96 (ncx runtime, NemoChonk .strata v3.1, HIP)`.

(Optional control arm: the same configure also builds `strata-nemochonk`.)

---

## 4. Weights + tokenizer

### 4.1 Downloads

| what | HF repo / file | size |
|---|---|---|
| IQ3_S GGUF | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` / `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` | 37.2 GB, sha256 `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409` |
| DMTP5 drafter | `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` / `NemoChonk-Nano-95B-A7B-DMTP5.strata` | 1.1 GB |
| tokenizer | same repo / `tokenizer/{tokenizer.json,chat_template.jinja,tekken.json,tokenizer_config.json,config.json,params.json}` | ~56 MB |

Layout used: GGUFs in `/var/lib/ollama/gguf/gsq-rco/`; tokenizer in
`~/git/Strata-data/packs/nemochonk-nano/tokenizer/`.
Same repo also has IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS GGUFs (PR author tested
on IQ2_XXS). IQ3_S is the best-quality variant that fits a 30 GB card.

**Do not** use `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` as the drafter:
the ncx MTP loader rejects GGUF dtype 39 (`dmtp5 open: unsupported gguf dtype 39
for blk.40.ffn_up_exps.weight`) and silently continues without MTP. The
`*.strata` DMTP5 pack is the one that loads.

### 4.2 Convert the tokenizer

The HTTP wrapper needs its own tokenizer directory (`vocab.json` etc.):

```sh
cd ~/git/Strata-data/packs/nemochonk-nano
~/git/Strata/.venv/bin/python ~/git/strata-pr11686/terminal/tools/nemochonk_tokenizer.py \
  --dir tokenizer --out tokenizer-serve
# -> {"model": "gpt2", "pre": "nemochonk", "vocab_size": 262144, "n_merges": 260888,
#     "special_ids": {"bos": 1, "eos": 2, "pad": 11}, ...}
```

Two hard gotchas:
- **Use this tree's `terminal/serve/server.py` AND `terminal/tools/strata_tokenizer.py`.**
  Older trees (e.g. the `v620-gfx1030-tuned` worktree) do not know the
  `nemochonk` pre-tokenizer rule and fail with *"This model splits text with a
  rule Strata doesn't have yet ('nemochonk')"*.
- Do **not** point `tokenizer` at another model's pack folder (e.g.
  `Strata-data/packs/iq3_s/tokenizer` is Qwen3.8-Flash-Next). With the wrong
  tokenizer the HTTP API still returns 200 but produces garbage
  ("task howText howText ...") — and even the engine-direct test is fine, so this
  is easy to misdiagnose as a broken kernel. Sanity-check the reply text, not
  just the status code.

---

## 5. Serve

Config committed as `strata-mistral-iq3s.json` (force-added: `/strata-*.json` is
in `.gitignore`):

```json
{
  "arch": "nemochonk",
  "exe": "/home/drewster/git/strata-pr11686/engine/src/nemochonk/build-hip-nc-pr/ncx",
  "args": [
    "--model", "/var/lib/ollama/gguf/gsq-rco/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
    "--kv", "q8_0",
    "--ctx", "262144"
  ],
  "nemochonk_dmtp5": "/var/lib/ollama/gguf/gsq-rco/NemoChonk-Nano-95B-A7B-DMTP5.strata",
  "cwd": "/home/drewster/git/strata-pr11686/terminal",
  "tokenizer": "/home/drewster/git/Strata-data/packs/nemochonk-nano/tokenizer-serve",
  "model_name": "nemochonk-nano-95b-iq3s"
}
```

Key facts:
- `"arch": "nemochonk"` is **required** because the exe is named `ncx`, not
  `strata-nemochonk`; without it `nemochonk_kind.is_nemochonk()` is false and
  the server's nemochonk-specific argument handling is skipped (it strips
  `--dmtp5` from raw `args`).
- MTP is driven by the `nemochonk_dmtp5` key (turned into `--dmtp5 <path>` at
  every start). Hand-written `--dmtp5` / `--spec-pack` in `args` get dropped by
  the drafting module unless the key is set.
- `--vram-gib` is NOT needed on the 30 GB card: the ncx planner sizes the expert
  pool itself (10.1–11.2k / 14,336 slots, 97–98 % hit mass). PR author used
  `--vram-gib 10.2` on a 12 GB card.

Launch (same shape as `run-daily-q8xl.sh`; script committed as `run-mistral-iq3s.sh`):

```sh
cd ~/git/strata-pr11686/terminal
setsid nohup ~/git/Strata/.venv/bin/python ~/git/strata-pr11686/terminal/serve/server.py \
  --engine strata --config ~/git/strata-pr11686/strata-mistral-iq3s.json \
  --port 8080 --host 0.0.0.0 > /tmp/serve_ncx_iq3s.log 2>&1 &
```

The server spawns the engine as
`ncx --serve --model ... --kv q8_0 --ctx 262144 --dmtp5 .../DMTP5.strata --ram-gib 33.16`
(check with `pgrep -af '[b]uild-hip-nc-pr/ncx'`).

**Do not** try `ncx --port 8080 ...` directly: `ncx` has no HTTP server. Its
`serve` command is a stdin/stdout line protocol (`GEN <max_new> <ids>` on stdin →
`T <id>` lines → `DONE ...`), and `--serve` vs `--port` are distinct modes;
without `--serve` it prints `ncx: no command (use serve / --serve, --info FILE,
--version)`. Under `nohup` with stdin at EOF it exits right after `READY`
("Warning: Resource leak detected by SharedSignalPool" is normal on that exit).
The HTTP wrapper (`server.py`) is the one that speaks this protocol.

### Verify

```sh
ss -tlnp | grep 8080
curl -s http://127.0.0.1:8080/metrics | python3 -c "import json,sys; e=json.load(sys.stdin)['engine']; print(e['model'], e['engine'], 'mtp', e['mtp'], e['vram_experts'])"
# nemochonk-nano-95b-iq3s ncx-serve-0 mtp 1 10151/14336

curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano-95b-iq3s","messages":[{"role":"user","content":"Count 1 to 5 then give the sum."}],"max_tokens":120,"temperature":0}'
# -> "1, 2, 3, 4, 5\n\nSum: **15**"
```
This is a reasoning model: the reply carries `reasoning_content` first and
`content` after it. Engine stdout is captured by `server.py`, not written to the
server log; for the raw ncx startup lines (ARCH table, "speculative decode on
(experts in VRAM 74 %, expected hit mass 97 %)"), run the binary once by hand
with stdin held open (e.g. `... < <(sleep 60)`).

---

## 6. What did not work / was rejected (so nobody re-runs it)

- **Radiance (the other engine) on this box**: M5N MXFP4 `.rad` loaded fine
  (self-conversion path proven: native safetensors → `rad-convert` → 58.79 GiB
  container, `arch=nemochonk`), but single-card decode is paged through PCIe:
  16k cold PP 114.5 / TG 4.6; 32k warm PP 108 / TG 4.5 — ~650 ms/token of
  per-token expert DMA (experts are ~45 GB of the container, only ~12 GB fit the
  card). Their own TP4 all-VRAM validation is 144 tok/s aggregate. **Dead end
  for one V620** (even 2 cards projected 12–25 TG vs Strata's 78). Details and
  the two-page diagram: `bench/notes/mistral/nemochonk-offload-arch.drawio`
  (radiance = "stage-to-device"; Strata = "compute-on-host": cold experts are
  computed on the 29 AVX2 threads in place, no DMA). The .rad was deleted.
- **Unsloth IQ GGUFs** (`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, e.g.
  UD-IQ3_XXS): the trunk loader rejects IQ (`unsupported GGUF expert quant pair
  (UNKNOWN, UNKNOWN)` — `nc_qtype_is_kquant` has no IQ members); ncx's
  `gguf_type_to_ncx_code` maps IQ 16/18/21/23, but the GSQ-RCO family is the
  tested target. Unsloth IQ3_XXS was deleted.
- **Q4_K_XL + PR #11686**: works, 0 regression, but kernels inert (see §1).
- **MXFP4 `--mtp-gguf` drafter**: dtype 39 unsupported (§4.1).
- **Two-GPU peer path** (`ncx_peer.cu`): CUDA PTX only; stubbed out on HIP
  (single-card build is unaffected; `peer_dev = -1`).
- **ncx `s5check`**: "no Section 5 records" on the GGUF — no golden vectors in
  this pack; `pptest` is "CUDA only". Verification is end-to-end smoke + bench.

---

## 7. Open items

- **Restore the Q8XL daily driver** when the Mistral server is no longer needed:
  `cd ~/git/v620-gfx1030-tuned && setsid nohup ./run-daily-q8xl.sh > /tmp/serve_daily_q8xl.log 2>&1 &`
  (that uses `strata-0.2.37` + `v620-gfx1030-tuned/terminal/serve/server.py`).
  Right now the ncx Mistral server owns port 8080.
- **GPU power cap 180 W** — never changed (250 W needs
  `amdgpu.ppfeaturemask=0xfff7ffff` on the kernel cmdline + reboot); all numbers
  above are at 180 W.
- Upstream: PR #11686 review/merge; the CMake HIP fix (`613c0f7eb`) is not
  upstreamed and would be useful to offer upstream (the `ncx` target being
  guarded by `if(NOT NEMOCHONK_HIP)` is a general HIP-build blocker).
- Official `.strata` packs (`Compact` 35.53 GiB, `Ultra` 47.22 GiB in the
  `strata-engine` repo) — ncx's native format; worth a bench vs the IQ3_S GGUF
  (ncx loads .strata directly without the GGUF path).
- Other PRs surveyed but not applied: #11782 (steady PCIe probe, fastest-of-24),
  #11401 (hybrid cold-expert prefill), #11592 (MTP drafting via CPU experts),
  #11674 (RDNA2 QSA V620-certified), #11425 (Qwen4 W8A8 prefill).
- Quality call: IQ3_S vs Q4_K_XL — not evaluated beyond smoke tests; M5N is a
  reasoning model, `nemochonk-nano` reasoning budget defaults in server may need
  a look for long answers.

---

## 8. Where everything lives

| thing | path |
|---|---|
| branch / worktree | `~/git/strata-pr11686` (branch `v620-mistral`) |
| build dir | `~/git/strata-pr11686/engine/src/nemochonk/build-hip-nc-pr` (`ncx`, `strata-nemochonk`) |
| weights + drafter | `/var/lib/ollama/gguf/gsq-rco/` |
| tokenizer (raw + converted) | `~/git/Strata-data/packs/nemochonk-nano/tokenizer{,-serve}` |
| serve config / script | `strata-mistral-iq3s.json`, `run-mistral-iq3s.sh` (repo root) |
| server log | `/tmp/serve_ncx_iq3s.log` |
| bench runs | `bench/notes/mistral/nemochonk_tier_20261227_{053149,075434}.json` |
| harness | `bench/notes/mistral/bench_nemochonk_tiers.py` |
| offload diagram | `bench/notes/mistral/nemochonk-offload-arch.drawio` |
| Q8XL daily (restore) | `~/git/v620-gfx1030-tuned/run-daily-q8xl.sh` (0.2.37, TG ~122/PP ~1750) |

---

## 9. Crossover check: Q8XL patches on M5N (2026-12-27)

- The Q8XL `STRATA_*` env stack is trunk-engine only; `ncx` reads none of it (binary has only 6 unrelated `STRATA_*` switches and no `STRATA_PCIE_SIDE`).
- RDNA2 DPP lane exchanges (our `prb`/wave-reduce idea) are already in `ncx` upstream: `ncx_hip_dpp.cuh` (c9a9ee565) and the `wsum32` DPP helper in `ncx_hip_iq.cuh` (0f97bb8b3).
- F-2 HC skip-widen targets the trunk Qwen4 prefill GEMM widen; ncx uses its own fused wide-stream kernels (`qlin_write`, `launch_wide_step`, `nc_wide_read_rmsnorm`), so there is no direct port.
- Tried porting our VOP3P `dp4a_z` inline asm (from `v620-0215-f2-mmq`) into `ncx_hip_iq.cuh::dot8_dp4a` on both zero-accumulator calls. Built `ncx`, 16k tier (4 runs each, same session, baseline binary swapped back):
  - baseline: PP **921.4** / TG **71.9** tok/s
  - `dp4a_z`: PP **918.5** / TG **72.1** tok/s — wash, reverted (no source change kept)
  - Raw: `bench/notes/mistral/nemochonk_tier_20261227_231008.json` (base), `..._231203.json` (dp4a_z)
- Tried the existing ncx overlap flags that mirror our gfx1030 shared/stream patches (off by default on HIP): `NCX_SH_EARLY=1 NCX_DOWN_PAR=1`:
  - 16k: PP **900.2** / TG **73.9** tok/s (`..._231359.json`); PP -2.3%, TG +~2% but run-order/pool-warming bias, not adopted; needs interleaved A/B.
- Verdict: no direct code port from the Q8XL patch set improves M5N. The next lever is ncx-specific tuning for the V620 32 GB regime (its RDNA2 table was measured on a 12 GB RX 6700 XT): `NCX_SH_EARLY`/`NCX_DOWN_PAR`, `NCX_TMAX`, `NCX_HIP_R4`, `NCX_W1R`/`W2P`, etc.
- Port 8080 was restored to the Q8XL daily driver (engine 0.1.96, `STRATA_PCIE_SIDE=1`); M5N worktree clean, build binary restored to baseline (`md5 9ffd2d21...`).
