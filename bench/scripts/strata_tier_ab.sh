#!/usr/bin/env bash
# strata_tier_ab.sh - rows1-style full-tier certification for a decode-side adoption candidate.
#
# Runs bench_strata_tiers.py (llm-benchmark) against a locally started server, N counterbalanced
# boots alternating arm order, 2 counted passes per arm per boot -> med-of-4 per (arm, tier), the
# same protocol the DPP and rows1 adoptions were certified with (see bench/notes/tg-speedup-plan.md).
#
#   strata_tier_ab.sh <config.json> <A-spec> <B-spec> [boots] [tiers] [outprefix]
#
#   config.json  - keyless A/B config (daily config minus api_key, plus --conversation-cache-mib 0;
#                  the parking-off rule from the notes). The exe in the config must be the binary
#                  under test.
#   A-spec/B-spec - comma-separated KEY=VAL env overrides; EXE=/path overrides the config's engine.
#                  Specs are applied to the server process environment, so they reach the engine
#                  child (config env is applied on top, like ab_engine.py).
#   boots        - default 4 (alternated order: A B / B A / ...), 2 passes per arm per boot.
#   tiers        - default "16k,32k,64k,128k".
#   outprefix    - default ~/engines/logs/strata_tier_ab (per-run logs: <outprefix>-<boot>-<A|B>.log)
#
# The server always starts on 127.0.0.1:8080 (bench_strata_tiers.py's default). The script expects
# the GPU to be free (stop the daily server first) and leaves it free on exit.
#
# Example (DPP adoption, 2026-11-29):
#   strata_tier_ab.sh /tmp/dpp-ab.json "" "STRATA_WARP_DPP=1" 4 "16k,32k,64k,128k" \
#       ~/engines/logs/2026-11-29-ft-dpp
set -u

PY="${STRATA_TIER_AB_PY:-/home/drewster/git/Strata/.venv/bin/python}"
SRV="${STRATA_TIER_AB_SRV:-$(cd "$(dirname "$0")/../.." && pwd)/terminal/serve/server.py}"
BENCH="${STRATA_TIER_AB_BENCH:-/home/drewster/git/llm-benchmark/bench_strata_tiers.py}"
OUT="${6:-$HOME/engines/logs/strata_tier_ab}"
CFG="${1:?config required}"
AS="${2:?arm A spec required}"
BS="${3:?arm B spec required}"
BOOTS="${4:-4}"
TIERS="${5:-16k,32k,64k,128k}"
PORT=8080

[ -f "$CFG" ] || { echo "config $CFG missing" >&2; exit 1; }
[ -f "$SRV" ] || { echo "server $SRV missing" >&2; exit 1; }
[ -f "$BENCH" ] || { echo "bench $BENCH missing" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"

apply_spec() {   # $1 = spec; exports KEY=VAL for the server child; EXE= overrides the config via a temp copy
    if [ -n "$1" ]; then
        while IFS='=' read -r k v; do
            [ -z "$k" ] && continue
            if [ "$k" = "EXE" ]; then
                python3 - "$CFG" "$v" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
cfg["exe"] = sys.argv[2]
json.dump(cfg, open("/tmp/strata_tier_ab_exe.json", "w"))
PYEOF
                RUN_CFG=/tmp/strata_tier_ab_exe.json
            else
                export "$k=$v"
            fi
        done < <(printf '%s' "$1" | tr ',' '\n')
    fi
}
unset_spec() {   # revert what apply_spec exported (arms must not leak into each other)
    if [ -n "$1" ]; then
        while IFS='=' read -r k v; do
            [ -z "$k" ] || [ "$k" = "EXE" ] || unset "$k"
        done < <(printf '%s' "$1" | tr ',' '\n')
    fi
}

start_server() {   # $1 = log suffix; returns 0 when /v1/models answers 200
    nohup "$PY" "$SRV" --engine strata --config "${RUN_CFG:-$CFG}" --port "$PORT" > "/tmp/strata-tier-server-$1.log" 2>&1 &
    SRV_PID=$!
    for i in $(seq 1 150); do
        code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)
        if [ "$code" = "200" ]; then return 0; fi
        sleep 2
    done
    echo "server $1 NOT ready after 300s" >&2
    return 1
}

stop_server() {
    [ -n "${SRV_PID:-}" ] && kill -TERM "$SRV_PID" 2>/dev/null
    sleep 4
    pkill -TERM -f "build-hip/strata --serve" 2>/dev/null
    sleep 6
    # wait for VRAM to drain (a hung engine would poison the next boot)
    for i in $(seq 1 60); do
        used=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/Used/ {print $NF; exit}')
        [ -z "$used" ] && return 0
        if [ "$used" -lt 100000000 ]; then return 0; fi
        sleep 4
        [ "$i" = "30" ] && { echo "VRAM did not drain; killing engine" >&2; pkill -KILL -f "build-hip/strata --serve" 2>/dev/null; }
    done
}

stamp() { date '+%H:%M:%S'; }
n=0
for boot in $(seq 1 "$BOOTS"); do
    # counterbalance: boot 1 = A B, boot 2 = B A, ...
    if [ $(( (boot - 1) % 2 )) -eq 0 ]; then ORD="A B"; else ORD="B A"; fi
    for arm in $ORD; do
        spec=""; [ "$arm" = "A" ] && spec="$AS" || spec="$BS"
        n=$((n + 1))
        echo "[$(stamp)] boot $boot arm $arm: starting server" | tee -a /tmp/strata-tier-ab-run.log
        RUN_CFG="$CFG"; apply_spec "$spec"
        if start_server "$boot-$arm"; then
            echo "[$(stamp)] boot $boot arm $arm: ready, running tier pass" | tee -a /tmp/strata-tier-ab-run.log
            TIERS="$TIERS" "$PY" "$BENCH" > "$OUT-$boot-$arm.log" 2>&1
            tail -2 "$OUT-$boot-$arm.log" | sed "s/^/[$(stamp)] /" | tee -a /tmp/strata-tier-ab-run.log
        fi
        stop_server
        unset_spec "$spec"
        [ "$arm" = "B" ] && sleep 2
    done
done
echo "[$(stamp)] DONE all boots ($n arm-runs); logs $OUT-<boot>-<A|B>.log" | tee -a /tmp/strata-tier-ab-run.log