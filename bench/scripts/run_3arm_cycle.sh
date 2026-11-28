#!/bin/bash
# 3-arm tier bench: boot one arm, soak (discarded) + 3 counted sweeps, stop.
# usage: run_3arm_cycle.sh <a|b|c>
ARM=$1
CFG=/tmp/bench-$ARM.json
LOG=/tmp/bench-$ARM-server.log
cd /home/drewster/git/Strata
pkill -f 'server[.]py' 2>/dev/null
sleep 3
pkill -x strata 2>/dev/null
sleep 2
: > "$LOG"
: > "/tmp/bench-$ARM-stdout.log"
setsid nohup .venv/bin/python terminal/serve/server.py --engine strata --config "$CFG" --port 8080 > "/tmp/bench-$ARM-stdout.log" 2>&1 < /dev/null &
for i in $(seq 1 300); do
    grep -q "^ready:" "/tmp/bench-$ARM-stdout.log" && break
    sleep 2
done
grep -q "^ready:" "/tmp/bench-$ARM-stdout.log" || { echo "BOOT FAILED for arm $ARM"; tail -5 "/tmp/bench-$ARM-stdout.log"; exit 1; }
echo "arm $ARM ready"
export STRATA_BASE=http://127.0.0.1:8080
export STRATA_API_KEY=819a36515bcef12d8fc335f63a514609b11bf72652e16d09
export STRATA_MODEL=qwen3.8-flash-next-iq3_s-draftvocab-en
export NUM_CTX=135168 NUM_PREDICT=1024 TIERS=16k,32k,64k,128k
cd /home/drewster/git/llm-benchmark
python3 bench_strata_tiers.py    # soak, discard
python3 bench_strata_tiers.py
python3 bench_strata_tiers.py
python3 bench_strata_tiers.py
cd /home/drewster/git/Strata
pkill -f 'server[.]py' 2>/dev/null
sleep 2
pkill -x strata 2>/dev/null
echo "ARM $ARM DONE"
