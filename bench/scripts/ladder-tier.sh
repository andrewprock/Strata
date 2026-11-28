#!/bin/bash
# Ladder tier A/B: cumulative flag ladder under identical same-day conditions.
# A: session-start (none of the three adopted flags)
# B: A + STRATA_NO_MMVQ_ROWS2=1
# C: B + STRATA_TSUM=1
# D: C + STRATA_HEAD_MIX_MULTI=1
# 2 counterbalanced rounds (A,B,C,D then D,C,B,A), 3 passes per boot (1 soak + 2 counted).
# Replicates the 2026-10-24 tier-A/B methodology (stage 1/1b/1c).
set -u
PY=/home/drewster/git/Strata/.venv/bin/python
KEY=$(python3 -c "import json; print(json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json')).get('api_key',''))")

arm_cfg() {  # arm_cfg <A|B|C|D> <outfile>
python3 - "$1" "$2" <<'EOF'
import json, sys
arm, out = sys.argv[1], sys.argv[2]
d = json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json'))
d['env'].pop('STRATA_NO_MMVQ_ROWS2', None)
d['env'].pop('STRATA_TSUM', None)
d['env'].pop('STRATA_HEAD_MIX_MULTI', None)
if arm in ('B', 'C', 'D'): d['env']['STRATA_NO_MMVQ_ROWS2'] = '1'
if arm in ('C', 'D'):      d['env']['STRATA_TSUM'] = '1'
if arm == 'D':             d['env']['STRATA_HEAD_MIX_MULTI'] = '1'
json.dump(d, open(out, 'w'), indent=1)
EOF
}

boot_and_pass() {  # boot_and_pass <arm> <round> <passcount>
  local arm=$1 round=$2 passes=$3
  pkill -f 'serve[r].py --engine' 2>/dev/null; sleep 3
  pkill -f '/build-hip/[s]trata' 2>/dev/null; sleep 5
  arm_cfg "$arm" /tmp/ladder-cfg-$arm.json
  cd /home/drewster/git/v620-gfx1030-tuned/terminal
  nohup $PY serve/server.py --engine strata --config /tmp/ladder-cfg-$arm.json --port 8080 \
    > /tmp/ladder-server-$arm-$round.log 2>&1 &
  for i in $(seq 1 120); do
    curl -s http://127.0.0.1:8080/v1/status 2>/dev/null | grep -q '"loaded": *true' && break
    sleep 5
  done
  echo "boot $round $arm ready"
  cd /home/drewster/git/llm-benchmark
  for p in $(seq 1 "$passes"); do
    TIERS="16k,32k,64k,128k" STRATA_MODEL="qwen3.8-flash-next-iq3_s-draftvocab-en" \
      STRATA_API_KEY="$KEY" $PY bench_strata_tiers.py > /tmp/ladder-$arm-$round-$p.log 2>&1
  done
  echo "passes done $round $arm"
}

echo "round r1 order: A B C D"
for arm in A B C D; do boot_and_pass "$arm" r1 3; done
echo "round r2 order: D C B A"
for arm in D C B A; do boot_and_pass "$arm" r2 3; done
echo LADDER-TIER-SWEEP-DONE
