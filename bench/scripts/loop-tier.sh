#!/bin/bash
# Inner-loop screens (2026-11-29): STRATA_FUSE_CONVAB=1 and STRATA_DOORBELL_STORE=1
# vs the adopted daily stack (rows1+TSUM+no-PCIE-staging), parking off (daily config).
# 3 arms x 2 rounds, counterbalanced boot order; pass1 soak, passes 2-3 counted;
# TIERS=16k,32k,64k,128k per the 2026-10-24 tier-A/B methodology (same as tsum-tier.sh).
set -u
PY=/home/drewster/git/Strata/.venv/bin/python
KEY=$(python3 -c "import json; print(json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json')).get('api_key',''))")
boot () {  # boot <arm>
  pkill -f 'serve[r].py --engine' 2>/dev/null; sleep 3
  pkill -f '/build-hip/[s]trata' 2>/dev/null; sleep 2
  python3 - "$1" <<'EOF'
import json, sys
d = json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json'))
d['env'].pop('STRATA_FUSE_CONVAB', None)
d['env'].pop('STRATA_DOORBELL_STORE', None)
if sys.argv[1] == 'convab':   d['env']['STRATA_FUSE_CONVAB'] = '1'
if sys.argv[1] == 'doorbell': d['env']['STRATA_DOORBELL_STORE'] = '1'
json.dump(d, open('/tmp/loop-cfg.json', 'w'), indent=1)
EOF
  cd /home/drewster/git/v620-gfx1030-tuned/terminal
  nohup $PY serve/server.py --engine strata --config /tmp/loop-cfg.json --port 8080 > /tmp/loop-server-$1-$2.log 2>&1 &
  for i in $(seq 1 120); do curl -s http://127.0.0.1:8080/v1/status 2>/dev/null | grep -q '"loaded": *true' && break; sleep 5; done
  echo "boot $2 $1 ready"
}
for round in r1 r2; do
  if [ "$round" = r1 ]; then ORDER="ref convab doorbell"; else ORDER="doorbell convab ref"; fi
  for arm in $ORDER; do
    boot "$arm" "$round"
    cd /home/drewster/git/llm-benchmark
    for p in 1 2 3; do
      TIERS="16k,32k,64k,128k" STRATA_MODEL="qwen3.8-flash-next-iq3_s-draftvocab-en" STRATA_API_KEY="$KEY" \
        $PY bench_strata_tiers.py > /tmp/loop-$arm-$round-$p.log 2>&1
    done
    echo "passes done $round $arm"
  done
done
echo LOOP-TIER-SWEEP-DONE
