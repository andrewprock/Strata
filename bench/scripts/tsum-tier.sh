#!/bin/bash
# TSUM tier A/B: adopted baseline (rows1) vs rows1+STRATA_TSUM=1; TIERS=16k,32k,64k,128k;
# boot; pass1 soak; pass2-3 counted; counterbalanced boot order (tsum,ref then ref,tsum)
# per the 2026-10-24 tier-A/B methodology (same as the stage-1 rows1/ref run).
set -u
PY=/home/drewster/git/Strata/.venv/bin/python
KEY=$(python3 -c "import json; print(json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json')).get('api_key',''))")
for round in r1 r2; do
  if [ "$round" = r1 ]; then ORDER="tsum ref"; else ORDER="ref tsum"; fi
  for arm in $ORDER; do
    pkill -f 'serve[r].py --engine' 2>/dev/null; sleep 3
    pkill -f '/build-hip/[s]trata' 2>/dev/null; sleep 2
    python3 - "$arm" <<'EOF'
import json, sys
d = json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json'))
d['env']['STRATA_NO_MMVQ_ROWS2'] = '1'          # adopted baseline in BOTH arms
if sys.argv[1] == 'tsum': d['env']['STRATA_TSUM'] = '1'
else: d['env'].pop('STRATA_TSUM', None)
json.dump(d, open('/tmp/tsum-cfg.json', 'w'), indent=1)
EOF
    cd /home/drewster/git/v620-gfx1030-tuned/terminal
    nohup $PY serve/server.py --engine strata --config /tmp/tsum-cfg.json --port 8080 > /tmp/tsum-server-$arm-$round.log 2>&1 &
    for i in $(seq 1 120); do curl -s http://127.0.0.1:8080/v1/status 2>/dev/null | grep -q '"loaded": *true' && break; sleep 5; done
    echo "boot $round $arm ready"
    cd /home/drewster/git/llm-benchmark
    for p in 1 2 3; do
      TIERS="16k,32k,64k,128k" STRATA_MODEL="qwen3.8-flash-next-iq3_s-draftvocab-en" STRATA_API_KEY="$KEY" \
        $PY bench_strata_tiers.py > /tmp/tsum-$arm-$round-$p.log 2>&1
    done
    echo "passes done $round $arm"
  done
done
echo TSUM-TIER-SWEEP-DONE
