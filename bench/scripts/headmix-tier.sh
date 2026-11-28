#!/bin/bash
# HEADMIX tier A/B: adopted baseline (rows1+TSUM) vs adopted+STRATA_HEAD_MIX_MULTI=1;
# TIERS=16k,32k,64k,128k; boot; pass1 soak; pass2-3 counted; counterbalanced boot order
# (headmix,ref then ref,headmix) per the 2026-10-24 tier-A/B methodology and the
# TSUM stage-1b run. ref == the adopted daily config (rows1+TSUM both arms).
set -u
PY=/home/drewster/git/Strata/.venv/bin/python
KEY=$(python3 -c "import json; print(json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json')).get('api_key',''))")
for round in r1 r2; do
  if [ "$round" = r1 ]; then ORDER="headmix ref"; else ORDER="ref headmix"; fi
  for arm in $ORDER; do
    pkill -f 'serve[r].py --engine' 2>/dev/null; sleep 3
    pkill -f '/build-hip/[s]trata' 2>/dev/null; sleep 2
    python3 - "$arm" <<'EOF'
import json, sys
d = json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json'))
d['env']['STRATA_NO_MMVQ_ROWS2'] = '1'          # adopted baseline in BOTH arms
d['env']['STRATA_TSUM'] = '1'                   # adopted baseline in BOTH arms
if sys.argv[1] == 'headmix': d['env']['STRATA_HEAD_MIX_MULTI'] = '1'
else: d['env'].pop('STRATA_HEAD_MIX_MULTI', None)
json.dump(d, open('/tmp/headmix-cfg.json', 'w'), indent=1)
EOF
    cd /home/drewster/git/v620-gfx1030-tuned/terminal
    nohup $PY serve/server.py --engine strata --config /tmp/headmix-cfg.json --port 8080 > /tmp/headmix-server-$arm-$round.log 2>&1 &
    for i in $(seq 1 120); do curl -s http://127.0.0.1:8080/v1/status 2>/dev/null | grep -q '"loaded": *true' && break; sleep 5; done
    echo "boot $round $arm ready"
    cd /home/drewster/git/llm-benchmark
    for p in 1 2 3; do
      TIERS="16k,32k,64k,128k" STRATA_MODEL="qwen3.8-flash-next-iq3_s-draftvocab-en" STRATA_API_KEY="$KEY" \
        $PY bench_strata_tiers.py > /tmp/headmix-$arm-$round-$p.log 2>&1
    done
    echo "passes done $round $arm"
  done
done
echo HEADMIX-TIER-SWEEP-DONE
