#!/bin/bash
# Parking-off confirmation: arm A config + --conversation-cache-mib 0, 16k tier, 2 passes.
# Reference (same day, parking ON): ladder arm A 16k PP 989.0 / TG 99.7.
set -u
PY=/home/drewster/git/Strata/.venv/bin/python
KEY=$(python3 -c "import json; print(json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json')).get('api_key',''))")

# stop anything holding the port/VRAM
~/bin/strata-serve stop 2>/dev/null; sleep 3
pkill -f 'serve[r].py --engine' 2>/dev/null; sleep 3
pkill -f '/build-hip/[s]trata' 2>/dev/null; sleep 5

# arm A + parking off
python3 - <<'EOF'
import json
d = json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json'))
d['env'].pop('STRATA_NO_MMVQ_ROWS2', None)
d['env'].pop('STRATA_TSUM', None)
d['env'].pop('STRATA_HEAD_MIX_MULTI', None)
args = d['args']
assert '--conversation-cache-mib' not in args
d['args'] = args + ['--conversation-cache-mib', '0']
json.dump(d, open('/tmp/parkoff-cfg-A.json', 'w'), indent=1)
print('cfg written; args:', len(d['args']))
EOF

cd /home/drewster/git/v620-gfx1030-tuned/terminal
nohup $PY serve/server.py --engine strata --config /tmp/parkoff-cfg-A.json --port 8080 \
  > /tmp/parkoff-server-A.log 2>&1 &
for i in $(seq 1 120); do
  curl -s http://127.0.0.1:8080/v1/status 2>/dev/null | grep -q '"loaded": *true' && break
  sleep 5
done
echo "parkoff arm A ready"

cd /home/drewster/git/llm-benchmark
for p in 1 2; do
  TIERS="16k" STRATA_MODEL="qwen3.8-flash-next-iq3_s-draftvocab-en" \
    STRATA_API_KEY="$KEY" $PY bench_strata_tiers.py > /tmp/parkoff-A-r1-$p.log 2>&1
done
echo PARKOFF-RUN-DONE
