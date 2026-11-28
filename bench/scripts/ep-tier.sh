#!/bin/sh
# Item 3 (expert-profile rebuild on the bench workload) full-tier A/B:
# arm A = daily (shipped expert-profile.bin), arm B = daily + expert-profile-bench.bin (traced).
# --conversation-cache-mib 0, 3 passes each (pass 1 = soak), all four tiers.
set -e
PY=/home/drewster/git/Strata/.venv/bin/python
SRV=/home/drewster/git/Strata/terminal/serve/server.py
BENCH=/home/drewster/git/llm-benchmark/bench_strata_tiers.py
KEY=$(python3 -c "import json; print(json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json')).get('api_key',''))")
export STRATA_API_KEY="$KEY"
export TIERS="16k,32k,64k,128k"

stop_all() {
  pkill -f 'serve[r].py --engine' 2>/dev/null || true
  pkill -f '/build-hip/[s]trata' 2>/dev/null || true
  sleep 5
}

DAILY=/home/drewster/strata-v620-iq3_s-T9-v6.json
for arm in A B; do
  CFG=/tmp/ep-$arm.json
  python3 - "$DAILY" "$CFG" "$arm" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
args = list(d['args']) + ['--conversation-cache-mib', '0']
i = args.index('--expert-profile')
if sys.argv[3] == 'B':
    args[i + 1] = '/home/drewster/git/Strata/terminal/data/expert-profile-bench.bin'
d['args'] = args
json.dump(d, open(sys.argv[2], 'w'), indent=2)
print('cfg', sys.argv[3], 'profile:', args[i + 1])
EOF
  stop_all
  nohup $PY $SRV --engine strata --config "$CFG" --port 8080 > /tmp/ep-server-$arm.log 2>&1 &
  for i in $(seq 1 60); do
    sleep 5
    if curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:8080/v1/status | grep -q '{'; then
      echo "arm $arm ready after $((i*5))s"; break
    fi
  done
  for p in 1 2 3; do
    $PY $BENCH > /tmp/ep-$arm-r$p.log 2>&1 || echo "pass $p arm $arm FAILED (see log)"
  done
  stop_all
done
echo EP-TIER-DONE
