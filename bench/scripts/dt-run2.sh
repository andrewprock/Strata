#!/bin/bash
# Stage-2 gate, pass 2 (2026-11-29): decode-timing + GPU-stage profile
# (STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1) under the adopted stack.
# NOTE: prof_on_ disables some fused paths (fuse_rows, sh_fork, fuse_ab), so
# stage shares are approximate; the dense/head split is what we need.
set -u
PY=/home/drewster/git/Strata/.venv/bin/python
KEY=$(python3 -c "import json; print(json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json')).get('api_key',''))")

~/bin/strata-serve stop 2>/dev/null; sleep 3
pkill -f 'serve[r].py --engine' 2>/dev/null; sleep 3
pkill -f '/build-hip/[s]trata' 2>/dev/null; sleep 5

python3 - <<'EOF'
import json
d = json.load(open('/tmp/dt-cfg.json'))
d['env']['STRATA_VERIFY_PROFILE'] = '1'
json.dump(d, open('/tmp/dt-cfg2.json', 'w'), indent=1)
print('cfg2 written')
EOF

cd /home/drewster/git/v620-gfx1030-tuned/terminal
nohup $PY serve/server.py --engine strata --config /tmp/dt-cfg2.json --port 8080 \
  > /tmp/dt-server2.log 2>&1 &
ok=0
for i in $(seq 1 120); do
  sleep 5
  if curl -s -m 3 -H "Authorization: Bearer $KEY" http://127.0.0.1:8080/v1/status 2>/dev/null | grep -q '"loaded": *true'; then
    ok=1; echo "profiling boot ready after $((i*5))s"; break
  fi
done
[ $ok = 1 ] || { echo "BOOT FAILED"; tail -5 /tmp/dt-server2.log; exit 1; }

for r in 1 2; do
  curl -s -X POST -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d @/tmp/dt-body.json http://127.0.0.1:8080/v1/chat/completions > /tmp/dt-out2-$r.json
  echo "request $r done"
done

ELOG=/home/drewster/engines/logs/daily-engine.log
echo "=== decode timing lines ==="
grep "strata decode timing" $ELOG | tail -2
echo "=== GPU stages ==="
grep -A3 "decode GPU stages" $ELOG | tail -8
echo DT2-DONE
