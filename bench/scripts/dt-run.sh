#!/bin/bash
# Stage-2 gate (2026-11-29): decode-timing boot under the adopted stack
# (rows1 + TSUM + NO_PCIE_STAGING) at the 32k tier regime, 384-token decode,
# matching the idea-9 snapshot regime. One boot, two requests.
set -u
PY=/home/drewster/git/Strata/.venv/bin/python
KEY=$(python3 -c "import json; print(json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json')).get('api_key',''))")

# stop anything holding the port/VRAM
~/bin/strata-serve stop 2>/dev/null; sleep 3
pkill -f 'serve[r].py --engine' 2>/dev/null; sleep 3
pkill -f '/build-hip/[s]trata' 2>/dev/null; sleep 5

python3 - <<'EOF'
import json
d = json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json'))
d['env']['STRATA_DECODE_TIMING'] = '1'
json.dump(d, open('/tmp/dt-cfg.json', 'w'), indent=1)
print('cfg written; adopted env flags present:',
      all(k in d['env'] for k in ('STRATA_NO_MMVQ_ROWS2', 'STRATA_TSUM', 'STRATA_NO_PCIE_STAGING')))
EOF

cd /home/drewster/git/v620-gfx1030-tuned/terminal
nohup $PY serve/server.py --engine strata --config /tmp/dt-cfg.json --port 8080 \
  > /tmp/dt-server.log 2>&1 &
ok=0
for i in $(seq 1 120); do
  sleep 5
  if curl -s -m 3 -H "Authorization: Bearer $KEY" http://127.0.0.1:8080/v1/status 2>/dev/null | grep -q '"loaded": *true'; then
    ok=1; echo "timing boot ready after $((i*5))s"; break
  fi
done
[ $ok = 1 ] || { echo "BOOT FAILED"; tail -5 /tmp/dt-server.log; exit 1; }

python3 - <<'EOF' > /tmp/dt-body.json
import json, pathlib
t = pathlib.Path('/home/drewster/git/llm-context-bench/src/llm_context_bench/prompts/regular-32k.txt').read_text()
print(json.dumps({'messages': [{'role': 'user', 'content': t}], 'max_tokens': 384, 'temperature': 0}))
EOF

for r in 1 2; do
  curl -s -X POST -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d @/tmp/dt-body.json http://127.0.0.1:8080/v1/chat/completions > /tmp/dt-out-$r.json
  echo "request $r done"
done

echo "=== decode timing lines ==="
grep "strata decode timing" /tmp/dt-server.log | tail -4
echo DT-DONE
