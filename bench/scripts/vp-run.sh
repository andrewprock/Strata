#!/bin/sh
# 32k request with STRATA_VERIFY_PROFILE=1 on each expert profile: compare the engine's own hit report.
set -e
PY=/home/drewster/git/Strata/.venv/bin/python
SRV=/home/drewster/git/Strata/terminal/serve/server.py
KEY=$(python3 -c "import json; print(json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json')).get('api_key',''))")
for arm in A B; do
  if [ $arm = A ]; then PROF=/home/drewster/git/Strata/terminal/data/expert-profile.bin; else PROF=/home/drewster/git/Strata/terminal/data/expert-profile-bench.bin; fi
  python3 -c "
import json, sys
d = json.load(open('/home/drewster/strata-v620-iq3_s-T9-v6.json'))
args = list(d['args']); i = args.index('--expert-profile'); args[i+1] = '$PROF'
d['args'] = args
json.dump(d, open('/tmp/vp-$arm.json', 'w'), indent=2)"
  STRATA_VERIFY_PROFILE=1 STRATA_VERIFY_TRACE=1 nohup $PY $SRV --engine strata --config /tmp/vp-$arm.json --port 8081 > /tmp/vp-server-$arm.log 2>&1 &
  ok=0
  for i in $(seq 1 60); do
    sleep 5
    if curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:8081/v1/status | grep -q '{'; then ok=1; echo "arm $arm ready after $((i*5))s"; break; fi
  done
  [ $ok = 1 ] || { echo "arm $arm FAILED to start"; tail -5 /tmp/vp-server-$arm.log; exit 1; }
  python3 -c "
import json, uuid, pathlib
t = str(uuid.uuid4().hex*3) + chr(10)+chr(10) + pathlib.Path('/home/drewster/git/llm-context-bench/src/llm_context_bench/prompts/regular-32k.txt').read_text()
print(json.dumps({'messages':[{'role':'user','content':t}],'max_tokens':256}))" > /tmp/vp-body-$arm.json
  curl -s -X POST -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d @/tmp/vp-body-$arm.json http://127.0.0.1:8081/v1/chat/completions > /tmp/vp-out-$arm.json
  grep -iE "hit|miss|profile" /tmp/vp-server-$arm.log | tail -6
  pkill -f 'serve[r].py --engine' || true
  pkill -f '/build-hip/[s]trata' || true
  sleep 8
done
echo VP-DONE
