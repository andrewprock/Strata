#!/bin/sh
# NemoChonk-Nano-95B-A7B (Mistral 5) on one Radeon Pro V620 (gfx1030):
#   ncx runtime (HIP, PR #11686) + ISTA-DASLab GSQ-RCO IQ3_S + DMTP5 drafter, 256k ctx, q8_0 KV.
# The HTTP wrapper MUST be this worktree's terminal/serve/server.py: only this tree knows the
# 'nemochonk' pre-tokenizer rule. See mistral.md for the whole setup.
cd "/home/drewster/git/strata-pr11686/terminal"
exec "/home/drewster/git/Strata/.venv/bin/python" \
  "/home/drewster/git/strata-pr11686/terminal/serve/server.py" \
  --engine strata \
  --config "/home/drewster/git/strata-pr11686/strata-mistral-iq3s.json" \
  --port 8080 --host 0.0.0.0
