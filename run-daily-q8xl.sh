#!/bin/sh
# daily driver: Qwen4-35B-A3B UD-Q8_K_XL, 1M ctx, MTP spec 4, conv-cache on, prefill auto
cd "/home/drewster/git/v620-gfx1030-tuned"
exec "/home/drewster/git/Strata/.venv/bin/python" "/home/drewster/git/v620-gfx1030-tuned/terminal/serve/server.py" --engine strata --config "/home/drewster/git/v620-gfx1030-tuned/strata-daily-q8xl.json" --port 8080 --host 0.0.0.0
